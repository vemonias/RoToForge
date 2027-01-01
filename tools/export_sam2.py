#!/usr/bin/env python3
"""Export a SAM 2.1 video model to the ONNX graphs RotoForge runs natively.

    python tools/export_sam2.py --size tiny            # writes models/sam2.1-tiny/
    python tools/export_sam2.py --size large --resolution 1024 --out /path/to/models

Python is only needed for this one-time conversion. The app itself never calls it.

Graphs (one frame; all but the encoder and mask_prompt take several objects, b, at once):
  encoder           pixels -> feat_s0, feat_s1, vision, vision_nomem
  decoder           features + prompts -> mask logits, iou, object pointer, object score
  memory_encoder    vision + mask logits -> spatial memory
  memory_attention  vision + memories + pointers -> memory-conditioned vision
  mask_prompt       full mask -> low-res mask prompt (used for hand-painted corrections)
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Sam2VideoConfig, Sam2VideoModel
from transformers.models.sam2_video.modeling_sam2_video import NO_OBJ_SCORE, get_1d_sine_pe

REPOS = {
    "tiny": "facebook/sam2.1-hiera-tiny",
    "small": "facebook/sam2.1-hiera-small",
    "base-plus": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}
OPSET = 17


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixels):
        out = self.m.get_image_features(pixels, return_dict=True)
        maps = [f.permute(1, 2, 0).reshape(1, -1, *s)
                for f, s in zip(out.fpn_hidden_states, self.m.backbone_feature_sizes)]
        return maps[0], maps[1], maps[2], maps[2] + self.m.no_memory_embedding.reshape(1, -1, 1, 1)


class Decoder(nn.Module):
    """Prompt encoder, mask decoder and pointer head, with the best-mask choice inside the graph."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("image_pe", m.get_image_wide_positional_embeddings().detach().clone())
        d = m.mask_decoder
        d._dynamic_multimask_via_stability = lambda masks, iou: (masks, iou)  # expose all four masks
        d.transformer.register_forward_hook(lambda mod, a, out: setattr(self, "_tokens", out[0]))

    def _stability(self, logits):
        d = self.m.mask_decoder.dynamic_multimask_stability_delta
        x = logits.flatten(-2)
        hi, lo = (x > d).sum(-1).float(), (x > -d).sum(-1).float()
        return torch.where(lo > 0, hi / lo.clamp(min=1), torch.ones_like(hi))

    def forward(self, feat_s0, feat_s1, vision, points, labels, mask_input, has_mask, multimask):
        m = self.m
        b = points.shape[0]
        feat_s0, feat_s1 = (f.expand(b, -1, -1, -1) for f in (feat_s0, feat_s1))
        sparse = m.prompt_encoder._embed_points(points.unsqueeze(1), labels.unsqueeze(1), pad=True)
        dense = m.prompt_encoder.mask_embed(mask_input)
        none = m.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1)
        dense = torch.where(has_mask.reshape(-1, 1, 1, 1) > 0.5, dense, none.expand_as(dense))
        masks, ious, _, score = m.mask_decoder(
            image_embeddings=vision, image_positional_embeddings=self.image_pe.expand(b, -1, -1, -1),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=False, high_resolution_features=[feat_s0, feat_s1])
        masks, ious, score = masks[:, 0], ious[:, 0], score.reshape(-1, 1)  # bx4xHxW, bx4, bx1
        tokens = self._tokens[:, 0, 2:6]

        best = ious[:, 1:].argmax(-1) + 1
        stable = self._stability(masks[:, 0]) >= m.mask_decoder.dynamic_multimask_stability_thresh
        single = torch.where(stable, torch.zeros_like(best), best)
        multi = multimask.reshape(-1) > 0.5
        pick = torch.where(multi, best, single)
        # The single-mask path always takes its pointer from token 0, as in the reference model.
        tok = torch.where(multi, best, torch.zeros_like(best))

        mask = masks.gather(1, pick.reshape(-1, 1, 1, 1).expand(-1, 1, *masks.shape[-2:]))
        iou = ious.gather(1, pick.reshape(-1, 1))
        token = tokens.gather(1, tok.reshape(-1, 1, 1).expand(-1, 1, tokens.shape[-1]))[:, 0]
        seen = (score > 0).float()
        mask = torch.where(score.reshape(-1, 1, 1, 1) > 0, mask, torch.full_like(mask, NO_OBJ_SCORE))
        pointer = seen * m.object_pointer_proj(token) + (1 - seen) * m.no_object_pointer
        return mask, iou, pointer, score


class MemoryEncoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, vision, mask_logits, score, binarize):
        m = self.m
        x = F.interpolate(mask_logits, size=(m.image_size, m.image_size), mode="bilinear", align_corners=False)
        x = torch.where(binarize.reshape(-1, 1, 1, 1) > 0.5, (x > 0).float(), torch.sigmoid(x))
        x = x * m.config.sigmoid_scale_for_mem_enc + m.config.sigmoid_bias_for_mem_enc
        feats, _ = m.memory_encoder(vision.expand(x.shape[0], -1, -1, -1), x)
        if m.occlusion_spatial_embedding_parameter is not None:
            seen = (score > 0).float().reshape(-1, 1, 1, 1)
            feats = feats + (1 - seen) * m.occlusion_spatial_embedding_parameter[..., None, None]
        return feats


class MemoryAttention(nn.Module):
    def __init__(self, m, example_vision):
        super().__init__()
        self.m = m
        with torch.no_grad():
            pos = m.memory_encoder.position_encoding(
                torch.Size([1, m.mem_dim, *m.backbone_feature_sizes[-1]]), torch.device("cpu"), torch.float32)
            vpos = m.get_image_features(example_vision, return_dict=True).fpn_position_encoding[-1]
        self.register_buffer("mem_pos", pos.flatten(2).permute(2, 0, 1).clone())  # HW x 1 x 64
        self.register_buffer("vision_pos", vpos.clone())                          # HW x 1 x 256

    def forward(self, vision, memories, memory_offset, pointers, pointer_offset):
        # memories: b x m x 64 x H x W, pointers: b x p x 256. The offsets are shared by all objects.
        # memory_offset: 0 for prompted frames, else frames back (1..6).
        # pointer_offset: signed frame distance / (pointer capacity - 1).
        m = self.m
        b, n, dim = memories.shape[0], memories.shape[1], m.mem_dim
        cur = vision.flatten(2).permute(2, 0, 1).expand(-1, b, -1)
        mem = memories.flatten(3).permute(1, 3, 0, 2).reshape(-1, b, dim)
        table = m.memory_temporal_positional_encoding.reshape(-1, dim)
        tpos = table[(memory_offset + m.num_maskmem - 1) % m.num_maskmem].reshape(n, 1, 1, dim)
        mem_pos = (self.mem_pos.unsqueeze(0) + tpos).reshape(-1, 1, dim).expand(-1, b, -1)

        splits = m.hidden_dim // dim
        ptr = pointers.reshape(b, -1, dim).transpose(0, 1)
        ppos = m.temporal_positional_encoding_projection_layer(get_1d_sine_pe(pointer_offset, m.hidden_dim))
        ppos = ppos.unsqueeze(1).expand(-1, splits, dim).reshape(-1, 1, dim).expand(-1, b, -1)
        out = m.memory_attention(
            current_vision_features=cur, current_vision_position_embeddings=self.vision_pos.expand(-1, b, -1),
            memory=torch.cat([mem, ptr]), memory_posision_embeddings=torch.cat([mem_pos, ppos]),
            num_object_pointer_tokens=ptr.shape[0])
        # The layers return b x HW x 256, possibly with a leading axis.
        return out.reshape(b, -1, m.hidden_dim).transpose(1, 2).reshape(b, m.hidden_dim, *vision.shape[2:])


class MaskPrompt(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.conv = m.mask_downsample

    def forward(self, mask):
        return self.conv(mask)


def rename_official(key):
    """Maps a parameter name of Meta's sam2.1_hiera_*.pt to the transformers name."""
    import re
    fixed = {
        "maskmem_tpos_enc": "memory_temporal_positional_encoding", "no_mem_embed": "no_memory_embedding",
        "no_mem_pos_enc": "no_memory_positional_encoding", "no_obj_ptr": "no_object_pointer",
        "no_obj_embed_spatial": "occlusion_spatial_embedding_parameter",
        "sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix": "shared_image_embedding.positional_embedding"}
    if key in fixed:
        return fixed[key]
    mlp3 = {"0": "proj_in", "1": "layers.0", "2": "proj_out"}
    key = re.sub(r"(output_hypernetworks_mlps\.\d|iou_prediction_head|pred_obj_score_head|obj_ptr_proj)\.layers\.(\d)",
                 lambda m: f"{m[1]}.{mlp3[m[2]]}", key)
    key = re.sub(r"\.mlp\.layers\.(\d)", lambda m: ".mlp." + ("proj_in", "proj_out")[int(m[1])], key)
    down = {"0": "conv1", "1": "layer_norm1", "3": "conv2", "4": "layer_norm2", "6": "conv3"}
    key = re.sub(r"mask_downscaling\.(\d)", lambda m: "mask_embed." + down[m[1]], key)
    up = {"0": "upscale_conv1", "1": "upscale_layer_norm", "3": "upscale_conv2"}
    key = re.sub(r"output_upscaling\.(\d)", lambda m: up[m[1]], key)
    key = key.replace("mask_downsampler.encoder.12.", "mask_downsampler.final_conv.")
    key = re.sub(r"mask_downsampler\.encoder\.(\d+)", lambda m: f"mask_downsampler.layers.{int(m[1]) // 3}." + ("conv", "layer_norm")[int(m[1]) % 3], key)
    key = re.sub(r"(neck\.convs\.\d)\.conv", r"\1", key)
    if key.startswith("memory_encoder."):
        for a, b in (("pix_feat_proj", "feature_projection"), ("out_proj", "projection"), ("fuser.", "memory_fuser."), ("gamma", "scale"),
                     (".dwconv", ".depthwise_conv"), ("pwconv", "pointwise_conv"), (".norm.", ".layer_norm.")):
            key = key.replace(a, b)
    for a, b in (("image_encoder.trunk", "vision_encoder.backbone"), ("image_encoder.neck", "vision_encoder.neck"), ("patch_embed.proj.", "patch_embed.projection."),
                 ("sam_prompt_encoder", "prompt_encoder"), ("sam_mask_decoder", "mask_decoder"), ("obj_ptr_proj", "object_pointer_proj"),
                 ("obj_ptr_tpos_proj", "temporal_positional_encoding_projection_layer"), ("norm_final_attn", "layer_norm_final_attn"), ("memory_attention.norm.", "memory_attention.layer_norm.")):
        key = key.replace(a, b)
    key = re.sub(r"\.norm(\d)\.", r".layer_norm\1.", key)
    return re.sub(r"(self_attn|cross_attn\w*|final_attn\w*)\.out_proj", r"\1.o_proj", key)


def load_official(path, size, resolution):
    """Loads Meta's original checkpoint. Strict: every tensor has to find its place."""
    cfg = Sam2VideoConfig.from_pretrained(REPOS[size])
    if resolution != 1024:
        set_resolution(cfg, resolution)
    cfg._attn_implementation = "eager"
    m = Sam2VideoModel(cfg)
    src = torch.load(path, map_location="cpu", weights_only=True)["model"]
    points = [src.pop(f"sam_prompt_encoder.point_embeddings.{i}.weight") for i in range(4)]
    state = {rename_official(k): v for k, v in src.items()}
    state["prompt_encoder.point_embed.weight"] = torch.cat(points)
    state["prompt_encoder.shared_embedding.positional_embedding"] = state["shared_image_embedding.positional_embedding"]
    m.load_state_dict(state, strict=True)
    return m


def load_model(args):
    if args.random_weights:  # graph testing only
        cfg = Sam2VideoConfig()
        cfg._attn_implementation = "eager"
        torch.manual_seed(0)
        m = Sam2VideoModel(cfg)
        with torch.no_grad():  # parameters that default to zero would hide wiring mistakes
            for p in m.parameters():
                if p.abs().sum() == 0:
                    p.normal_(0, 0.05)
    elif args.checkpoint and args.checkpoint.endswith(".pt"):
        m = load_official(args.checkpoint, args.size, args.resolution)
    else:
        src = args.checkpoint or REPOS[args.size]
        kw = {"attn_implementation": "eager"}
        if args.resolution != 1024:
            cfg = Sam2VideoConfig.from_pretrained(src)
            set_resolution(cfg, args.resolution)
            kw["config"] = cfg
        m = Sam2VideoModel.from_pretrained(src, **kw)
    return m.float().eval()


def set_resolution(cfg, r):
    if r % 32:
        raise SystemExit("--resolution must be a multiple of 32")
    cfg.image_size = r
    cfg.prompt_encoder_config.image_size = r
    cfg.vision_config.backbone_feature_sizes = [[r // 4] * 2, [r // 8] * 2, [r // 16] * 2]
    cfg.vision_config.backbone_config.image_size = [r, r]
    cfg.memory_attention_rope_feat_sizes = [r // 16] * 2


def export(model, out, resolution):
    out.mkdir(parents=True, exist_ok=True)
    s = resolution
    px = torch.randn(1, 3, s, s)
    enc = Encoder(model)
    with torch.no_grad():
        f0, f1, v, vn = enc(px)

    def save(module, inputs, name, ins, outs, dyn=None):
        path = out / f"{name}.onnx"
        with torch.no_grad():
            torch.onnx.export(module.eval(), inputs, str(path), input_names=ins, output_names=outs,
                              dynamic_axes=dyn, opset_version=OPSET, do_constant_folding=True, dynamo=False)
        print(f"  {path.name:24s} {path.stat().st_size / 1e6:8.1f} MB", flush=True)

    save(enc, (px,), "encoder", ["pixels"], ["feat_s0", "feat_s1", "vision", "vision_nomem"])
    q = s // 4
    b = 2  # any number works once exported
    save(MemoryAttention(model, px),
         (v, torch.randn(b, 3, 64, s // 16, s // 16), torch.tensor([0, 2, 1]), torch.randn(b, 4, 256),
          torch.tensor([0.2, 0.1, 0.05, 0.4])),
         "memory_attention", ["vision", "memories", "memory_offset", "pointers", "pointer_offset"], ["conditioned"],
         {"memories": {0: "b", 1: "m"}, "memory_offset": {0: "m"}, "pointers": {0: "b", 1: "p"}, "pointer_offset": {0: "p"},
          "conditioned": {0: "b"}})
    save(MemoryEncoder(model), (v, torch.randn(b, 1, q, q), torch.ones(b, 1), torch.zeros(b)),
         "memory_encoder", ["vision", "mask_logits", "score", "binarize"], ["memory"],
         {"mask_logits": {0: "b"}, "score": {0: "b"}, "binarize": {0: "b"}, "memory": {0: "b"}})
    save(MaskPrompt(model), (torch.rand(1, 1, s, s),), "mask_prompt", ["mask"], ["mask_logits"])
    save(Decoder(model),
         (f0, f1, vn.repeat(b, 1, 1, 1), torch.tensor([[[100.0, 120.0], [300.0, 220.0]]] * b), torch.tensor([[1, 0]] * b),
          torch.randn(b, 1, q, q), torch.ones(b), torch.zeros(b)),
         "decoder", ["feat_s0", "feat_s1", "vision", "points", "labels", "mask_input", "has_mask", "multimask"],
         ["mask", "iou", "pointer", "score"],
         {"points": {0: "b", 1: "n"}, "labels": {0: "b", 1: "n"}, **{k: {0: "b"} for k in (
             "vision", "mask_input", "has_mask", "multimask", "mask", "iou", "pointer", "score")}})


def verify(model, out, resolution):
    """Runs the reference PyTorch tracker and the exported graphs side by side on a short clip."""
    import onnxruntime as ort
    from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession
    s = resolution
    opts = ort.SessionOptions()
    S = {n: ort.InferenceSession(str(out / f"{n}.onnx"), opts, providers=["CPUExecutionProvider"])
         for n in ["encoder", "decoder", "memory_encoder", "memory_attention"]}
    yy, xx = np.mgrid[0:s, 0:s] / s
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(3, s, s)) * 0.1
    frames = [torch.tensor(np.stack([np.where((xx - .4 - .02 * t) ** 2 + (yy - .5) ** 2 < .03, 1.5, -1.0 + c * .2)
                                     for c in range(3)]) + noise, dtype=torch.float32) for t in range(3)]
    session = Sam2VideoInferenceSession(video=torch.stack(frames), video_height=s, video_width=s, dtype=torch.float32)
    session.obj_id_to_idx(1)
    pt = np.array([[[0.4 * s, 0.5 * s], [0.1 * s, 0.1 * s]]], np.float32)
    lab = np.array([[1, 0]], np.int64)
    session.add_point_inputs(0, 0, {"point_coords": torch.tensor(pt)[None], "point_labels": torch.tensor(lab)[None]})
    session.obj_with_new_inputs = [1]
    q, worst = s // 4, 0.0
    zero = np.zeros((1, 1, q, q), np.float32)
    mems, ptrs = [], []
    cap = min(len(frames), 16)
    for t, fr in enumerate(frames):
        with torch.no_grad():
            ref = model(session, frame_idx=t).pred_masks.float().numpy().reshape(q, q)
        f0, f1, v, vn = S["encoder"].run(None, {"pixels": fr[None].numpy()})
        if t == 0:
            cond, p, l, multi = vn, pt, lab, 0.0
        else:
            off = [0] + [t - k for k in range(1, t)]
            cond = S["memory_attention"].run(None, {
                "vision": v, "memories": np.stack(mems, 1), "memory_offset": np.array(off, np.int64),
                "pointers": np.stack(ptrs, 1),
                "pointer_offset": np.array([(t - k) / (cap - 1) for k in range(t)], np.float32)})[0]
            p, l, multi = np.zeros((1, 1, 2), np.float32), -np.ones((1, 1), np.int64), 1.0
        mask, _, ptr, score = S["decoder"].run(None, {
            "feat_s0": f0, "feat_s1": f1, "vision": cond, "points": p, "labels": l, "mask_input": zero,
            "has_mask": np.zeros(1, np.float32), "multimask": np.array([multi], np.float32)})
        mems.append(S["memory_encoder"].run(None, {"vision": v, "mask_logits": mask, "score": score,
                                                   "binarize": np.array([float(t == 0)], np.float32)})[0])
        ptrs.append(ptr)
        err = float(np.abs(mask[0, 0] - ref).max())
        scale = max(1e-6, float(np.abs(ref).max()))
        agree = float(((mask[0, 0] > 0) == (ref > 0)).mean())
        worst = max(worst, err / scale)
        print(f"  frame {t}: max error {err:.2e} (values up to {scale:.2f}), mask agreement {agree * 100:.3f}%")
    worst = max(worst, verify_batch(S, v, f0, f1, s, rng))
    if worst > 2e-2:
        raise SystemExit("exported graphs do not match the PyTorch model")
    print("  exported graphs match PyTorch")


def verify_batch(S, v, f0, f1, s, rng):
    """Three different objects together must give what each gives alone."""
    g, q, b = s // 16, s // 4, 3
    mem, ptr = (rng.normal(size=x).astype(np.float32) for x in ((b, 2, 64, g, g), (b, 3, 256)))
    off, poff = np.array([0, 1], np.int64), np.array([0.3, 0.2, 0.1], np.float32)

    def chain(i):
        n = len(mem[i])
        c = S["memory_attention"].run(None, {"vision": v, "memories": mem[i], "memory_offset": off, "pointers": ptr[i], "pointer_offset": poff})[0]
        out = S["decoder"].run(None, {
            "feat_s0": f0, "feat_s1": f1, "vision": c, "points": np.zeros((n, 1, 2), np.float32), "labels": -np.ones((n, 1), np.int64),
            "mask_input": np.zeros((n, 1, q, q), np.float32), "has_mask": np.zeros(n, np.float32), "multimask": np.ones(n, np.float32)})
        return [c, *out, S["memory_encoder"].run(None, {"vision": v, "mask_logits": out[0], "score": out[3], "binarize": np.zeros(n, np.float32)})[0]]

    together = chain(slice(0, b))
    worst = 0.0
    for i in range(b):
        for x, y in zip(together, chain(slice(i, i + 1))):
            assert x[i:i + 1].shape == y.shape, (x.shape, y.shape)
            worst = max(worst, float(np.abs(x[i:i + 1] - y).max()) / max(1e-6, float(np.abs(y).max())))
    print(f"  {b} objects at once: max relative difference {worst:.2e}")
    return worst


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--size", choices=REPOS, default="tiny")
    a.add_argument("--checkpoint", help="use this instead of downloading: a Hugging Face model folder, or Meta's sam2.1_hiera_*.pt")
    a.add_argument("--resolution", type=int, default=1024, help="inference size; 512 is ~4x faster, less precise")
    a.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "models")
    a.add_argument("--no-verify", action="store_true")
    a.add_argument("--random-weights", action="store_true", help=argparse.SUPPRESS)
    args = a.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)

    name = f"sam2.1-{args.size}" + (f"-{args.resolution}" if args.resolution != 1024 else "")
    if args.random_weights:
        name = "random-weights-test"
    out = args.out / name
    model = load_model(args)
    if args.random_weights and args.resolution != 1024:
        raise SystemExit("--random-weights supports 1024 only")
    if not args.no_verify:
        import copy
        reference = copy.deepcopy(model)  # Decoder() patches the model it wraps
    print(f"Exporting to {out}")
    export(model, out, args.resolution)
    c = model.config
    (out / "model.json").write_text(json.dumps({
        "name": f"SAM 2.1 {args.size.replace('-', ' ').title()}" + (f" ({args.resolution})" if args.resolution != 1024 else ""),
        "backend": "sam2", "batch": True, "input_size": args.resolution, "mask_size": args.resolution // 4,
        "num_maskmem": c.num_maskmem, "max_object_pointers": c.max_object_pointers_in_encoder,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}, indent=2))
    if not args.no_verify:
        print("Verifying against PyTorch")
        verify(reference, out, args.resolution)


if __name__ == "__main__":
    main()
