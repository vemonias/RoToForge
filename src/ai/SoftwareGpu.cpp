// DirectML on Windows' software GPU. ONNX Runtime refuses such a device when it picks one itself; with
// this the tests can run the real networks through DirectML on a computer without a graphics card.
#ifdef ROTO_DIRECTML
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <DirectML.h>
#include <dml_provider_factory.h>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <string>

namespace roto {
void useSoftwareDirectML(Ort::SessionOptions& o) {
    using Microsoft::WRL::ComPtr;
    auto ok = [](HRESULT r) { if (FAILED(r)) throw std::runtime_error("No software GPU: " + std::to_string(r)); };
    static ComPtr<IDMLDevice> dml;
    static ComPtr<ID3D12CommandQueue> queue;
    if (!queue) {
        ComPtr<IDXGIFactory4> factory;
        ComPtr<IDXGIAdapter> adapter;
        ComPtr<ID3D12Device> device;
        ok(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
        ok(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)));
        ok(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
        ok(DMLCreateDevice(device.Get(), DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&dml)));
        D3D12_COMMAND_QUEUE_DESC d{};
        d.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        d.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
        ok(device->CreateCommandQueue(&d, IID_PPV_ARGS(&queue)));
    }
    const OrtDmlApi* api = nullptr;
    Ort::ThrowOnError(Ort::GetApi().GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&api)));
    Ort::ThrowOnError(api->SessionOptionsAppendExecutionProvider_DML1(o, dml.Get(), queue.Get()));
}
}  // namespace roto
#endif
