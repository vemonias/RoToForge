# What is new

Write a section here before you tag a version. The release shows it, and so does the app when it offers the update.

## 0.1.0

The first release.

- **Click an object and track it.** SAM 2.1 finds the object and follows it through the clip. Correct any frame, and the frames around it update.
- **Use your graphics card.** On Windows the AI runs on any DirectX 12 card, and on a Mac through CoreML. Without one it runs on the processor, as it always does on Linux. Preferences, AI shows and changes this.
- **Draw and animate shapes.** Bezier splines with keyframes, groups, soft edges, and planar, point and shape tracking, in the same layer list as the AI masks.
- **Find mistakes faster.** Mask check marks suspicious frames after tracking, and a second opinion compares the mask with another engine.
- **Keep your work when the footage changes.** After a new render, only the frames that changed are tracked again.
- **Export with transparency.** ProRes 4444, PNG and OpenEXR keep it. H.264 is there for previews.
- **Stay up to date.** The app offers new versions, and larger AI models are under Preferences, AI, Get more models.

Not tested yet: real graphics cards (AI and video on a GPU), and sound on Windows and macOS. On a computer without a graphics card, tracking with AI takes about half a second per frame or longer.
