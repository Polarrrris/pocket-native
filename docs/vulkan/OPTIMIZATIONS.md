# vkes optimisation list (updated 2026-12-17)

`vkes` is the only Vulkan renderer now. The earlier list was written against `vulkan.rs` (removed, see tag
`before-vkes-only`); this one is checked against the `vkes` code. "Read" means found by reading the code, nothing
here was measured on a device unless it says so.

Sources of ideas: G = this project's GLES renderer; A = upstream Azahar; RF = Azahar RF.
Azahar is GPL-3.0 and this project is MIT, so Azahar was used for ideas only and no code was copied.

## Bug

0. **Blank screen while loading.** Translated vertex programs are built into a Vulkan pipeline in the background,
   and until it is ready the draw is dropped (`vkgl/pipeline.rs` `pipeline()` returns `None`, `vkgl/record.rs`
   counts it as `skipped`). The GLES renderer's stand-ins only cover the program (shader) stage, not this second
   stage, so models vanish until the pipelines are built. Fix: while the pipeline is not ready, draw through the
   stand-in program's pipeline instead of skipping.

## Already in vkes (read)

- Resident vertex arrays, hardware vertex fetch, draw merging, off-screen culling, background compilation,
  precache, stand-in programs (all the GLES renderer's logic, copied as is) (G)
- ETC1 textures stay compressed (`vkgl/record.rs`, `COMPRESSED_RGB8_ETC2`; ETC1A4 not checked)
- Attachments are never STORAGE images (`vkgl/record.rs` image usage), so AFBC is possible; whether the driver
  actually uses it was not checked
- Pipeline cache is read from and written to disk (`vkgl/pipeline.rs`); whether it is per game was not checked

## Open

### A. Mali basics
1. **Load and store of each pass.** Every attachment is `LOAD` (or `CLEAR`) and always `STORE`
   (`vkgl/record.rs`, `load_op` / `store_op`). Depth that nothing reads afterwards need not be stored, and a
   colour buffer that is fully overdrawn need not be loaded. On a tile-based GPU this is memory bandwidth.
   AA5 does about 14 passes per top picture (measured earlier), so there is room.
2. **Barriers.** A barrier is recorded for each attachment at the start of every pass, even when its layout does
   not change (`vkgl/record.rs`, comment "a barrier even in the same layout"). Whether they can be skipped or
   merged is not known.
3. **Fewer passes.** What ends a pass, and whether neighbouring passes into the same target can be one.
4. **Early submit after large passes** (A, RF). Submits happen at the frame, the ring flush and a few explicit
   points; whether a submit after a large pass helps `vkes` was not checked.

### B. Output
5. **Panel output.** The screens are read back to memory and shown by GLES, one frame late. `device.rs` was
   designed so a renderer and a presenter can share a device and show the GPU images directly; `vkes` does not use it.

### C. Shader stutter
6. Generate SPIR-V directly and skip the on-device GLSL compile (RF). How much time glslang takes was not looked at.
7. Several compile threads, urgent ones first (A).
8. Split the pipeline cache per game, if it is shared (see above).

## Not checked in vkes

These were done in the removed `vulkan.rs` (the AA5 numbers are from there, kept as history), and it has not been
looked at whether `vkes` has each one:

- Half-precision pixels (no measurable difference there)
- Half-size screen for supersampled targets: AA5 about 70% -> 93-99%. `vkes` has switches for supersampled screens
  (commit "switches for overdrawn and supersampled screens"); not compared
- Display transfer one-to-one fast path: AA5 reached 100%
- Overlapping buffers copied directly on the GPU: AA5 47% -> 70%
- plain-math and clears (no measurable difference there)
- Sample a texture straight from a buffer that was just drawn (G)
- Turn single-colour full-screen draws into clears (RF)
- Skip work that is never seen and duplicate command lists (RF)
- AA5: skip copies between buffers of different widths: up to about 3 ms, may corrupt the picture

## Low priority (the CPU is not the bottleneck at the moment, or the benefit is unclear)
- Record GPU commands on a separate thread (A)
- Arrange depth data in ordinary memory before uploading it (A)
- spots: sample the data to check whether it changed (G)

## How to measure
- `ZAKURO_PASS_TIMES` and `ZAKURO_PASS_COUNTERS` (off by default) time each pass and count what ends it.
- Install one item, measure one item, take it out if it has no effect. General methods only, nothing for a single game.

## Goal
3D Land and AA5, at fixed positions, run at a higher frame rate on the Vulkan build than on the GLES build.
