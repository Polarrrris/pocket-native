# Vulkan renderer for Pocket Native

An unofficial fork of [whovian64/pocket-native](https://github.com/whovian64/pocket-native)
with a Vulkan renderer added next to the GLES one. It targets Mali handhelds
(first the R36S, Mali-G31). The GLES renderer is untouched and stays the default.
Nothing here is endorsed by the upstream project; report problems with this
renderer here, not there.

## What is in it

One Vulkan renderer, `vkes`, under `engine/gpu/src/raster/`: the GLES renderer's decision logic
(draw merging, off-screen culling, resident vertices, the texture cache, buffer takeover, background
compilation) run on Vulkan through a small `glow` replacement (`vkgl/`). The GLES renderer's GLSL is
compiled to SPIR-V on the device. Switch: `ZAKURO_VKES=1`. The GLES renderer is untouched and stays the default.

`device.rs` holds the Vulkan device and GPU choice (Vulkan 1.3, dynamic rendering, a depth format).

Two earlier Vulkan renderers were removed once `vkes` took over: `vulkan.rs` (ported from
[Zakuro](https://github.com/fearkov/zakuro), MIT) and `vk2` (a from-scratch rewrite that ran about 3.7 times
slower than GLES on the same picture). They are still in the history, tag `before-vkes-only`.

Design notes (they describe the renderers as they were, including the removed ones):

- [REWRITE.md](REWRITE.md): why `vkes` exists and how its stages were laid out.
- [OPTIMIZATIONS.md](OPTIMIZATIONS.md): what is done and what is not. Items marked done were first made in `vulkan.rs`; whether `vkes` has each one has not been checked.

## Status

- Developed and tested on an R36S (Mali-G31) and on a PC (RADV). Not yet tested on other Mali parts.
- Not every game was checked. Expect visual bugs on titles that were not tried.
- No numbers are claimed against the GLES renderer here. Measure your own game and scene.
- Several env-gated profiling hooks (`ZAKURO_PASS_TIMES`, `ZAKURO_PASS_COUNTERS`) are in the tree. They are off by default and are not meant for playing.
- Building needs the Pocket Native kit. Games are never included; bring your own dumps.

## Licence

MIT, as upstream and Zakuro. Azahar (GPL-3.0) was used as a reference for behaviour only; no Azahar code was copied.
