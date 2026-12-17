# Vulkan renderer for Pocket Native

An unofficial fork of [whovian64/pocket-native](https://github.com/whovian64/pocket-native)
with a Vulkan renderer added next to the GLES one. It targets Mali handhelds
(first the R36S, Mali-G31). The GLES renderer is untouched and stays the default.
Nothing here is endorsed by the upstream project; report problems with this
renderer here, not there.

## What is in it

Three renderers live under `engine/gpu/src/raster/`:

| Path | What it is | Switch |
|---|---|---|
| `vulkan.rs`, `vulkan/` | Renderer ported from [Zakuro](https://github.com/fearkov/zakuro) (MIT): GPU vertex shading, guest-memory-backed buffers, pipeline cache, specialised pixel shader. The one the optimisation list below is about. | `run-vulkan.sh` |
| `vkes.rs`, `vkes/`, `vkgl.rs`, `vkgl/` | The GLES renderer's decision logic run on Vulkan through a small `glow` replacement (`vkgl`), with GLSL compiled to SPIR-V on the device. | `ZAKURO_VKES=1` |
| `vk2.rs`, `vk2/` | An earlier from-scratch Vulkan renderer, kept as a fallback. | `ZAKURO_VK2=1` |

Design notes, in the order they were written:

- [REWRITE.md](REWRITE.md): why `vkes` exists and how its stages were laid out.
- [OPTIMIZATIONS.md](OPTIMIZATIONS.md): what is done and what is not.

## Status

- Developed and tested on an R36S (Mali-G31) and on a PC (RADV). Not yet tested on other Mali parts.
- Not every game was checked. Expect visual bugs on titles that were not tried.
- No numbers are claimed against the GLES renderer here. Measure your own game and scene.
- Several env-gated profiling hooks (`ZAKURO_PASS_TIMES`, `ZAKURO_PASS_COUNTERS`) are in the tree. They are off by default and are not meant for playing.
- Building needs the Pocket Native kit. Games are never included; bring your own dumps.

## Licence

MIT, as upstream and Zakuro. Azahar (GPL-3.0) was used as a reference for behaviour only; no Azahar code was copied.
