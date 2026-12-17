# Vulkan renderer rewrite, based on the GLES one (2026-12-12)

## Principles
- Copy engine/gpu/src/raster/gles.rs and gles/ to a new directory and only replace the GL calls (about 550) with Vulkan.
  Copy the decision logic as it is: draw merging, off-screen culling, resident vertices, the texture cache, buffer takeover and format conversion, background compilation, stand-ins.
- The GLES renderer is left alone. The old Vulkan renderer (vulkan.rs, ported from Zakuro) stays as a fallback. The new one is picked with a switch and becomes the default only once it has caught up.
- General methods only, nothing specific to a single game.

## Verified
- engine/gpu/shaders/raster.frag (the GLES renderer's pixel shader) is `#version 450` plus specialization constants, and glslc can compile it to SPIR-V directly. No GLSL compile is needed at run time.
  To change: alpha0..2 are at bindings 3..5 and collide with the Draw/Tables blocks, so the Vulkan build has to renumber them.
- The text specialisations that sources.rs applies to it (unrolling the combiners, unrolling lighting, half precision) become specialization constants or prebuilt variants.

## Stages (each can be checked on the handheld)
1. Skeleton: command thread and work queue, device, buffers and textures for drawing, pixel shader, screen output. Goal: a picture appears.
2. Buffers and transfers: adopt / reinterpret / texture_copy / display_transfer.
   Replace compute with the draw path, so screen buffers no longer need STORAGE and AFBC can work.
3. Drawing: resident vertices, hardware fetch, draw merging, off-screen culling.
4. Vertex shader translation, background compilation, stand-ins, precompile at boot (reuse states.rs).
5. Handheld tuning. Make it the default once it has caught up with the GLES renderer.

## Progress
- 2026-12-12 stage 1 started: the base layer engine/gpu/src/raster/vk2.rs (textures, targets, pipeline cache, dynamic state, draw, readback) is done.
  The pixel shader is generated from the GLES renderer by shaders/vk2/build.sh (only the alpha textures' bindings change, to 5..7; rerun it after changing raster.frag).
  The vertex shader reuses shaders/vk/raster.vert.spv. Test: `../test.sh vk2` (build on the VM, run on the Deck's RADV) passes. Not run on Mali.
- 2026-12-12 registers -> state/uniforms/constants (vk2/pica.rs, reusing GLES's fragment_constants) done, tests pass.
- 2026-12-12 first version of the renderer itself (vk2/renderer.rs, ZAKURO_VK2=1) installed on the handheld: vertices computed on the CPU, screen transfers on the CPU, the picture shown through memory. Waiting for the user to look at the picture.
- 2026-12-12 stage 2 installed on the handheld (adc44d6): transfers, texture copies, screen pictures, drawn buffers used as textures, adopt/reinterpret all on the GPU; the GLES used for the panel no longer prepares game shaders. Waiting for the user to look at the picture and the statistics.
- Next (stage 3): vertices computed on the GPU (hardware fetch, resident vertices), draw merging, off-screen culling.
- Still to add in vk2: switch frames when there are more than 4096 descriptor sets per frame; uploads should use a separate command buffer so they don't interrupt the draw flow.

## Stage 3 (2026-12-12): installed, awaiting device run
- vk2/shade.rs: vertex programs are translated on a thread (glsl_vk, binding 6 moved to 8), fetched arrays are bound as vertex buffers, and arrays that don't change are kept in a 48 MiB heap.
  The CPU shades while a program is being translated; geometry shaders; partial tiles.
- The pipeline cache is kept in $ZAKURO_DATA/vk2-pipelines.bin.
- Still to do: draw merging, off-screen culling.

## Redo (2026-12-12): follow the principles, run the GLES renderer's code as it is on Vulkan
vk2 is a separate renderer that did not follow the principles above. For the same picture its GPU time is about 3.7 times the GLES renderer's (3D Land). It was redone like this:
- raster/vkgl/: the subset of glow that gles.rs and gles/ use (about 110 functions), implemented on Vulkan (state tracking, pipelines, render passes).
- raster/vkes.rs, vkes/: copies of gles.rs and gles/ with `glow` replaced by vkgl; the decision logic is unchanged.
- Shaders: the GLES renderer's GLSL text is compiled to SPIR-V on the handheld with glslang (statically linked); loose uniforms are rewritten as push constants.
- Build: VM image pocket-native-build:cxx (the original image plus the g++-8 cross compiler), with libstdc++ linked statically.
- Panel output as in vk2: the screen picture is read back to memory and shown by GLES.
- Switch: ZAKURO_VKES=1. vk2 and the old renderer are kept.
- 2026-12-12 finished and installed on the handheld (4140de5, pocket-native.vkes, enabled by run-vulkan.sh when the game folder has a use-vkes file).
  With ZAKURO_VKES=1 on the Deck's RADV the whole GPU test suite passes, 156/156 (including 18 GLES tests that were pointed at vkes).
  The Vulkan validation layers were not run (the automatic mode does not allow loading downloaded libraries). Not verified on the handheld.
  Deliberate differences from the GLES renderer: three compute shaders became full-screen draws; the screen picture is read back one frame later; pipelines for translated vertex shaders are compiled in the background, and the draw is skipped until they are ready.
