# Pocket Native Vulkan: optimisation list (2026-12-12)

Sources: G = this project's GLES renderer; A = upstream Azahar; RF = Azahar RF; M = measured or found by reading the code here.
Azahar is GPL-3.0 and this project is MIT, so Azahar was used for ideas only and no code was copied.

## Done
- Vertex arrays are handed to the GPU to process, and unchanged arrays stay in GPU memory (G)
- Overlapping buffers are copied directly on the GPU (G): AA5 47% -> 70%
- Half-precision pixels (G): no measurable difference
- Half-resolution screen on AA5 (M): about 70% -> 93-99%
- One-to-one fast path for display transfers (M): AA5 reaches 100%
- plain-math and clears, in two parts (G): no measurable difference

## Not done

### A. Mali basics
1. Submit after each large render pass (A, RF)
2. Don't load or store depth that is never used (RF)
3. Keep ETC1 textures compressed (G, RF)
4. Drop the compute usage flag from colour buffers so AFBC can take effect (M, RF)
5. Narrow the barriers so vertex and fragment work can overlap (M)

### B. Per-draw cost
6. Fetch vertices in hardware (G, A)
7. Merge similar small draws (G): Mario Kart 7 is 23-36% faster on the R36S (per a source comment)
8. Skip models that are off screen (G)

### C. Avoid redundant work
9. Sample a texture directly when it comes from a buffer that was just drawn (G)
10. Turn single-colour full-screen draws into clears (RF)
11. Skip work that will never be seen, and duplicate command lists (RF); more complex
12. AA5: skip copies between buffers of different widths (M): up to about 3 ms, may corrupt the picture

### D. Shader stutter
13. Precompile the combinations seen before at boot (G, A)
14. Stand-in shaders (G, RF)
15. Several compile threads, urgent ones first (A)
16. Generate SPIR-V directly and skip the GLSL compile (RF)
17. Split the pipeline cache per game (it is currently shared by all games) (M)

### Low priority (the CPU is not the bottleneck at the moment, or the benefit is unclear)
18. Record GPU commands on a separate thread (A)
19. Arrange depth data in ordinary memory before uploading it (A)
20. spots: sample the data to check whether it changed (G)

## Without changing code
- For the GLES build of 3D Land, rebuild with `--precache` so that the 3D models' shaders are precompiled at boot

## Goal
3D Land and AA5, at fixed positions, run at a higher frame rate on the Vulkan build than on the GLES build. Install one item, measure one item, and take it out again if it has no effect.
