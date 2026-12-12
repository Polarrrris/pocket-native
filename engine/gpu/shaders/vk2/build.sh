#!/bin/sh
# SPIR-V for the Vulkan renderer from the GLES pixel shader; run after changing ../raster.frag
cd "$(dirname "$0")" || exit 1
sed 's/binding = 3) uniform sampler2D alpha0/binding = 5) uniform sampler2D alpha0/; s/binding = 4) uniform sampler2D alpha1/binding = 6) uniform sampler2D alpha1/; s/binding = 5) uniform sampler2D alpha2/binding = 7) uniform sampler2D alpha2/' ../raster.frag > raster.frag
glslc -O raster.frag -o raster.frag.spv && glslc -O -DWRITES_DEPTH raster.frag -o raster_depth.frag.spv
rc=$?; rm raster.frag
for shader in full.vert transfer.frag reinterpret.frag copy.frag upright.frag; do
    glslc -O "$shader" -o "$shader.spv" || rc=1
done
exit $rc
