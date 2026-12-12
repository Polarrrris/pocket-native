#version 450
layout(set = 0, binding = 0) uniform sampler2D source;
layout(location = 0) out vec4 color;
layout(push_constant) uniform Push {
    // the upright picture's size
    ivec2 size;
};

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    color = texelFetch(source, ivec2(size.y - 1 - at.y, size.x - 1 - at.x), 0);
}
