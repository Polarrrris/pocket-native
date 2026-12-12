#version 450
layout(set = 0, binding = 0) uniform sampler2D source;
layout(location = 0) out vec4 color;
layout(push_constant) uniform Push {
    vec4 levels;
    int base;
    int opaque;
};

void main() {
    vec4 texel = texelFetch(source, ivec2(int(gl_FragCoord.x), max(base - int(gl_FragCoord.y), 0)), 0);
    texel = floor(round(texel * 255.0) * (levels + 1.0) / 256.0) / levels;
    color = opaque != 0 ? vec4(texel.rgb, 1.0) : texel;
}
