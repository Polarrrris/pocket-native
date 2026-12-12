#version 450
layout(set = 0, binding = 0) uniform sampler2D source;
layout(location = 0) out vec4 color;
layout(push_constant) uniform Push {
    // width, height, bytes a pixel and format of each
    ivec4 target_shape;
    ivec4 source_shape;
    // whether each is tiled
    ivec2 tiled;
    // how far into the source's memory the target starts
    int delta;
};

int place(int x, int y, int width, int bpp, int is_tiled) {
    if (is_tiled == 0) {
        return (y * width + x) * bpp;
    }
    int m = (x & 1) | ((y & 1) << 1) | ((x & 2) << 1) | ((y & 2) << 2) | ((x & 4) << 2) | ((y & 4) << 3);
    return (((y >> 3) * (width >> 3) + (x >> 3)) * 64 + m) * bpp;
}

ivec2 pixel(int index, int width, int is_tiled) {
    if (is_tiled == 0) {
        return ivec2(index % width, index / width);
    }
    int m = index & 63;
    int x = (m & 1) | ((m >> 1) & 2) | ((m >> 2) & 4);
    int y = ((m >> 1) & 1) | ((m >> 2) & 2) | ((m >> 3) & 4);
    int tile = index >> 6;
    int across = width >> 3;
    return ivec2(tile % across * 8 + x, tile / across * 8 + y);
}

uint encode(uvec4 c, int format) {
    switch (format) {
    case 0:
        return c.a | (c.b << 8) | (c.g << 16) | (c.r << 24);
    case 1:
        return c.b | (c.g << 8) | (c.r << 16);
    case 2:
        return ((c.r >> 3) << 11) | ((c.g >> 2) << 5) | (c.b >> 3);
    case 3:
        return ((c.r >> 3) << 11) | ((c.g >> 3) << 6) | ((c.b >> 3) << 1) | (c.a >= 128u ? 1u : 0u);
    default:
        return ((c.r >> 4) << 12) | ((c.g >> 4) << 8) | ((c.b >> 4) << 4) | (c.a >> 4);
    }
}

uint expand(uint value, uint bits) {
    return (value << (8u - bits)) | (value >> (2u * bits - 8u));
}

uvec4 decode(uint v, int format) {
    switch (format) {
    case 0:
        return uvec4(v >> 24, (v >> 16) & 255u, (v >> 8) & 255u, v & 255u);
    case 1:
        return uvec4((v >> 16) & 255u, (v >> 8) & 255u, v & 255u, 255u);
    case 2:
        return uvec4(expand(v >> 11, 5u), expand((v >> 5) & 63u, 6u), expand(v & 31u, 5u), 255u);
    case 3:
        return uvec4(expand(v >> 11, 5u), expand((v >> 6) & 31u, 5u), expand((v >> 1) & 31u, 5u), (v & 1u) != 0u ? 255u : 0u);
    default:
        return uvec4((v >> 12) * 17u, ((v >> 8) & 15u) * 17u, ((v >> 4) & 15u) * 17u, (v & 15u) * 17u);
    }
}

void main() {
    ivec2 at = ivec2(int(gl_FragCoord.x), target_shape.y - 1 - int(gl_FragCoord.y));
    int start = delta + place(at.x, at.y, target_shape.x, target_shape.z, tiled.x);
    uint value = 0u;
    for (int k = 0; k < target_shape.z; k++) {
        int offset = start + k;
        ivec2 p = pixel(offset / source_shape.z, source_shape.x, tiled.y);
        uvec4 c = uvec4(round(texelFetch(source, ivec2(p.x, source_shape.y - 1 - p.y), 0) * 255.0));
        value |= ((encode(c, source_shape.w) >> uint(8 * (offset % source_shape.z))) & 255u) << uint(8 * k);
    }
    color = vec4(decode(value, target_shape.w)) / 255.0;
}
