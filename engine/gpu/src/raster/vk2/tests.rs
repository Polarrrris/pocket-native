use super::*;

const VERTEX: &[u8] = include_bytes!("../../../shaders/vk/raster.vert.spv");
const FRAGMENT: &[u8] = include_bytes!("../../../shaders/vk2/raster.frag.spv");
const SIZE: u32 = 64;

/// stage 0 passing on `source`, the five after it passing on what came before
fn constants(source: u32, texture_config: u32) -> [u32; CONSTANTS] {
    let mut c = [0u32; CONSTANTS];
    c[0] = source * 0x0001_0001;
    for stage in 1..6 {
        c[stage] = 0x000F_000F;
    }
    c[25] = texture_config;
    c
}

fn state() -> State {
    State {
        blend: None,
        logic_op: None,
        color_mask: 0xF,
        blend_constants: [0.0; 4],
        depth: Some((vk::CompareOp::LESS_OR_EQUAL, true)),
        stencil: None,
        cull: vk::CullModeFlags::BACK,
        front_ccw: true,
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        viewport: [0.0, 0.0, SIZE as f32, SIZE as f32],
        scissor: [0, 0, SIZE as i32, SIZE as i32],
    }
}

/// a rectangle of the lower half in GL's sense, NDC y -1 to 0, counter
/// clockwise, the vertex colour and texture coordinates the same all over
fn vertices() -> Vec<u8> {
    let corner = |x: f32, y: f32| {
        let mut v = [0.0f32; 24];
        v[..4].copy_from_slice(&[x, y, 0.0, 1.0]);
        v[4..8].copy_from_slice(&[1.0, 0.5, 0.25, 1.0]);
        v[8..10].copy_from_slice(&[0.5, 0.5]);
        v
    };
    let (a, b, c, d) = (corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 0.0), corner(-1.0, 0.0));
    [a, b, c, a, c, d].iter().flatten().flat_map(|f| f.to_le_bytes()).collect()
}

fn layout() -> Array {
    Array { stride: 96, attributes: (0..6).map(|i| (i, vk::Format::R32G32B32A32_SFLOAT, i * 16)).collect() }
}

#[test]
fn the_gles_pixel_shader_draws_where_gl_would() {
    let shared = match SharedDevice::new() {
        Ok(shared) => Arc::new(shared),
        Err(error) => return eprintln!("skipped, {error}"),
    };
    let mut gpu = Gpu::new(shared).expect("the layer starts");
    let color = gpu.create_texture(SIZE, SIZE, COLOR_FORMAT).unwrap();
    let depth = gpu.create_texture(SIZE, SIZE, gpu.depth_format).unwrap();
    let texture = gpu.create_texture(4, 4, COLOR_FORMAT).unwrap();
    gpu.upload(texture, [0, 0, 4, 4], &[[10u8, 20, 30, 255]; 16].concat()).unwrap();
    let vertex = gpu.module(VERTEX).unwrap();
    let fragment = gpu.module(FRAGMENT).unwrap();
    // the vertex colour, then texture 0
    let shaded = gpu.program(vertex, fragment, constants(0, 0));
    let textured = gpu.program(vertex, fragment, constants(3, 1));
    let (uniforms, tables) = (vec![0u8; 440 * 4], vec![0u8; 64 << 10]);
    let sampler = gpu.sampler(vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::SamplerAddressMode::CLAMP_TO_EDGE).unwrap();
    let data = vertices();
    let arrays = [(layout(), data.as_slice())];
    let state = state();
    // enough frames to go round them all
    for _ in 0..7 {
        for (program, expected) in [(shaded, [255u8, 127, 63, 255]), (textured, [10, 20, 30, 255])] {
            gpu.set_target(Some(color), Some(depth));
            gpu.clear(Some([0.0; 4]), Some((1.0, 0))).unwrap();
            let textures = [Some((texture, sampler)), None, None, None, None, None];
            gpu.draw(&Draw { program, state: &state, arrays: &arrays, indices: None, count: 6, textures, uniforms: &uniforms, tables: &tables }).unwrap();
            let pixels = gpu.read_pixels(color, [0, 0, SIZE, SIZE]).unwrap();
            let at = |x: u32, y: u32| <[u8; 4]>::try_from(&pixels[((y * SIZE + x) * 4) as usize..][..4]).unwrap();
            let near = |a: [u8; 4], b: [u8; 4]| a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 1);
            // GL's first rows are the lower half
            assert!(near(at(5, 5), expected), "{:?} not {expected:?}", at(5, 5));
            assert!(near(at(SIZE - 1, SIZE / 2 - 1), expected), "{:?}", at(SIZE - 1, SIZE / 2 - 1));
            assert_eq!(at(5, SIZE / 2), [0; 4]);
            assert_eq!(at(5, SIZE - 1), [0; 4]);
        }
    }
}
