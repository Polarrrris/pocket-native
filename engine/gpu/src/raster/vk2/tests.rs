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
        depth_range: (0.0, 1.0),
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
    let mut gpu = Gpu::new(shared, None).expect("the layer starts");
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
    let (arrays, blobs) = ([(layout(), 0, 0)], [Blob::Bytes(&data)]);
    let state = state();
    // enough frames to go round them all
    for _ in 0..7 {
        for (program, expected) in [(shaded, [255u8, 127, 63, 255]), (textured, [10, 20, 30, 255])] {
            gpu.set_target(Some(color), Some(depth));
            gpu.clear(Some([0.0; 4]), Some((1.0, Some(0)))).unwrap();
            let textures = [Some((texture, sampler)), None, None, None, None, None];
            gpu.draw(&Draw { program, state: &state, blobs: &blobs, arrays: &arrays, indices: None, count: 6, textures, uniforms: &uniforms, tables: &tables, tables_id: 1, shading: &[] }).unwrap();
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

/// the registers of a plain textured draw come out as the state, the block
/// and the constants that draw it
#[test]
fn registers_drive_the_pixel_shader() {
    use crate::raster::DepthMap;
    use crate::registers::*;
    let shared = match SharedDevice::new() {
        Ok(shared) => Arc::new(shared),
        Err(error) => return eprintln!("skipped, {error}"),
    };
    let logic_ops = shared.logic_ops;
    let mut gpu = Gpu::new(shared, None).expect("the layer starts");
    let mut r = vec![0u32; 0x300];
    // stage 0 multiplies texture 0 by the vertex colour
    r[0x0C0] = 0x0003_0003;
    r[0x0C2] = 0x0001_0001;
    r[0x0C8] = 0x000F_000F;
    r[0x0D0] = 0x000F_000F;
    r[0x0D8] = 0x000F_000F;
    r[0x0F0] = 0x000F_000F;
    r[0x0F8] = 0x000F_000F;
    r[REG_COLOR_BUFFER_WRITE] = 0xF;
    r[REG_DEPTH_COLOR_MASK] = 0x1F00 | 0x51;
    r[REG_DEPTH_STENCIL_WRITE] = 3;
    // blending off leaves the logic op, which zero would make a clear
    r[REG_LOGIC_OP] = 3;
    let out = pica::output(&r, true, true, logic_ops);
    assert_eq!((out.color_mask, out.blend.is_some(), out.stencil.is_some(), out.logic_op.is_some()), (0xF, false, false, false));
    assert!(out.depth == Some((vk::CompareOp::LESS_OR_EQUAL, true)));
    let depth_map = DepthMap { scale: -1.0, offset: 0.0, w_buffer: false };
    let units = pica::Units { enabled: 1, ..Default::default() };
    let mut words = Vec::new();
    pica::uniforms(&r, units, &depth_map, false, None, &mut words);
    assert_eq!(words.len(), pica::UNIFORM_WORDS);
    let (writes_depth, depth_range) = pica::depth_range(&depth_map, false);

    let color = gpu.create_texture(SIZE, SIZE, COLOR_FORMAT).unwrap();
    let depth = gpu.create_texture(SIZE, SIZE, gpu.depth_format).unwrap();
    let texture = gpu.create_texture(4, 4, COLOR_FORMAT).unwrap();
    gpu.upload(texture, [0, 0, 4, 4], &[[200u8, 100, 40, 255]; 16].concat()).unwrap();
    let vertex = gpu.module(VERTEX).unwrap();
    let fragment = gpu.module(FRAGMENT).unwrap();
    let uniforms: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tables = vec![0u8; 64 << 10];
    let sampler = gpu.sampler(vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::SamplerAddressMode::CLAMP_TO_EDGE).unwrap();
    let data = vertices();
    let (arrays, blobs) = ([(layout(), 0, 0)], [Blob::Bytes(&data)]);
    let state = State { blend: out.blend, logic_op: out.logic_op, color_mask: out.color_mask, depth: out.depth, stencil: out.stencil, depth_range, ..state() };
    // the specialised program and the generic one draw the same
    for generic in [false, true] {
        let constants = pica::constants(&r, units, &depth_map, false, writes_depth, &words, false, generic);
        let program = gpu.program(vertex, fragment, constants);
        gpu.set_target(Some(color), Some(depth));
        gpu.clear(Some([0.0; 4]), Some((1.0, Some(0)))).unwrap();
        let textures = [Some((texture, sampler)), None, None, None, None, None];
        gpu.draw(&Draw { program, state: &state, blobs: &blobs, arrays: &arrays, indices: None, count: 6, textures, uniforms: &uniforms, tables: &tables, tables_id: 1, shading: &[] }).unwrap();
        let pixels = gpu.read_pixels(color, [5, 5, 1, 1]).unwrap();
        assert!([200u8, 50, 10, 255].iter().zip(&pixels).all(|(a, b)| a.abs_diff(*b) <= 1), "generic {generic}: {pixels:?}");
    }
}

struct Memory(Vec<u8>);

impl crate::GpuMemory for Memory {
    fn read(&mut self, addr: u32, out: &mut [u8]) {
        out.copy_from_slice(&self.0[addr as usize..][..out.len()]);
    }
    fn write(&mut self, addr: u32, data: &[u8]) {
        self.0[addr as usize..][..data.len()].copy_from_slice(data);
    }
}

/// a textured triangle over a cleared buffer goes back to guest memory in the
/// console's tiles, with its depth
#[test]
fn a_draw_is_written_back_to_memory() {
    use crate::format::{morton_offset, ColorFormat};
    use crate::raster::host::{Draw as Wanted, Geometry};
    use crate::raster::{BoundTexture, DepthMap, Lod, Screen, Wrap};
    use crate::registers::*;
    const COLOR: u32 = 0x1000;
    const DEPTH: u32 = 0x8000;
    let shared = match SharedDevice::new() {
        Ok(shared) => Arc::new(shared),
        Err(error) => return eprintln!("skipped, {error}"),
    };
    let mut renderer = renderer::Renderer::new(shared).expect("the renderer starts");
    let mut memory = Memory(vec![0; 0x20000]);
    let mut r = vec![0u32; 0x300];
    // stage 0 passes on texture 0, the rest what came before
    r[0x0C0] = 0x0003_0003;
    for stage in [0x0C8, 0x0D0, 0x0D8, 0x0F0, 0x0F8] {
        r[stage] = 0x000F_000F;
    }
    r[REG_COLOR_BUFFER_WRITE] = 0xF;
    // depth test always passes and writes, all colors written
    r[REG_DEPTH_COLOR_MASK] = 0x1F00 | 0x11;
    r[REG_DEPTH_STENCIL_WRITE] = 3;
    r[REG_LOGIC_OP] = 3;
    let texture = BoundTexture {
        texels: Arc::from(vec![[10u8, 20, 30, 255]; 64]),
        packed: None,
        replacement: None,
        drawn: None,
        linear: false,
        wrap_s: Wrap::Repeat,
        wrap_t: Wrap::Repeat,
        width: 8,
        height: 8,
        border: [0.0; 4],
        levels: 1,
        lod: Lod { bias: 0, min: 0, max: 0, linear: false, between: false },
    };
    let textures = [Some(texture), None, None];
    let vertex = |x: f32, y: f32| Screen { x, y, z: 0.0, inv_w: 1.0, color_over_w: [1.0; 4].into(), texcoords_over_w: [[0.5; 2]; 3], quaternion_over_w: [0.0; 4].into(), view_over_w: [0.0; 4].into() };
    // the window's lower left half of a 16x16 buffer
    let triangles = [[vertex(0.0, 0.0), vertex(16.0, 0.0), vertex(0.0, 16.0)]];
    let (tables, proctex, fog) = (Default::default(), Default::default(), Default::default());
    let draw = Wanted {
        registers: &r,
        target: COLOR,
        format: ColorFormat::Rgba8,
        width: 16,
        height: 16,
        scissor: [0, 0, 16, 16],
        depth: Some((DEPTH, 4)),
        depth_map: DepthMap { scale: 0.0, offset: 0.5, w_buffer: false },
        geometry: Geometry::Triangles(&triangles),
        textures: &textures,
        lighting: None,
        tables: &tables,
        proctex: false,
        proctex_tables: &proctex,
        fog: false,
        fog_table: &fog,
        fragment_state: 0,
        stand_in: false,
        skippable: false,
        small: true,
    };
    // memory holds a colour of its own where nothing draws
    memory.0[COLOR as usize..COLOR as usize + 1024].fill(0x77);
    renderer.draw(&mut memory, &draw).unwrap();
    use crate::raster::host::Transfer;
    use crate::raster::DrawnTexture;
    // shown: transferred linear on the GPU, both ways up
    const SHOWN: u32 = 0x10000;
    const FLIPPED: u32 = 0x11000;
    let transfer = |output, flip| Transfer {
        input: COLOR,
        output,
        input_width: 16,
        input_height: 16,
        output_width: 16,
        output_height: 16,
        copy: (16, 16),
        scale: (1, 1),
        flip,
        input_linear: false,
        output_tiled: false,
        input_format: ColorFormat::Rgba8,
        output_format: ColorFormat::Rgb8,
        column: 0,
    };
    assert!(renderer.display_transfer(&mut memory, &transfer(SHOWN, false)).unwrap());
    assert!(renderer.display_transfer(&mut memory, &transfer(FLIPPED, true)).unwrap());
    let screen = renderer.screen(SHOWN, (16, 16), 16, ColorFormat::Rgb8, &[]).expect("a screen");
    let (picture, _) = renderer.picture(screen).unwrap().expect("a picture");
    let at = |x: usize, y: usize| &picture[(y * 16 + x) * 4..][..4];
    // turned upright, the picture's (x, y) is memory's (15 - y, x)
    assert_eq!(at(14, 14), [10, 20, 30, 255]);
    assert_eq!(at(1, 1), [0x77, 0x77, 0x77, 255]);
    // and again through the presentation's two slots
    for _ in 0..3 {
        let (shown, _) = renderer.show(0, screen).unwrap().expect("shown");
        assert_eq!(&shown[..], &picture[..]);
        renderer.submit().unwrap();
    }

    // a drawing sampled by the next draw, whole, and a part of it copied
    let drawn = DrawnTexture { addr: COLOR, width: 16, height: 16, format: ColorFormat::Rgba8 };
    let part = DrawnTexture { addr: COLOR + 16 * 8 * 4, width: 16, height: 8, format: ColorFormat::Rgba8 };
    assert!(renderer.holds(&drawn) && renderer.holds(&part));
    for (target, source, height) in [(0x12000u32, drawn, 16), (0x13000, part, 8)] {
        let texture = BoundTexture { drawn: Some(source), texels: Arc::from(Vec::new()), width: source.width, height: source.height, ..textures[0].clone().unwrap() };
        let textures = [Some(texture), None, None];
        let sampled = Wanted { target, depth: None, textures: &textures, registers: &r, geometry: Geometry::Triangles(&triangles), scissor: [0, 0, 16, 16], ..draw };
        renderer.draw(&mut memory, &sampled).unwrap();
        renderer.sync(&mut memory, target, 1024).unwrap();
        // every coordinate 0.5, 0.5: the source's middle, which was drawn
        let pixel = &memory.0[(target + morton_offset(1, 14, 16, 4)) as usize..][..4];
        assert!(pixel == [255, 30, 20, 10] || pixel == [255, 0x77, 0x77, 0x77] || pixel == [0x77; 4], "{height}: {pixel:?}");
    }
    // a texture copy of the drawing's tiles, on the GPU
    const COPIED: u32 = 0x14000;
    renderer.draw(&mut memory, &draw).unwrap();
    assert!(renderer.texture_copy(&mut memory, COLOR, COPIED, 1024, (0, 0), (0, 0)).unwrap());
    renderer.sync(&mut memory, COPIED, 1024).unwrap();
    renderer.flush(&mut memory).unwrap();
    assert_eq!(memory.0[COPIED as usize..][..1024], memory.0[COLOR as usize..][..1024]);
    renderer.sync(&mut memory, SHOWN, 0x2000).unwrap();
    let linear = |base: u32, x: u32, y: u32| <[u8; 3]>::try_from(&memory.0[(base + (y * 16 + x) * 3) as usize..][..3]).unwrap();
    assert_eq!(linear(SHOWN, 1, 14), [30, 20, 10]);
    assert_eq!(linear(SHOWN, 14, 1), [0x77; 3]);
    assert_eq!(linear(FLIPPED, 1, 1), [30, 20, 10]);
    assert_eq!(linear(FLIPPED, 14, 14), [0x77; 3]);
    // memory's first row is the window's top
    let color = |x: u32, y: u32| <[u8; 4]>::try_from(&memory.0[(COLOR + morton_offset(x, y, 16, 4)) as usize..][..4]).unwrap();
    assert_eq!(color(1, 14), [255, 30, 20, 10], "inside, stored as ABGR");
    assert_eq!(color(14, 1), [0x77; 4], "outside, as it was");
    let depth = |x: u32, y: u32| u32::from_le_bytes(memory.0[(DEPTH + morton_offset(x, y, 16, 4)) as usize..][..4].try_into().unwrap());
    assert!(depth(1, 14).abs_diff(0x7F_FFFF) <= 2, "{:x}", depth(1, 14));
    assert_eq!(depth(14, 1), 0);
}

/// a game's vertex program over fetched arrays, translated and run by the GPU
#[test]
fn the_gpu_shades_fetched_vertices() {
    use crate::format::{morton_offset, ColorFormat};
    use crate::raster::host::{Draw as Wanted, Fetched, FetchedArray, Geometry, Input, Shading, MISSING};
    use crate::raster::DepthMap;
    use crate::registers::*;
    use crate::shader::ShaderUnit;
    const COLOR: u32 = 0x1000;
    let shared = match SharedDevice::new() {
        Ok(shared) => Arc::new(shared),
        Err(error) => return eprintln!("skipped, {error}"),
    };
    let mut renderer = renderer::Renderer::new(shared).expect("the renderer starts");
    let mut memory = Memory(vec![0; 0x20000]);
    let mut r = vec![0u32; 0x300];
    // every stage passes on what came before, the first the vertex colour
    for stage in [0x0C0, 0x0C8, 0x0D0, 0x0D8, 0x0F0, 0x0F8] {
        r[stage] = if stage == 0x0C0 { 0 } else { 0x000F_000F };
    }
    r[REG_COLOR_BUFFER_WRITE] = 0xF;
    r[REG_DEPTH_COLOR_MASK] = 0x0F00;
    r[REG_LOGIC_OP] = 3;

    // mov o0, v0; mov o1, v1; end
    let mut unit = ShaderUnit::new();
    let mov = |output: u32, input: u32| (0x13 << 26) | (output << 21) | (input << 12);
    unit.upload_programs(&[mov(0, 0), mov(1, 1), 0x22 << 26]);
    unit.upload_descriptor(0xF | (0x1B << 5));
    unit.prepare();

    let mut bytes = Vec::new();
    for [x, y] in [[-1.0f32, -1.0], [3.0, -1.0], [-1.0, 3.0]] {
        for value in [x, y, -0.5] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&[1, 0, 1, 1]);
    }
    let mut inputs = [Input::Constant([0.0, 0.0, 0.0, 1.0].into()); crate::shader::INPUT_REGISTERS];
    inputs[0] = Input::Array { array: 0, offset: 0, ty: 3, count: 3 };
    inputs[1] = Input::Array { array: 0, offset: 12, ty: 1, count: 4 };
    let mut semantics = [MISSING; 24];
    for i in 0..4 {
        semantics[i] = i as u32;
        semantics[4 + i] = 4 + i as u32;
    }
    let (tables, proctex, fog) = (Default::default(), Default::default(), Default::default());
    let textures = [None, None, None];
    let fetched = |changed| Fetched { arrays: vec![FetchedArray { bytes: Arc::from(bytes.clone()), stride: 16, changed }], inputs, first: 0 };
    // a counter clockwise triangle: cull 1 drops it, cull 2 keeps it
    for (cull, changed, drawn) in [(0, true, true), (1, false, false), (2, false, true)] {
        let fetched = fetched(changed);
        let shading = Shading { unit: &unit, inputs: &[], indices: &[0, 1, 2], semantics, viewport: (0.0, 0.0, 16.0, 16.0), cull, fetched: Some(&fetched), prepared: None };
        let draw = Wanted {
            registers: &r,
            target: COLOR,
            format: ColorFormat::Rgba8,
            width: 16,
            height: 16,
            scissor: [0, 0, 16, 16],
            depth: None,
            depth_map: DepthMap { scale: -1.0, offset: 0.0, w_buffer: false },
            geometry: Geometry::Shaded(&shading),
            textures: &textures,
            lighting: None,
            tables: &tables,
            proctex: false,
            proctex_tables: &proctex,
            fog: false,
            fog_table: &fog,
            fragment_state: 0,
            stand_in: false,
            skippable: false,
            small: false,
        };
        renderer.sync(&mut memory, COLOR, 1024).unwrap();
        renderer.flush(&mut memory).unwrap();
        memory.0[COLOR as usize..][..1024].fill(0x77);
        let started = std::time::Instant::now();
        loop {
            match renderer.draw(&mut memory, &draw) {
                Ok(()) => break,
                Err(error) => assert!(started.elapsed().as_secs() < 10, "{error}"),
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        renderer.sync(&mut memory, COLOR, 1024).unwrap();
        renderer.flush(&mut memory).unwrap();
        let pixel = <[u8; 4]>::try_from(&memory.0[(COLOR + morton_offset(3, 3, 16, 4)) as usize..][..4]).unwrap();
        // the console's bytes run alpha, blue, green, red: red and blue on
        match drawn {
            true => assert_eq!(pixel, [255, 255, 0, 255], "cull {cull}"),
            false => assert_ne!(pixel, [255, 255, 0, 255], "cull {cull}"),
        }
    }
}
