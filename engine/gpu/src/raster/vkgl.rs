//! the part of OpenGL ES the GLES renderer calls, on Vulkan: vkes is that
//! renderer's code with `glow` standing for this. names, arguments and
//! meanings are glow's; only what the renderer uses is here.
//!
//! texture rows lie as GL has them, the first at t = 0, so window and clip
//! coordinates carry over unflipped and only the winding turns round.

mod counters;
mod pipeline;
mod record;
mod shader;

pub use glow::*;
pub(crate) use record::Recorder;

use pipeline::{Linked, Shared};
use shader::{Meta, Uniform, PUSH_BYTES};
use std::cell::{Cell, RefCell, RefMut};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::sync::Arc;

macro_rules! names {
    ($($name:ident),*) => {$(
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub NonZeroU32);
    )*};
}
names!(Texture, Framebuffer, Program, Shader, Buffer, Sampler, Query, VertexArray, Renderbuffer);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fence(pub u64);

#[derive(Debug, Clone, Copy)]
pub struct UniformLocation(pub u32);

pub(crate) struct ShaderObject {
    vertex: bool,
    source: String,
    built: Option<Result<Stage, String>>,
}

/// one stage compiled on its own, its loose uniforms from the block's start.
#[derive(Clone)]
struct Stage {
    words: Vec<u32>,
    meta: Meta,
    end: u32,
}

fn build_stage(source: &str, vertex: bool, from: u32) -> Result<Stage, String> {
    let (mut meta, mut end) = (Meta::default(), from);
    let source = shader::adapt(source, vertex, &mut meta, &mut end)?;
    Ok(Stage { words: shader::compile(&source, vertex)?, meta, end })
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Slot {
    pub buffer: u32,
    pub offset: u32,
    pub format: i32,
    pub stride: u32,
}

#[derive(Default, Clone)]
pub(crate) struct Array {
    pub enabled: u16,
    pub slots: [Slot; 16],
    pub elements: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SamplerState {
    pub min: u32,
    pub mag: u32,
    pub min_lod: i32,
    pub max_lod: i32,
    pub wrap: [u32; 2],
}

impl Default for SamplerState {
    fn default() -> SamplerState {
        SamplerState { min: NEAREST, mag: NEAREST, min_lod: 0, max_lod: 0, wrap: [CLAMP_TO_EDGE; 2] }
    }
}

/// what GL keeps bound and switched, all a draw reads.
pub(crate) struct State {
    pub unit: usize,
    pub textures: [u32; 6],
    pub samplers: [u32; 6],
    pub read: u32,
    pub draw: u32,
    pub array_buffer: u32,
    pub other_buffer: u32,
    pub vertex_array: u32,
    pub arrays: HashMap<u32, Array>,
    pub framebuffers: HashMap<u32, [u32; 2]>,
    pub sampler_states: HashMap<u32, SamplerState>,
    /// buffer, offset and size bound at bindings 3, 6 and 4.
    pub ranges: [(u32, u32, u32); 3],
    pub program: u32,
    pub push: HashMap<u32, [u8; PUSH_BYTES]>,
    pub scissor_test: bool,
    pub blending: bool,
    pub depth_test: bool,
    pub stencil_test: bool,
    pub culling: bool,
    pub scissor: [i32; 4],
    pub viewport: [i32; 4],
    pub color_mask: u8,
    pub depth_mask: bool,
    pub depth_func: u32,
    pub depth_range: [f32; 2],
    /// compare, reference, compare mask
    pub stencil_func: (u32, i32, u32),
    pub stencil_op: [u32; 3],
    pub stencil_mask: u32,
    pub front_face: u32,
    pub cull_face: u32,
    pub equations: [u32; 2],
    pub factors: [u32; 4],
    pub blend_color: [f32; 4],
    pub constants: [[f32; 4]; 16],
    pub clear_color: [f32; 4],
    shaders: HashMap<u32, ShaderObject>,
    attached: HashMap<u32, Vec<u32>>,
    logs: HashMap<u32, String>,
}

impl Default for State {
    fn default() -> State {
        let mut constants = [[0.0; 4]; 16];
        constants.iter_mut().for_each(|value| value[3] = 1.0);
        State {
            unit: 0,
            textures: [0; 6],
            samplers: [0; 6],
            read: 0,
            draw: 0,
            array_buffer: 0,
            other_buffer: 0,
            vertex_array: 0,
            arrays: Default::default(),
            framebuffers: Default::default(),
            sampler_states: Default::default(),
            ranges: [(0, 0, 0); 3],
            program: 0,
            push: Default::default(),
            scissor_test: false,
            blending: false,
            depth_test: false,
            stencil_test: false,
            culling: false,
            scissor: [0; 4],
            viewport: [0; 4],
            color_mask: 0xF,
            depth_mask: true,
            depth_func: LESS,
            depth_range: [0.0, 1.0],
            stencil_func: (ALWAYS, 0, !0),
            stencil_op: [KEEP; 3],
            stencil_mask: !0,
            front_face: CCW,
            cull_face: BACK,
            equations: [FUNC_ADD; 2],
            factors: [ONE, ZERO, ONE, ZERO],
            blend_color: [0.0; 4],
            constants,
            clear_color: [0.0; 4],
            shaders: Default::default(),
            attached: Default::default(),
            logs: Default::default(),
        }
    }
}

pub struct Share(Arc<Shared>);

impl Share {
    pub fn context(&self) -> Context {
        Context::on(self.0.clone())
    }
}

pub struct Context {
    shared: Arc<Shared>,
    state: RefCell<State>,
    recorder: RefCell<Option<Recorder>>,
    extensions: HashSet<String>,
    /// the draw a query is to go round.
    query: Cell<u32>,
}

fn name(n: u32) -> NonZeroU32 {
    NonZeroU32::new(n.max(1)).unwrap()
}

/// what a program is saved as.
const BINARY: u32 = 0x564B_4553;

fn put(out: &mut Vec<u8>, word: u32) {
    out.extend_from_slice(&word.to_le_bytes());
}

fn take(bytes: &mut &[u8]) -> Option<u32> {
    let (word, rest) = bytes.split_first_chunk::<4>()?;
    *bytes = rest;
    Some(u32::from_le_bytes(*word))
}

fn encode(linked: &Linked) -> Vec<u8> {
    let mut out = Vec::new();
    put(&mut out, linked.meta.inputs as u32);
    put(&mut out, linked.meta.units as u32 | (linked.meta.translated as u32) << 8);
    put(&mut out, linked.meta.uniforms.len() as u32);
    for uniform in &linked.meta.uniforms {
        put(&mut out, uniform.offset);
        put(&mut out, uniform.name.len() as u32);
        out.extend_from_slice(uniform.name.as_bytes());
    }
    for words in [&linked.vertex, &linked.fragment] {
        put(&mut out, words.len() as u32);
        words.iter().for_each(|&word| put(&mut out, word));
    }
    out
}

fn decode(mut bytes: &[u8]) -> Option<(Meta, [Vec<u32>; 2])> {
    let bytes = &mut bytes;
    let (inputs, units) = (take(bytes)? as u16, take(bytes)?);
    let mut meta = Meta { inputs, units: units as u8, translated: units >> 8 != 0, uniforms: Vec::new() };
    for _ in 0..take(bytes)? {
        let offset = take(bytes)?;
        let (name, rest) = bytes.split_at_checked(take(bytes)? as usize)?;
        meta.uniforms.push(Uniform { offset, name: String::from_utf8(name.to_vec()).ok()? });
        *bytes = rest;
    }
    let mut stages = [Vec::new(), Vec::new()];
    for stage in &mut stages {
        for _ in 0..take(bytes)? {
            stage.push(take(bytes)?);
        }
    }
    Some((meta, stages))
}

#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
impl Context {
    /// a context on a device of its own.
    pub fn new(cache_path: Option<std::path::PathBuf>) -> Result<Context, String> {
        let device = Arc::new(crate::raster::vulkan::own_device()?);
        Ok(Context::on(Shared::new(device, cache_path)?))
    }

    fn on(shared: Arc<Shared>) -> Context {
        let extensions = ["GL_EXT_buffer_storage", "GL_OES_compressed_ETC1_RGB8_texture"].map(str::to_owned).into();
        Context { shared, state: Default::default(), recorder: Default::default(), extensions, query: Cell::new(0) }
    }

    /// what another thread makes a context of its own from, for building the
    /// programs the first draws with.
    pub fn share(&self) -> Share {
        Share(self.shared.clone())
    }

    fn state(&self) -> RefMut<'_, State> {
        self.state.borrow_mut()
    }

    fn recorder(&self) -> RefMut<'_, Recorder> {
        RefMut::map(self.recorder.borrow_mut(), |recorder| recorder.get_or_insert_with(|| Recorder::new(self.shared.clone()).expect("a Vulkan command pool")))
    }

    fn new_name(&self) -> NonZeroU32 {
        name(self.shared.name())
    }

    fn linked(&self, program: u32) -> Option<Arc<Linked>> {
        self.shared.programs.lock().unwrap().get(&program).cloned()
    }

    /// pipelines built and the milliseconds that took, since asked last.
    pub fn built(&self) -> [u32; 2] {
        self.shared.compiled.each_ref().map(|count| count.swap(0, std::sync::atomic::Ordering::Relaxed))
    }

    /// render passes begun and draws left out for want of a pipeline, since
    /// asked last, and the time spent waiting for the GPU.
    pub fn counted(&self) -> (u32, u32, std::time::Duration) {
        self.recorder().counted()
    }

    pub fn save_cache(&self) {
        self.shared.save_cache();
    }

    /// what has been recorded goes to the GPU.
    pub unsafe fn submit(&self) {
        self.recorder().submit();
    }

    pub unsafe fn get_parameter_string(&self, parameter: u32) -> String {
        // SAFETY: a query on the device's GPU
        let properties = unsafe { self.shared.device.instance.get_physical_device_properties(self.shared.device.physical) };
        match parameter {
            VERSION => format!("Vulkan {}.{}", ash::vk::api_version_major(properties.api_version), ash::vk::api_version_minor(properties.api_version)),
            _ => format!("Vulkan {}", properties.device_name_as_c_str().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default()),
        }
    }

    pub unsafe fn get_parameter_i32(&self, parameter: u32) -> i32 {
        // SAFETY: as above
        let limits = unsafe { self.shared.device.instance.get_physical_device_properties(self.shared.device.physical) }.limits;
        match parameter {
            UNIFORM_BUFFER_OFFSET_ALIGNMENT => limits.min_uniform_buffer_offset_alignment as i32,
            SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT => limits.min_storage_buffer_offset_alignment as i32,
            MAX_VERTEX_ATTRIBS => limits.max_vertex_input_attributes.min(16) as i32,
            MAX_TEXTURE_SIZE => limits.max_image_dimension2_d as i32,
            _ => 0,
        }
    }

    pub fn supported_extensions(&self) -> &HashSet<String> {
        &self.extensions
    }

    pub unsafe fn get_error(&self) -> u32 {
        NO_ERROR
    }

    pub unsafe fn max_shader_compiler_threads(&self, _count: u32) {}

    pub unsafe fn pixel_store_i32(&self, _parameter: u32, _value: i32) {}

    // names

    pub unsafe fn create_texture(&self) -> Result<Texture, String> {
        Ok(Texture(self.new_name()))
    }

    pub unsafe fn create_framebuffer(&self) -> Result<Framebuffer, String> {
        let made = Framebuffer(self.new_name());
        self.state().framebuffers.insert(made.0.get(), [0, 0]);
        Ok(made)
    }

    pub unsafe fn create_buffer(&self) -> Result<Buffer, String> {
        Ok(Buffer(self.new_name()))
    }

    pub unsafe fn create_vertex_array(&self) -> Result<VertexArray, String> {
        let made = VertexArray(self.new_name());
        self.state().arrays.insert(made.0.get(), Array::default());
        Ok(made)
    }

    pub unsafe fn create_sampler(&self) -> Result<Sampler, String> {
        let made = Sampler(self.new_name());
        let fresh = SamplerState { min: NEAREST_MIPMAP_LINEAR, mag: LINEAR, min_lod: -1000, max_lod: 1000, wrap: [REPEAT; 2] };
        self.state().sampler_states.insert(made.0.get(), fresh);
        Ok(made)
    }

    pub unsafe fn create_query(&self) -> Result<Query, String> {
        let made = Query(self.new_name());
        self.recorder().create_query(made.0.get())?;
        Ok(made)
    }

    pub unsafe fn create_renderbuffer(&self) -> Result<Renderbuffer, String> {
        Err("no renderbuffers on Vulkan".to_owned())
    }

    pub unsafe fn delete_texture(&self, texture: Texture) {
        self.recorder().delete_texture(texture.0.get());
    }

    pub unsafe fn delete_framebuffer(&self, framebuffer: Framebuffer) {
        self.state().framebuffers.remove(&framebuffer.0.get());
    }

    pub unsafe fn delete_buffer(&self, buffer: Buffer) {
        self.recorder().delete_buffer(buffer.0.get());
    }

    pub unsafe fn is_buffer(&self, buffer: Buffer) -> bool {
        self.recorder().is_buffer(buffer.0.get())
    }

    // textures and samplers

    pub unsafe fn active_texture(&self, unit: u32) {
        self.state().unit = ((unit - TEXTURE0) as usize).min(5);
    }

    pub unsafe fn bind_texture(&self, _target: u32, texture: Option<Texture>) {
        let mut state = self.state();
        let unit = state.unit;
        state.textures[unit] = texture.map_or(0, |texture| texture.0.get());
    }

    pub unsafe fn bind_sampler(&self, unit: u32, sampler: Option<Sampler>) {
        if let Some(held) = self.state().samplers.get_mut(unit as usize) {
            *held = sampler.map_or(0, |sampler| sampler.0.get());
        }
    }

    fn bound_texture(&self) -> u32 {
        let state = self.state();
        state.textures[state.unit]
    }

    pub unsafe fn tex_storage_2d(&self, _target: u32, levels: i32, format: u32, width: i32, height: i32) {
        let texture = self.bound_texture();
        if let Err(error) = self.recorder().storage(texture, levels.max(1) as u32, format, width.max(1) as u32, height.max(1) as u32) {
            log::error!("could not make a {width}x{height} texture, {error}");
        }
    }

    pub unsafe fn tex_parameter_i32(&self, _target: u32, parameter: u32, value: i32) {
        let texture = self.bound_texture();
        self.recorder().parameter(texture, parameter, value as u32);
    }

    pub unsafe fn tex_sub_image_2d(&self, _target: u32, level: i32, x: i32, y: i32, width: i32, height: i32, _format: u32, _ty: u32, pixels: PixelUnpackData) {
        let PixelUnpackData::Slice(Some(bytes)) = pixels else { return };
        let texture = self.bound_texture();
        self.recorder().upload(texture, level as u32, [x, y, width, height], bytes);
    }

    pub unsafe fn compressed_tex_sub_image_2d(&self, _target: u32, level: i32, x: i32, y: i32, width: i32, height: i32, _format: u32, pixels: CompressedPixelUnpackData) {
        let CompressedPixelUnpackData::Slice(bytes) = pixels else { return };
        let texture = self.bound_texture();
        self.recorder().upload(texture, level as u32, [x, y, width, height], bytes);
    }

    pub unsafe fn sampler_parameter_i32(&self, sampler: Sampler, parameter: u32, value: i32) {
        if let Some(held) = self.state().sampler_states.get_mut(&sampler.0.get()) {
            match parameter {
                TEXTURE_MIN_FILTER => held.min = value as u32,
                TEXTURE_MAG_FILTER => held.mag = value as u32,
                TEXTURE_WRAP_S => held.wrap[0] = value as u32,
                TEXTURE_WRAP_T => held.wrap[1] = value as u32,
                _ => {}
            }
        }
    }

    pub unsafe fn sampler_parameter_f32(&self, sampler: Sampler, parameter: u32, value: f32) {
        if let Some(held) = self.state().sampler_states.get_mut(&sampler.0.get()) {
            match parameter {
                TEXTURE_MIN_LOD => held.min_lod = value as i32,
                TEXTURE_MAX_LOD => held.max_lod = value as i32,
                _ => {}
            }
        }
    }

    // framebuffers

    pub unsafe fn bind_framebuffer(&self, target: u32, framebuffer: Option<Framebuffer>) {
        let framebuffer = framebuffer.map_or(0, |framebuffer| framebuffer.0.get());
        let mut state = self.state();
        if target != READ_FRAMEBUFFER {
            state.draw = framebuffer;
        }
        if target != DRAW_FRAMEBUFFER {
            state.read = framebuffer;
        }
    }

    pub unsafe fn framebuffer_texture_2d(&self, target: u32, attachment: u32, _texture_target: u32, texture: Option<Texture>, _level: i32) {
        let mut state = self.state();
        let framebuffer = if target == READ_FRAMEBUFFER { state.read } else { state.draw };
        if let Some(held) = state.framebuffers.get_mut(&framebuffer) {
            held[(attachment != COLOR_ATTACHMENT0) as usize] = texture.map_or(0, |texture| texture.0.get());
        }
    }

    pub unsafe fn draw_buffers(&self, _buffers: &[u32]) {}

    pub unsafe fn read_buffer(&self, _source: u32) {}

    pub unsafe fn check_framebuffer_status(&self, _target: u32) -> u32 {
        FRAMEBUFFER_COMPLETE
    }

    pub unsafe fn invalidate_framebuffer(&self, _target: u32, _attachments: &[u32]) {}

    pub unsafe fn clear_color(&self, red: f32, green: f32, blue: f32, alpha: f32) {
        self.state().clear_color = [red, green, blue, alpha];
    }

    pub unsafe fn clear(&self, mask: u32) {
        let (attachments, color) = {
            let state = self.state();
            (state.framebuffers.get(&state.draw).copied().unwrap_or_default(), state.clear_color)
        };
        let mut recorder = self.recorder();
        if mask & COLOR_BUFFER_BIT != 0 {
            recorder.clear_color(attachments[0], color);
        }
        if mask & DEPTH_BUFFER_BIT != 0 {
            recorder.clear_depth(attachments[1], 1.0, 0);
        }
    }

    fn drawn(&self) -> [u32; 2] {
        let state = self.state();
        state.framebuffers.get(&state.draw).copied().unwrap_or_default()
    }

    pub unsafe fn clear_buffer_f32_slice(&self, target: u32, _buffer: u32, values: &[f32]) {
        let attachments = self.drawn();
        if target == COLOR && values.len() >= 4 {
            self.recorder().clear_color(attachments[0], [values[0], values[1], values[2], values[3]]);
        }
    }

    pub unsafe fn clear_buffer_depth_stencil(&self, _target: u32, _buffer: u32, depth: f32, stencil: i32) {
        let attachments = self.drawn();
        self.recorder().clear_depth(attachments[1], depth, stencil as u32);
    }

    pub unsafe fn blit_framebuffer(&self, x0: i32, y0: i32, x1: i32, y1: i32, to_x0: i32, to_y0: i32, to_x1: i32, to_y1: i32, mask: u32, filter: u32) {
        let (from, to) = {
            let state = self.state();
            let attachments = |framebuffer| state.framebuffers.get(&framebuffer).copied().unwrap_or_default();
            (attachments(state.read), attachments(state.draw))
        };
        let at = usize::from(mask & COLOR_BUFFER_BIT == 0);
        self.recorder().blit(from[at], to[at], [x0, y0, x1, y1], [to_x0, to_y0, to_x1, to_y1], filter == LINEAR);
    }

    fn read_source(&self) -> u32 {
        let state = self.state();
        state.framebuffers.get(&state.read).map_or(0, |attachments| attachments[0])
    }

    pub unsafe fn read_pixels(&self, x: i32, y: i32, width: i32, height: i32, _format: u32, _ty: u32, pixels: PixelPackData) {
        let PixelPackData::Slice(Some(out)) = pixels else { return };
        let texture = self.read_source();
        self.recorder().read(texture, [x, y, width, height], out);
    }

    /// reads the bound framebuffer without waiting for the GPU where it can:
    /// what was asked for under `key` the time before comes back, with its
    /// tag, and the first time this one's, waited for.
    pub unsafe fn read_pixels_later(&self, key: u64, tag: u64, width: i32, height: i32) -> Option<(Vec<u8>, u64)> {
        let texture = self.read_source();
        self.recorder().read_later(key, tag, texture, width, height)
    }

    // buffers

    pub unsafe fn bind_buffer(&self, target: u32, buffer: Option<Buffer>) {
        let buffer = buffer.map_or(0, |buffer| buffer.0.get());
        let mut state = self.state();
        match target {
            ARRAY_BUFFER => state.array_buffer = buffer,
            ELEMENT_ARRAY_BUFFER => {
                let array = state.vertex_array;
                if let Some(array) = state.arrays.get_mut(&array) {
                    array.elements = buffer;
                }
                state.other_buffer = buffer;
            }
            _ => state.other_buffer = buffer,
        }
    }

    fn buffer_at(&self, target: u32) -> u32 {
        let state = self.state();
        match target {
            ARRAY_BUFFER => state.array_buffer,
            ELEMENT_ARRAY_BUFFER => state.arrays.get(&state.vertex_array).map_or(state.other_buffer, |array| array.elements),
            _ => state.other_buffer,
        }
    }

    pub unsafe fn bind_buffer_range(&self, target: u32, binding: u32, buffer: Option<Buffer>, offset: i32, size: i32) {
        let buffer = buffer.map_or(0, |buffer| buffer.0.get());
        let mut state = self.state();
        let at = match binding {
            3 => 0,
            6 => 1,
            _ => 2,
        };
        state.ranges[at] = (buffer, offset as u32, size as u32);
        state.other_buffer = buffer;
        let _ = target;
    }

    fn allocate(&self, target: u32, size: usize, data: Option<&[u8]>) {
        let buffer = self.buffer_at(target);
        if let Err(error) = self.recorder().buffer(buffer, size, data) {
            log::error!("could not make a buffer of {size} bytes, {error}");
        }
    }

    pub unsafe fn buffer_storage(&self, target: u32, size: i32, data: Option<&[u8]>, _flags: u32) {
        self.allocate(target, size as usize, data);
    }

    pub unsafe fn buffer_data_size(&self, target: u32, size: i32, _usage: u32) {
        self.allocate(target, size as usize, None);
    }

    pub unsafe fn buffer_data_u8_slice(&self, target: u32, data: &[u8], _usage: u32) {
        self.allocate(target, data.len(), Some(data));
    }

    pub unsafe fn map_buffer_range(&self, target: u32, offset: i32, _length: i32, _access: u32) -> *mut u8 {
        let buffer = self.buffer_at(target);
        let mapped = self.recorder().mapped(buffer);
        // SAFETY: the caller's range lies inside the buffer
        if mapped.is_null() { mapped } else { unsafe { mapped.add(offset as usize) } }
    }

    pub unsafe fn unmap_buffer(&self, _target: u32) {}

    // fences and queries

    pub unsafe fn fence_sync(&self, _condition: u32, _flags: u32) -> Result<Fence, String> {
        Ok(Fence(self.recorder().serial()))
    }

    pub unsafe fn client_wait_sync(&self, fence: Fence, _flags: u32, _timeout: i32) -> u32 {
        self.recorder().wait(fence.0);
        CONDITION_SATISFIED
    }

    pub unsafe fn delete_sync(&self, _fence: Fence) {}

    pub unsafe fn finish(&self) {
        let mut recorder = self.recorder();
        let serial = recorder.serial();
        recorder.wait(serial);
    }

    pub unsafe fn begin_query(&self, _target: u32, query: Query) {
        self.recorder().reset_query(query.0.get());
        self.query.set(query.0.get());
    }

    pub unsafe fn end_query(&self, _target: u32) {
        self.query.set(0);
    }

    pub unsafe fn get_query_parameter_u32(&self, query: Query, parameter: u32) -> u32 {
        let (result, available) = self.recorder().query_result(query.0.get());
        if parameter == QUERY_RESULT_AVAILABLE { available as u32 } else { result }
    }

    // state

    fn switch(&self, capability: u32, on: bool) {
        let mut state = self.state();
        match capability {
            SCISSOR_TEST => state.scissor_test = on,
            BLEND => state.blending = on,
            DEPTH_TEST => state.depth_test = on,
            STENCIL_TEST => state.stencil_test = on,
            CULL_FACE => state.culling = on,
            _ => {}
        }
    }

    pub unsafe fn enable(&self, capability: u32) {
        self.switch(capability, true);
    }

    pub unsafe fn disable(&self, capability: u32) {
        self.switch(capability, false);
    }

    pub unsafe fn scissor(&self, x: i32, y: i32, width: i32, height: i32) {
        self.state().scissor = [x, y, width, height];
    }

    pub unsafe fn viewport(&self, x: i32, y: i32, width: i32, height: i32) {
        self.state().viewport = [x, y, width, height];
    }

    pub unsafe fn color_mask(&self, red: bool, green: bool, blue: bool, alpha: bool) {
        self.state().color_mask = red as u8 | (green as u8) << 1 | (blue as u8) << 2 | (alpha as u8) << 3;
    }

    pub unsafe fn depth_mask(&self, on: bool) {
        self.state().depth_mask = on;
    }

    pub unsafe fn depth_func(&self, func: u32) {
        self.state().depth_func = func;
    }

    pub unsafe fn depth_range_f32(&self, near: f32, far: f32) {
        self.state().depth_range = [near, far];
    }

    pub unsafe fn stencil_func(&self, func: u32, reference: i32, mask: u32) {
        self.state().stencil_func = (func, reference, mask);
    }

    pub unsafe fn stencil_op(&self, fail: u32, depth_fail: u32, pass: u32) {
        self.state().stencil_op = [fail, depth_fail, pass];
    }

    pub unsafe fn stencil_mask(&self, mask: u32) {
        self.state().stencil_mask = mask;
    }

    pub unsafe fn front_face(&self, mode: u32) {
        self.state().front_face = mode;
    }

    pub unsafe fn cull_face(&self, mode: u32) {
        self.state().cull_face = mode;
    }

    pub unsafe fn blend_equation_separate(&self, rgb: u32, alpha: u32) {
        self.state().equations = [rgb, alpha];
    }

    pub unsafe fn blend_func_separate(&self, src_rgb: u32, dst_rgb: u32, src_alpha: u32, dst_alpha: u32) {
        self.state().factors = [src_rgb, dst_rgb, src_alpha, dst_alpha];
    }

    pub unsafe fn blend_func(&self, src: u32, dst: u32) {
        self.state().factors = [src, dst, src, dst];
    }

    pub unsafe fn blend_color(&self, red: f32, green: f32, blue: f32, alpha: f32) {
        self.state().blend_color = [red, green, blue, alpha];
    }

    // vertex arrays

    pub unsafe fn bind_vertex_array(&self, array: Option<VertexArray>) {
        self.state().vertex_array = array.map_or(0, |array| array.0.get());
    }

    fn array(&self, change: impl FnOnce(&mut Array, u32)) {
        let mut state = self.state();
        let (bound, buffer) = (state.vertex_array, state.array_buffer);
        if let Some(array) = state.arrays.get_mut(&bound) {
            change(array, buffer);
        }
    }

    pub unsafe fn enable_vertex_attrib_array(&self, slot: u32) {
        self.array(|array, _| array.enabled |= 1 << slot);
    }

    pub unsafe fn disable_vertex_attrib_array(&self, slot: u32) {
        self.array(|array, _| array.enabled &= !(1 << slot));
    }

    pub unsafe fn vertex_attrib_pointer_f32(&self, slot: u32, count: i32, ty: u32, _normalized: bool, stride: i32, offset: i32) {
        use ash::vk::Format as F;
        let formats = match ty {
            BYTE => [F::R8_SSCALED, F::R8G8_SSCALED, F::R8G8B8_SSCALED, F::R8G8B8A8_SSCALED],
            UNSIGNED_BYTE => [F::R8_USCALED, F::R8G8_USCALED, F::R8G8B8_USCALED, F::R8G8B8A8_USCALED],
            SHORT => [F::R16_SSCALED, F::R16G16_SSCALED, F::R16G16B16_SSCALED, F::R16G16B16A16_SSCALED],
            _ => [F::R32_SFLOAT, F::R32G32_SFLOAT, F::R32G32B32_SFLOAT, F::R32G32B32A32_SFLOAT],
        };
        let format = formats[(count.clamp(1, 4) - 1) as usize].as_raw();
        self.array(|array, buffer| array.slots[slot as usize] = Slot { buffer, offset: offset as u32, format, stride: stride as u32 });
    }

    pub unsafe fn vertex_attrib_4_f32(&self, slot: u32, x: f32, y: f32, z: f32, w: f32) {
        self.state().constants[slot as usize] = [x, y, z, w];
    }

    // draws

    pub unsafe fn draw_arrays(&self, _mode: u32, first: i32, count: i32) {
        let state = self.state();
        self.recorder().draw(&state, self.query.get(), record::Call::Arrays { first: first as u32, count: count as u32 });
    }

    pub unsafe fn draw_elements_base_vertex(&self, _mode: u32, count: i32, ty: u32, offset: i32, base: i32) {
        let state = self.state();
        self.recorder().draw(&state, self.query.get(), record::Call::Elements { count: count as u32, short: ty == UNSIGNED_SHORT, offset: offset as u32, base });
    }

    pub unsafe fn draw_elements(&self, mode: u32, count: i32, ty: u32, offset: i32) {
        // SAFETY: the same draw from vertex 0
        unsafe { self.draw_elements_base_vertex(mode, count, ty, offset, 0) };
    }

    // programs

    pub unsafe fn create_shader(&self, stage: u32) -> Result<Shader, String> {
        let made = Shader(self.new_name());
        self.state().shaders.insert(made.0.get(), ShaderObject { vertex: stage == VERTEX_SHADER, source: String::new(), built: None });
        Ok(made)
    }

    pub unsafe fn shader_source(&self, shader: Shader, source: &str) {
        if let Some(held) = self.state().shaders.get_mut(&shader.0.get()) {
            (held.source, held.built) = (source.to_owned(), None);
        }
    }

    pub unsafe fn compile_shader(&self, shader: Shader) {
        let Some((source, vertex)) = self.state().shaders.get(&shader.0.get()).map(|held| (held.source.clone(), held.vertex)) else { return };
        let built = build_stage(&source, vertex, 0);
        if let Some(held) = self.state().shaders.get_mut(&shader.0.get()) {
            held.built = Some(built);
        }
    }

    fn compiled(&self, shader: Shader) -> Option<Result<(), String>> {
        self.state().shaders.get(&shader.0.get()).and_then(|held| held.built.as_ref().map(|built| built.as_ref().map(|_| ()).map_err(String::clone)))
    }

    pub unsafe fn get_shader_compile_status(&self, shader: Shader) -> bool {
        matches!(self.compiled(shader), Some(Ok(())))
    }

    pub unsafe fn get_shader_info_log(&self, shader: Shader) -> String {
        self.compiled(shader).and_then(Result::err).unwrap_or_default()
    }

    pub unsafe fn delete_shader(&self, shader: Shader) {
        self.state().shaders.remove(&shader.0.get());
    }

    pub unsafe fn create_program(&self) -> Result<Program, String> {
        Ok(Program(self.new_name()))
    }

    pub unsafe fn attach_shader(&self, program: Program, shader: Shader) {
        self.state().attached.entry(program.0.get()).or_default().push(shader.0.get());
    }

    pub unsafe fn detach_shader(&self, program: Program, shader: Shader) {
        if let Some(held) = self.state().attached.get_mut(&program.0.get()) {
            held.retain(|&held| held != shader.0.get());
        }
    }

    fn keep(&self, program: u32, meta: Meta, [vertex, fragment]: [Vec<u32>; 2]) -> Result<(), String> {
        let modules = [self.shared.module(&vertex)?, self.shared.module(&fragment)?];
        if let Some(to) = &self.shared.dump {
            for (stage, words) in [("vert", &vertex), ("frag", &fragment)] {
                let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                if let Err(error) = std::fs::write(to.join(format!("{program}.{stage}.spv")), bytes) {
                    log::warn!("could not write a shader, {error}");
                }
            }
        }
        let linked = Linked { vertex, fragment, modules, meta };
        self.shared.programs.lock().unwrap().insert(program, Arc::new(linked));
        Ok(())
    }

    fn link(&self, program: u32) -> Result<(), String> {
        let mut stages: [Option<(String, Stage)>; 2] = [None, None];
        {
            let state = self.state();
            for shader in state.attached.get(&program).into_iter().flatten() {
                let Some(shader) = state.shaders.get(shader) else { continue };
                let built = shader.built.clone().ok_or("a stage was not compiled")??;
                stages[usize::from(!shader.vertex)] = Some((shader.source.clone(), built));
            }
        }
        let [Some((_, vertex)), Some((source, mut fragment))] = stages else { return Err("a stage is missing".to_owned()) };
        // both stages' loose uniforms share the one block
        if vertex.end > 0 && fragment.end > 0 {
            fragment = build_stage(&source, false, vertex.end)?;
        }
        let mut meta = vertex.meta;
        meta.units |= fragment.meta.units;
        meta.uniforms.extend(fragment.meta.uniforms);
        self.keep(program, meta, [vertex.words, fragment.words])
    }

    pub unsafe fn link_program(&self, program: Program) {
        if let Err(error) = self.link(program.0.get()) {
            self.state().logs.insert(program.0.get(), error);
        }
    }

    pub unsafe fn get_program_link_status(&self, program: Program) -> bool {
        self.linked(program.0.get()).is_some()
    }

    pub unsafe fn get_program_info_log(&self, program: Program) -> String {
        self.state().logs.get(&program.0.get()).cloned().unwrap_or_default()
    }

    pub unsafe fn program_binary_retrievable_hint(&self, _program: Program, _on: bool) {}

    pub unsafe fn get_program_binary(&self, program: Program) -> Option<ProgramBinary> {
        self.linked(program.0.get()).map(|linked| ProgramBinary { buffer: encode(&linked), format: BINARY })
    }

    pub unsafe fn program_binary(&self, program: Program, binary: &ProgramBinary) {
        if binary.format != BINARY {
            return;
        }
        if let Some((meta, words)) = decode(&binary.buffer) {
            if let Err(error) = self.keep(program.0.get(), meta, words) {
                log::warn!("a saved program did not load, {error}");
            }
        }
    }

    pub unsafe fn delete_program(&self, program: Program) {
        self.shared.programs.lock().unwrap().remove(&program.0.get());
        let mut state = self.state();
        state.attached.remove(&program.0.get());
        state.logs.remove(&program.0.get());
        state.push.remove(&program.0.get());
    }

    pub unsafe fn use_program(&self, program: Option<Program>) {
        self.state().program = program.map_or(0, |program| program.0.get());
    }

    pub unsafe fn get_uniform_location(&self, program: Program, name: &str) -> Option<UniformLocation> {
        let linked = self.linked(program.0.get())?;
        linked.meta.uniforms.iter().find(|uniform| uniform.name == name).map(|uniform| UniformLocation(uniform.offset))
    }

    fn set(&self, program: Option<u32>, location: Option<&UniformLocation>, words: &[[u8; 4]]) {
        let Some(&UniformLocation(at)) = location else { return };
        let mut state = self.state();
        let program = program.unwrap_or(state.program);
        let push = state.push.entry(program).or_insert([0; PUSH_BYTES]);
        if let Some(out) = push.get_mut(at as usize..at as usize + words.len() * 4) {
            out.copy_from_slice(words.as_flattened());
        }
    }

    pub unsafe fn uniform_1_i32(&self, location: Option<&UniformLocation>, x: i32) {
        self.set(None, location, &[x.to_le_bytes()]);
    }

    pub unsafe fn uniform_2_i32(&self, location: Option<&UniformLocation>, x: i32, y: i32) {
        self.set(None, location, &[x.to_le_bytes(), y.to_le_bytes()]);
    }

    pub unsafe fn uniform_4_i32(&self, location: Option<&UniformLocation>, x: i32, y: i32, z: i32, w: i32) {
        self.set(None, location, &[x, y, z, w].map(i32::to_le_bytes));
    }

    pub unsafe fn uniform_4_i32_slice(&self, location: Option<&UniformLocation>, values: &[i32]) {
        let words: Vec<_> = values.iter().map(|value| value.to_le_bytes()).collect();
        self.set(None, location, &words);
    }

    pub unsafe fn uniform_2_f32(&self, location: Option<&UniformLocation>, x: f32, y: f32) {
        self.set(None, location, &[x.to_le_bytes(), y.to_le_bytes()]);
    }

    pub unsafe fn uniform_4_f32(&self, location: Option<&UniformLocation>, x: f32, y: f32, z: f32, w: f32) {
        self.set(None, location, &[x, y, z, w].map(f32::to_le_bytes));
    }

    pub unsafe fn uniform_4_f32_slice(&self, location: Option<&UniformLocation>, values: &[f32]) {
        let words: Vec<_> = values.iter().map(|value| value.to_le_bytes()).collect();
        self.set(None, location, &words);
    }

    pub unsafe fn program_uniform_1_i32(&self, program: Program, location: Option<&UniformLocation>, x: i32) {
        self.set(Some(program.0.get()), location, &[x.to_le_bytes()]);
    }
}
