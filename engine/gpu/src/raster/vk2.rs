//! the Vulkan renderer being rewritten after the GLES one (REWRITE.md). this
//! is its lowest part, what the GLES renderer asks of GL: textures, targets,
//! programs and draws, on Vulkan 1.3. rows lie as GL has them, the first at
//! NDC y -1, so nothing is flipped on the way; only the front face turns over.

#![allow(dead_code)]

use crate::device::SharedDevice;
use ash::vk;
use std::collections::HashMap;
use std::sync::Arc;

mod pica;
mod shade;
pub(crate) mod renderer;
#[cfg(test)]
mod tests;

const FRAMES: usize = 6;
const RING_SIZE: u64 = 8 << 20;
/// draws recorded past which the next pass to open hands them to the GPU first
const DRAWS_BEFORE_SUBMIT: u32 = 40;
/// bytes of push constants a pass takes
const PASS_WORDS: usize = 16;
const SETS_A_FRAME: u32 = 4096;
pub(crate) const CONSTANTS: usize = 30;
pub(crate) const UNITS: usize = 6;
/// bindings of the textures, units 0 to 2 then their alphas
const SAMPLER_BINDINGS: [u32; UNITS] = [0, 1, 2, 5, 6, 7];
const UNIFORM_BINDING: u32 = 3;
const TABLES_BINDING: u32 = 4;
/// the translated vertex shaders' block: glsl_vk has it at 6, which here is a
/// sampler's
const SHADING_BINDING: u32 = 8;
pub(crate) const SHADING_WORDS: usize = 96 * 4 + 4 * 4 + 4 + 24 + 4 + 4 + 16 * 4 + 16 * 4;
const SHADING_SIZE: u64 = SHADING_WORDS as u64 * 4;
/// vertex arrays that stay the same go once into this and stay
const HEAP_SIZE: u64 = 48 << 20;

pub(crate) const COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

fn failed(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |error| format!("could not {what}, {error}")
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TextureId(u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ProgramId(u32);

/// one vertex array: its stride, and the attributes read from it
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Array {
    pub(crate) stride: u32,
    /// location, format and offset
    pub(crate) attributes: Vec<(u32, vk::Format, u32)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Blend {
    pub(crate) color: (vk::BlendOp, vk::BlendFactor, vk::BlendFactor),
    pub(crate) alpha: (vk::BlendOp, vk::BlendFactor, vk::BlendFactor),
}

/// what a pipeline is built for; the rest of the state is set as draws go
#[derive(Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    program: ProgramId,
    arrays: Vec<Array>,
    blend: Option<Blend>,
    logic_op: Option<vk::LogicOp>,
    color_mask: u8,
    color: vk::Format,
    depth: vk::Format,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Stencil {
    pub(crate) compare: vk::CompareOp,
    pub(crate) fail: vk::StencilOp,
    pub(crate) pass: vk::StencilOp,
    pub(crate) depth_fail: vk::StencilOp,
    pub(crate) compare_mask: u32,
    pub(crate) write_mask: u32,
    pub(crate) reference: u32,
}

#[derive(Clone, PartialEq)]
pub(crate) struct State {
    pub(crate) blend: Option<Blend>,
    pub(crate) logic_op: Option<vk::LogicOp>,
    pub(crate) color_mask: u8,
    pub(crate) blend_constants: [f32; 4],
    /// the compare and whether depth is written, None with the test off
    pub(crate) depth: Option<(vk::CompareOp, bool)>,
    pub(crate) stencil: Option<Stencil>,
    pub(crate) cull: vk::CullModeFlags,
    /// the face GL calls front when this is counter clockwise
    pub(crate) front_ccw: bool,
    pub(crate) topology: vk::PrimitiveTopology,
    pub(crate) viewport: [f32; 4],
    pub(crate) scissor: [i32; 4],
    /// where the depth range ends, as glDepthRangef takes it
    pub(crate) depth_range: (f32, f32),
}

/// bytes a draw's vertex bindings read: put up with the draw, or, unchanging,
/// kept on the GPU under the address they are held at.
pub(crate) enum Blob<'a> {
    Bytes(&'a [u8]),
    Kept(&'a Arc<[u8]>),
}

impl Blob<'_> {
    fn bytes(&self) -> &[u8] {
        match self {
            Blob::Bytes(bytes) => bytes,
            Blob::Kept(bytes) => bytes,
        }
    }
}

pub(crate) struct Draw<'a> {
    pub(crate) program: ProgramId,
    pub(crate) state: &'a State,
    pub(crate) blobs: &'a [Blob<'a>],
    /// each vertex binding's layout, the blob it reads and from which byte
    pub(crate) arrays: &'a [(Array, usize, u64)],
    pub(crate) indices: Option<(&'a [u8], vk::IndexType)>,
    pub(crate) count: u32,
    pub(crate) textures: [Option<(TextureId, vk::Sampler)>; UNITS],
    pub(crate) uniforms: &'a [u8],
    pub(crate) tables: &'a [u8],
    /// what tells these tables from others: the same are put up once a frame
    pub(crate) tables_id: u64,
    /// the vertex shader's block, empty for vertices already placed
    pub(crate) shading: &'a [u8],
}

struct Texture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    width: u32,
    height: u32,
    layout: vk::ImageLayout,
}

#[derive(Clone, Copy)]
struct Program {
    vertex: vk::ShaderModule,
    fragment: vk::ShaderModule,
    constants: [u32; CONSTANTS],
}

/// numbers as the GPU reads them, the machines this runs on being little endian
pub(crate) fn as_bytes<T: Copy + 'static>(values: &[T]) -> &[u8] {
    const { assert!(cfg!(target_endian = "little")) };
    // SAFETY: only used for f32, u16 and u32, which have no padding
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn build(device: &ash::Device, cache: vk::PipelineCache, layout: vk::PipelineLayout, program: Program, key: &PipelineKey) -> Result<vk::Pipeline, String> {
    let entries: [vk::SpecializationMapEntry; CONSTANTS] = std::array::from_fn(|i| vk::SpecializationMapEntry { constant_id: i as u32, offset: i as u32 * 4, size: 4 });
    let data: Vec<u8> = program.constants.iter().flat_map(|c| c.to_ne_bytes()).collect();
    let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(program.vertex).name(c"main"),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(program.fragment).name(c"main").specialization_info(&specialization),
    ];
    let bindings: Vec<_> = key.arrays.iter().enumerate().map(|(i, a)| vk::VertexInputBindingDescription { binding: i as u32, stride: a.stride, input_rate: vk::VertexInputRate::VERTEX }).collect();
    let attributes: Vec<_> = key
        .arrays
        .iter()
        .enumerate()
        .flat_map(|(i, a)| a.attributes.iter().map(move |&(location, format, offset)| vk::VertexInputAttributeDescription { location, binding: i as u32, format, offset }))
        .collect();
    let input = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&bindings).vertex_attribute_descriptions(&attributes);
    // the class of topology is fixed here, which one of it is set as drawn
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default();
    let mut attachment = vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::from_raw(key.color_mask as u32));
    if let Some(blend) = key.blend {
        attachment = attachment
            .blend_enable(true)
            .color_blend_op(blend.color.0)
            .src_color_blend_factor(blend.color.1)
            .dst_color_blend_factor(blend.color.2)
            .alpha_blend_op(blend.alpha.0)
            .src_alpha_blend_factor(blend.alpha.1)
            .dst_alpha_blend_factor(blend.alpha.2);
    }
    let attachments = [attachment];
    let mut blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
    if let Some(op) = key.logic_op {
        blend = blend.logic_op_enable(true).logic_op(op);
    }
    use vk::DynamicState as D;
    let states = [
        D::VIEWPORT,
        D::SCISSOR,
        D::BLEND_CONSTANTS,
        D::CULL_MODE,
        D::FRONT_FACE,
        D::PRIMITIVE_TOPOLOGY,
        D::DEPTH_TEST_ENABLE,
        D::DEPTH_WRITE_ENABLE,
        D::DEPTH_COMPARE_OP,
        D::STENCIL_TEST_ENABLE,
        D::STENCIL_OP,
        D::STENCIL_COMPARE_MASK,
        D::STENCIL_WRITE_MASK,
        D::STENCIL_REFERENCE,
    ];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let colors = [key.color];
    let mut rendering = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(key.depth).stencil_attachment_format(key.depth);
    if key.color != vk::Format::UNDEFINED {
        rendering = rendering.color_attachment_formats(&colors);
    } else {
        blend = blend.attachments(&[]);
    }
    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering)];
    // SAFETY: everything the create info points at lives until here
    let pipeline = unsafe { device.create_graphics_pipelines(cache, &info, None) }.map_err(|(_, e)| format!("could not create a pipeline, {e}"))?[0];
    Ok(pipeline)
}

/// threads that compile the pipelines draws do not wait for
const COMPILERS: usize = 2;

struct Compiler {
    jobs: std::sync::mpsc::Sender<(PipelineKey, Program)>,
    done: std::sync::mpsc::Receiver<(PipelineKey, Result<vk::Pipeline, String>, std::time::Duration)>,
}

impl Compiler {
    fn new(shared: &Arc<SharedDevice>, cache: vk::PipelineCache, layout: vk::PipelineLayout) -> Result<Compiler, String> {
        let (jobs, queued) = std::sync::mpsc::channel::<(PipelineKey, Program)>();
        let (made, done) = std::sync::mpsc::channel();
        let queued = Arc::new(std::sync::Mutex::new(queued));
        for _ in 0..COMPILERS {
            let (shared, queued, made) = (shared.clone(), queued.clone(), made.clone());
            std::thread::Builder::new()
                .name("vk2-pipelines".into())
                .spawn(move || loop {
                    let Ok((key, program)) = queued.lock().map(|queued| queued.recv()).unwrap_or(Err(std::sync::mpsc::RecvError)) else { break };
                    // the thread keeps the device alive, the cache takes care of itself
                    let started = std::time::Instant::now();
                    let pipeline = build(&shared.device, cache, layout, program, &key);
                    if made.send((key, pipeline, started.elapsed())).is_err() {
                        break;
                    }
                })
                .map_err(|error| error.to_string())?;
        }
        Ok(Compiler { jobs, done })
    }
}

struct Ring {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    used: u64,
}

struct Frame {
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    ring: Ring,
    sets: vk::DescriptorPool,
    /// waited on before this frame is used again
    submitted: bool,
    /// textures deleted while this frame could still read them
    garbage: Vec<Texture>,
    /// how many times it has been recorded
    serial: u64,
}

/// a buffer the host reads pictures back from, filled by the GPU.
pub(crate) struct Readback {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    len: u64,
    /// whether the CPU sees the GPU's writes without being told
    coherent: bool,
    /// the frame that fills it, and which recording of it
    filled: Option<(usize, u64)>,
}

pub(crate) struct Gpu {
    shared: Arc<SharedDevice>,
    device: ash::Device,
    memory_types: vk::PhysicalDeviceMemoryProperties,
    pub(crate) depth_format: vk::Format,
    uniform_alignment: u64,
    storage_alignment: u64,
    pool: vk::CommandPool,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    pipelines: HashMap<PipelineKey, vk::Pipeline>,
    modules: Vec<vk::ShaderModule>,
    programs: Vec<Program>,
    samplers: HashMap<(vk::Filter, vk::SamplerAddressMode, vk::SamplerAddressMode), vk::Sampler>,
    textures: HashMap<TextureId, Texture>,
    next_texture: u32,
    blank: TextureId,
    frames: Vec<Frame>,
    frame: usize,
    recording: bool,
    /// the targets draws go to, and whether a pass on them is open
    target: (Option<TextureId>, Option<TextureId>),
    rendering: bool,
    /// the set written last and what it holds, reused while a draw's textures
    /// stay the same, its blocks moving by their dynamic offsets
    set: Option<([Option<(TextureId, vk::Sampler)>; UNITS], u64, u64, vk::DescriptorSet)>,
    /// sets taken from the frame's pool
    sets_used: u32,
    /// the tables last put in the frame's ring, and where
    tables_at: Option<(u64, u64)>,
    draws: u32,
    /// the passes copies and transfers run as, their own set and constants
    pass_set_layout: vk::DescriptorSetLayout,
    pass_layout: vk::PipelineLayout,
    pass_vertex: vk::ShaderModule,
    passes: HashMap<(vk::ShaderModule, vk::Format), vk::Pipeline>,
    readbacks: Vec<Readback>,
    heap: Ring,
    /// what the heap holds, by address, with the bytes so it is not reused
    kept: HashMap<usize, (u64, Arc<[u8]>)>,
    cache_path: Option<std::path::PathBuf>,
    compiler: Compiler,
    compiling: HashMap<PipelineKey, std::time::Instant>,
    failed: std::collections::HashSet<PipelineKey>,
    /// pipelines the other threads made, the time in all and the longest
    pub(crate) compiled: (u32, std::time::Duration, std::time::Duration),
    /// passes opened and the pixels they cover, and what closed them
    pub(crate) passes_begun: (u32, u64),
    pub(crate) passes_ended: HashMap<&'static str, u32>,
    /// pipelines made since the cache was last saved
    unsaved: u32,
    /// time spent waiting for the GPU and how often, since last asked
    pub(crate) waited: (std::time::Duration, u32),
}

/// the stages and accesses that use an image in a layout
fn usage_of(layout: vk::ImageLayout) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    match layout {
        L::COLOR_ATTACHMENT_OPTIMAL => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE),
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE),
        L::SHADER_READ_ONLY_OPTIMAL => (S::FRAGMENT_SHADER, A::SHADER_SAMPLED_READ),
        L::TRANSFER_SRC_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_READ),
        L::TRANSFER_DST_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_WRITE),
        _ => (S::NONE, A::NONE),
    }
}

impl Gpu {
    pub(crate) fn new(shared: Arc<SharedDevice>, cache_path: Option<std::path::PathBuf>) -> Result<Gpu, String> {
        let (instance, device, physical) = (shared.instance.clone(), shared.device.clone(), shared.physical);
        // SAFETY: everything is made from the live device, with create infos
        // that outlive their calls
        unsafe {
            let properties = instance.get_physical_device_properties(physical);
            let memory_types = instance.get_physical_device_memory_properties(physical);
            let depth_format = super::vulkan::depth_format(&instance, physical).ok_or("the GPU can't draw into a depth and stencil format")?;
            let pool = device
                .create_command_pool(&vk::CommandPoolCreateInfo::default().flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER).queue_family_index(shared.family), None)
                .map_err(failed("create a command pool"))?;
            let bindings: Vec<_> = SAMPLER_BINDINGS
                .iter()
                .map(|&binding| (binding, vk::DescriptorType::COMBINED_IMAGE_SAMPLER))
                .chain([(UNIFORM_BINDING, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC), (TABLES_BINDING, vk::DescriptorType::STORAGE_BUFFER_DYNAMIC), (SHADING_BINDING, vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)])
                .map(|(binding, kind)| {
                    let stage = if binding == SHADING_BINDING { vk::ShaderStageFlags::VERTEX } else { vk::ShaderStageFlags::FRAGMENT };
                    vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(kind).descriptor_count(1).stage_flags(stage)
                })
                .collect();
            let set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).map_err(failed("create a set layout"))?;
            let set_layouts = [set_layout];
            let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts), None).map_err(failed("create a pipeline layout"))?;
            // the driver checks the data is for this GPU
            let saved = cache_path.as_ref().and_then(|path| std::fs::read(path).ok()).unwrap_or_default();
            let cache = device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&saved), None)
                .or_else(|_| device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None))
                .map_err(failed("create a pipeline cache"))?;
            let commands = device
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(FRAMES as u32))
                .map_err(failed("allocate command buffers"))?;
            let mut gpu = Gpu {
                compiler: Compiler::new(&shared, cache, layout)?,
                compiling: HashMap::new(),
                failed: Default::default(),
                compiled: Default::default(),
                passes_begun: Default::default(),
                passes_ended: Default::default(),
                shared,
                device,
                memory_types,
                depth_format,
                uniform_alignment: properties.limits.min_uniform_buffer_offset_alignment.max(16),
                storage_alignment: properties.limits.min_storage_buffer_offset_alignment.max(16),
                pool,
                set_layout,
                layout,
                cache,
                pipelines: HashMap::new(),
                modules: Vec::new(),
                programs: Vec::new(),
                samplers: HashMap::new(),
                textures: HashMap::new(),
                next_texture: 0,
                blank: TextureId(0),
                frames: Vec::new(),
                frame: 0,
                recording: false,
                target: (None, None),
                rendering: false,
                set: None,
                sets_used: 0,
                tables_at: None,
                draws: 0,
                pass_set_layout: vk::DescriptorSetLayout::null(),
                pass_layout: vk::PipelineLayout::null(),
                pass_vertex: vk::ShaderModule::null(),
                passes: HashMap::new(),
                readbacks: Vec::new(),
                heap: Ring { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), mapped: std::ptr::null_mut(), used: 0 },
                kept: HashMap::new(),
                cache_path,
                unsaved: 0,
                waited: Default::default(),
            };
            let bindings = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            gpu.heap = gpu.ring(HEAP_SIZE)?;
            gpu.pass_set_layout = gpu.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).map_err(failed("create a set layout"))?;
            let set_layouts = [gpu.pass_set_layout];
            let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::FRAGMENT, offset: 0, size: PASS_WORDS as u32 * 4 }];
            gpu.pass_layout = gpu.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges), None).map_err(failed("create a pipeline layout"))?;
            gpu.pass_vertex = gpu.module(include_bytes!("../../shaders/vk2/full.vert.spv"))?;
            for commands in commands {
                let fence = gpu.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(failed("create a fence"))?;
                let ring = gpu.ring(RING_SIZE)?;
                let sizes = [
                    vk::DescriptorPoolSize::default().ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).descriptor_count(SETS_A_FRAME * UNITS as u32),
                    vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC).descriptor_count(SETS_A_FRAME),
                    vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC).descriptor_count(SETS_A_FRAME * 2),
                ];
                let sets = gpu
                    .device
                    .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(SETS_A_FRAME).pool_sizes(&sizes), None)
                    .map_err(failed("create a descriptor pool"))?;
                gpu.frames.push(Frame { commands, fence, ring, sets, submitted: false, garbage: Vec::new(), serial: 0 });
            }
            gpu.blank = gpu.create_texture(1, 1, COLOR_FORMAT)?;
            gpu.upload(gpu.blank, [0, 0, 1, 1], &[0; 4])?;
            Ok(gpu)
        }
    }

    fn memory(&self, requirements: vk::MemoryRequirements, wanted: vk::MemoryPropertyFlags) -> Result<vk::DeviceMemory, String> {
        let kind = (0..self.memory_types.memory_type_count)
            .find(|&i| requirements.memory_type_bits & (1 << i) != 0 && self.memory_types.memory_types[i as usize].property_flags.contains(wanted))
            .ok_or("no memory of the kind wanted")?;
        // SAFETY: the type was found among the device's
        unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(kind), None) }.map_err(failed("allocate memory"))
    }

    fn ring(&self, size: u64) -> Result<Ring, String> {
        use vk::BufferUsageFlags as U;
        // SAFETY: the buffer is bound to memory of its own, mapped for good
        unsafe {
            let info = vk::BufferCreateInfo::default().size(size).usage(U::VERTEX_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST);
            let buffer = self.device.create_buffer(&info, None).map_err(failed("create a buffer"))?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            use vk::MemoryPropertyFlags as M;
            let memory = self
                .memory(requirements, M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED)
                .or_else(|_| self.memory(requirements, M::HOST_VISIBLE | M::HOST_COHERENT))?;
            self.device.bind_buffer_memory(buffer, memory, 0).map_err(failed("bind a buffer"))?;
            let mapped = self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(failed("map a buffer"))? as *mut u8;
            Ok(Ring { buffer, memory, mapped, used: 0 })
        }
    }

    /// the frame's command buffer, begun if it was not.
    fn commands(&mut self) -> Result<vk::CommandBuffer, String> {
        let frame = &mut self.frames[self.frame];
        if !self.recording {
            // SAFETY: the fence is waited on before what the frame held is
            // let go and its buffer recorded again
            unsafe {
                if frame.submitted {
                    let since = std::time::Instant::now();
                    self.device.wait_for_fences(&[frame.fence], true, u64::MAX).map_err(failed("wait for the GPU"))?;
                    self.waited.0 += since.elapsed();
                    self.device.reset_fences(&[frame.fence]).map_err(failed("reset a fence"))?;
                    frame.submitted = false;
                }
                self.device.reset_descriptor_pool(frame.sets, vk::DescriptorPoolResetFlags::empty()).map_err(failed("reset a descriptor pool"))?;
                self.device
                    .begin_command_buffer(frame.commands, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                    .map_err(failed("begin a command buffer"))?;
            }
            frame.ring.used = 0;
            frame.serial += 1;
            for texture in std::mem::take(&mut frame.garbage) {
                self.destroy(texture);
            }
            self.set = None;
            self.sets_used = 0;
            self.tables_at = None;
            self.recording = true;
        }
        Ok(self.frames[self.frame].commands)
    }

    /// makes room in the frame's ring, handing the frame over when it is full.
    fn room(&mut self, len: u64) -> Result<(), String> {
        self.commands()?;
        if self.frames[self.frame].ring.used + len > RING_SIZE {
            if len > RING_SIZE {
                return Err(format!("{len} bytes do not fit the ring"));
            }
            self.end_pass("a full ring");
            self.flush()?;
            self.commands()?;
        }
        Ok(())
    }

    /// copies bytes into the ring, which room() made sure has space.
    fn push(&mut self, bytes: &[u8], alignment: u64) -> u64 {
        let ring = &mut self.frames[self.frame].ring;
        let at = ring.used.next_multiple_of(alignment);
        // SAFETY: within the mapped buffer, as room() checked
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring.mapped.add(at as usize), bytes.len()) };
        ring.used = at + bytes.len() as u64;
        at
    }

    pub(crate) fn create_texture(&mut self, width: u32, height: u32, format: vk::Format) -> Result<TextureId, String> {
        use vk::ImageUsageFlags as U;
        let depth = format == self.depth_format;
        let aspect = if depth { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::COLOR };
        let compressed = matches!(format, vk::Format::ETC2_R8G8B8_UNORM_BLOCK | vk::Format::EAC_R11_UNORM_BLOCK);
        let mut usage = U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
        if depth {
            usage |= U::DEPTH_STENCIL_ATTACHMENT;
        } else if !compressed {
            // no STORAGE: Mali keeps a target compressed (AFBC) without it
            usage |= U::COLOR_ATTACHMENT;
        }
        // SAFETY: the image gets memory of its own before its view is made
        let texture = unsafe {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width, height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage);
            let image = self.device.create_image(&info, None).map_err(failed("create an image"))?;
            let memory = self.memory(self.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            self.device.bind_image_memory(image, memory, 0).map_err(failed("bind an image"))?;
            // sampled depth reads the depth alone
            let seen = if depth { vk::ImageAspectFlags::DEPTH } else { aspect };
            let view = self
                .device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(if depth { seen | vk::ImageAspectFlags::STENCIL } else { seen }).level_count(1).layer_count(1)),
                    None,
                )
                .map_err(failed("create an image view"))?;
            Texture { image, memory, view, format, aspect, width, height, layout: vk::ImageLayout::UNDEFINED }
        };
        self.next_texture += 1;
        let id = TextureId(self.next_texture);
        self.textures.insert(id, texture);
        Ok(id)
    }

    pub(crate) fn delete_texture(&mut self, id: TextureId) {
        if self.target.0 == Some(id) || self.target.1 == Some(id) {
            self.end_pass("a texture gone");
            self.target = (None, None);
        }
        if let Some(texture) = self.textures.remove(&id) {
            self.set = None;
            // let go when the last frame that may read it comes round: this
            // one if it is recording, else the one handed over last
            let last = if self.recording { self.frame } else { (self.frame + FRAMES - 1) % FRAMES };
            self.frames[last].garbage.push(texture);
        }
    }

    fn destroy(&self, texture: Texture) {
        // SAFETY: no frame the GPU is running reads it any more
        unsafe {
            self.device.destroy_image_view(texture.view, None);
            self.device.destroy_image(texture.image, None);
            self.device.free_memory(texture.memory, None);
        }
    }

    /// moves an image to the layout its next use wants, after its last one.
    fn transition(&mut self, id: TextureId, layout: vk::ImageLayout) -> Result<(), String> {
        let texture = self.textures.get(&id).ok_or("no such texture")?;
        let (old, image, aspect) = (texture.layout, texture.image, texture.aspect);
        let written = matches!(old, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        if old == layout && !written {
            return Ok(());
        }
        self.end_pass("a drawn texture read");
        let commands = self.commands()?;
        let (source, source_access) = usage_of(old);
        let (target, target_access) = usage_of(layout);
        let barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(source)
            .src_access_mask(source_access)
            .dst_stage_mask(target)
            .dst_access_mask(target_access)
            .old_layout(old)
            .new_layout(layout)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1))];
        // SAFETY: recording, outside a pass
        unsafe { self.device.cmd_pipeline_barrier2(commands, &vk::DependencyInfo::default().image_memory_barriers(&barrier)) };
        self.textures.get_mut(&id).expect("just read").layout = layout;
        Ok(())
    }

    /// writes a rectangle, x, y, width and height, of a texture.
    pub(crate) fn upload(&mut self, id: TextureId, rect: [u32; 4], bytes: &[u8]) -> Result<(), String> {
        let aspect = self.textures.get(&id).ok_or("no such texture")?.aspect;
        self.write(id, aspect, rect, bytes)
    }

    /// writes rows of a depth and stencil texture, the depth as 24 bits
    pub(crate) fn upload_depth(&mut self, id: TextureId, rect: [u32; 4], depth: &[u32], stencil: &[u8]) -> Result<(), String> {
        let float = self.depth_format == vk::Format::D32_SFLOAT_S8_UINT;
        let depth: Vec<u8> = depth.iter().flat_map(|&d| if float { (d as f32 / 0xFF_FFFF as f32).to_le_bytes() } else { d.to_le_bytes() }).collect();
        self.write(id, vk::ImageAspectFlags::DEPTH, rect, &depth)?;
        self.write(id, vk::ImageAspectFlags::STENCIL, rect, stencil)
    }

    fn write(&mut self, id: TextureId, aspect: vk::ImageAspectFlags, rect: [u32; 4], bytes: &[u8]) -> Result<(), String> {
        self.room(bytes.len() as u64 + 16)?;
        self.end_pass("an upload");
        self.transition(id, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
        let at = self.push(bytes, 16);
        let texture = &self.textures[&id];
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(at)
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
            .image_offset(vk::Offset3D { x: rect[0] as i32, y: rect[1] as i32, z: 0 })
            .image_extent(vk::Extent3D { width: rect[2], height: rect[3], depth: 1 })];
        let frame = &self.frames[self.frame];
        // SAFETY: recording, the image in the layout the copy names
        unsafe { self.device.cmd_copy_buffer_to_image(frame.commands, frame.ring.buffer, texture.image, texture.layout, &region) };
        Ok(())
    }

    /// reads a colour texture's rectangle back, waiting on the GPU.
    pub(crate) fn read_pixels(&mut self, id: TextureId, rect: [u32; 4]) -> Result<Vec<u8>, String> {
        self.read(id, vk::ImageAspectFlags::COLOR, rect, 4)
    }

    /// reads a depth and stencil texture back: the depth as 24 bits, and the
    /// stencil.
    pub(crate) fn read_depth(&mut self, id: TextureId, rect: [u32; 4]) -> Result<(Vec<u32>, Vec<u8>), String> {
        let float = self.depth_format == vk::Format::D32_SFLOAT_S8_UINT;
        let depth = self.read(id, vk::ImageAspectFlags::DEPTH, rect, 4)?;
        let depth = depth
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| if float { (f32::from_le_bytes(b).clamp(0.0, 1.0) * 0xFF_FFFF as f32).round() as u32 } else { u32::from_le_bytes(b) & 0xFF_FFFF })
            .collect();
        let stencil = self.read(id, vk::ImageAspectFlags::STENCIL, rect, 1)?;
        Ok((depth, stencil))
    }

    fn read(&mut self, id: TextureId, aspect: vk::ImageAspectFlags, rect: [u32; 4], bytes_each: u32) -> Result<Vec<u8>, String> {
        let len = (rect[2] * rect[3] * bytes_each) as u64;
        self.room(len + 16)?;
        self.end_pass("a read back");
        self.transition(id, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let ring = &mut self.frames[self.frame].ring;
        let at = ring.used.next_multiple_of(16);
        ring.used = at + len;
        let texture = &self.textures[&id];
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(at)
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
            .image_offset(vk::Offset3D { x: rect[0] as i32, y: rect[1] as i32, z: 0 })
            .image_extent(vk::Extent3D { width: rect[2], height: rect[3], depth: 1 })];
        let frame = &self.frames[self.frame];
        let commands = frame.commands;
        // SAFETY: as in write, with the write made visible to the host
        unsafe {
            self.device.cmd_copy_image_to_buffer(commands, texture.image, texture.layout, frame.ring.buffer, &region);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            self.device.cmd_pipeline_barrier2(commands, &vk::DependencyInfo::default().memory_barriers(&barrier));
        }
        let ran = self.frame;
        self.flush()?;
        let frame = &self.frames[ran];
        // SAFETY: the fence says the copy is done, within the mapped buffer
        unsafe {
            let since = std::time::Instant::now();
            self.device.wait_for_fences(&[frame.fence], true, u64::MAX).map_err(failed("wait for the GPU"))?;
            self.waited.0 += since.elapsed();
            self.waited.1 += 1;
            Ok(std::slice::from_raw_parts(frame.ring.mapped.add(at as usize), len as usize).to_vec())
        }
    }

    /// hands the recorded work to the GPU.
    pub(crate) fn flush(&mut self) -> Result<(), String> {
        if !self.recording {
            return Ok(());
        }
        self.end_pass("a submit");
        let frame = &mut self.frames[self.frame];
        let commands = [frame.commands];
        // SAFETY: the buffer is recording, on the one thread that submits
        unsafe {
            self.device.end_command_buffer(frame.commands).map_err(failed("end a command buffer"))?;
            self.device.queue_submit(self.shared.queue, &[vk::SubmitInfo::default().command_buffers(&commands)], frame.fence).map_err(failed("submit"))?;
        }
        frame.submitted = true;
        self.recording = false;
        self.draws = 0;
        self.frame = (self.frame + 1) % FRAMES;
        Ok(())
    }

    /// the textures draws go to from here on, as binding a framebuffer does.
    pub(crate) fn set_target(&mut self, color: Option<TextureId>, depth: Option<TextureId>) {
        if self.target != (color, depth) {
            self.end_pass("another target");
            self.target = (color, depth);
        }
    }

    fn end_pass(&mut self, why: &'static str) {
        if self.rendering {
            *self.passes_ended.entry(why).or_default() += 1;
            // SAFETY: a pass is open in the recording buffer
            unsafe { self.device.cmd_end_rendering(self.frames[self.frame].commands) };
            self.rendering = false;
        }
    }

    /// clears a rectangle of the whole target, or the whole of it.
    pub(crate) fn clear(&mut self, color: Option<[f32; 4]>, depth: Option<(f32, Option<u32>)>) -> Result<(), String> {
        let extent = self.begin_pass()?;
        let mut attachments = Vec::with_capacity(2);
        if let Some(float32) = color {
            attachments.push(vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, color_attachment: 0, clear_value: vk::ClearValue { color: vk::ClearColorValue { float32 } } });
        }
        if let Some((depth, stencil)) = depth {
            let mut aspect_mask = vk::ImageAspectFlags::DEPTH;
            if stencil.is_some() {
                aspect_mask |= vk::ImageAspectFlags::STENCIL;
            }
            attachments.push(vk::ClearAttachment {
                aspect_mask,
                color_attachment: 0,
                clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil: stencil.unwrap_or(0) } },
            });
        }
        let rects = [vk::ClearRect { rect: extent.into(), base_array_layer: 0, layer_count: 1 }];
        // SAFETY: inside the pass, on its attachments
        unsafe { self.device.cmd_clear_attachments(self.frames[self.frame].commands, &attachments, &rects) };
        Ok(())
    }

    /// opens a pass on the target if none is, loading what it holds.
    fn begin_pass(&mut self) -> Result<vk::Extent2D, String> {
        let (color, depth) = self.target;
        let size = |id: TextureId| self.textures.get(&id).map(|t| (t.width, t.height));
        let sizes: Vec<_> = [color, depth].into_iter().flatten().filter_map(size).collect();
        let extent = vk::Extent2D {
            width: sizes.iter().map(|s| s.0).min().ok_or("no target")?,
            height: sizes.iter().map(|s| s.1).min().ok_or("no target")?,
        };
        if self.rendering {
            return Ok(extent);
        }
        use vk::ImageLayout as L;
        for (id, layout) in [(color, L::COLOR_ATTACHMENT_OPTIMAL), (depth, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)] {
            let Some(id) = id else { continue };
            let again = self.textures[&id].layout == layout;
            self.transition(id, layout)?;
            if again {
                // drawn by an earlier pass: its writes before this one reads
                let (stage, access) = usage_of(layout);
                let commands = self.commands()?;
                let barrier = [vk::MemoryBarrier2::default().src_stage_mask(stage).src_access_mask(access).dst_stage_mask(stage).dst_access_mask(access)];
                // SAFETY: recording, outside a pass
                unsafe { self.device.cmd_pipeline_barrier2(commands, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
            }
        }
        let commands = self.commands()?;
        let attachment = |id: TextureId, layout| vk::RenderingAttachmentInfo::default().image_view(self.textures[&id].view).image_layout(layout).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
        let colors: Vec<_> = color.iter().map(|&id| attachment(id, L::COLOR_ATTACHMENT_OPTIMAL)).collect();
        let depths = depth.map(|id| attachment(id, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
        let mut info = vk::RenderingInfo::default().render_area(extent.into()).layer_count(1).color_attachments(&colors);
        if let Some(depths) = &depths {
            info = info.depth_attachment(depths).stencil_attachment(depths);
        }
        // SAFETY: recording, the attachments in the layouts named
        unsafe { self.device.cmd_begin_rendering(commands, &info) };
        self.passes_begun.0 += 1;
        self.passes_begun.1 += u64::from(extent.width) * u64::from(extent.height);
        self.rendering = true;
        Ok(extent)
    }

    pub(crate) fn sampler(&mut self, filter: vk::Filter, s: vk::SamplerAddressMode, t: vk::SamplerAddressMode) -> Result<vk::Sampler, String> {
        if let Some(&sampler) = self.samplers.get(&(filter, s, t)) {
            return Ok(sampler);
        }
        let info = vk::SamplerCreateInfo::default().mag_filter(filter).min_filter(filter).address_mode_u(s).address_mode_v(t).address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: a plain sampler on the live device
        let sampler = unsafe { self.device.create_sampler(&info, None) }.map_err(failed("create a sampler"))?;
        self.samplers.insert((filter, s, t), sampler);
        Ok(sampler)
    }

    pub(crate) fn module(&mut self, spirv: &[u8]) -> Result<vk::ShaderModule, String> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(spirv)).map_err(|e| e.to_string())?;
        self.module_words(&words)
    }

    pub(crate) fn module_words(&mut self, words: &[u32]) -> Result<vk::ShaderModule, String> {
        // SAFETY: SPIR-V built from our shaders
        let module = unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }.map_err(failed("create a shader module"))?;
        self.modules.push(module);
        Ok(module)
    }

    pub(crate) fn program(&mut self, vertex: vk::ShaderModule, fragment: vk::ShaderModule, constants: [u32; CONSTANTS]) -> ProgramId {
        self.programs.push(Program { vertex, fragment, constants });
        ProgramId(self.programs.len() as u32 - 1)
    }

    /// the pipeline for a key. with `waits` off it is compiled on another
    /// thread and the draw refused until it is there: the Mali compiler takes
    /// a game's vertex program tens of seconds at worst.
    fn pipeline(&mut self, key: &PipelineKey, waits: bool) -> Result<vk::Pipeline, String> {
        while let Ok((key, made, took)) = self.compiler.done.try_recv() {
            self.compiling.remove(&key);
            self.compiled.0 += 1;
            self.compiled.1 += took;
            self.compiled.2 = self.compiled.2.max(took);
            match made {
                Ok(pipeline) => {
                    self.unsaved += 1;
                    self.pipelines.insert(key, pipeline);
                }
                Err(error) => {
                    log::warn!("vk2: {error}");
                    self.failed.insert(key);
                }
            }
        }
        if let Some(&pipeline) = self.pipelines.get(key) {
            return Ok(pipeline);
        }
        if self.failed.contains(key) {
            return Err("a pipeline could not be made".to_owned());
        }
        let program = self.programs[key.program.0 as usize];
        if !waits {
            if !self.compiling.contains_key(key) && self.compiler.jobs.send((key.clone(), program)).is_ok() {
                self.compiling.insert(key.clone(), std::time::Instant::now());
            }
            return Err("a pipeline is being compiled".to_owned());
        }
        let pipeline = build(&self.device, self.cache, self.layout, program, key)?;
        self.unsaved += 1;
        self.pipelines.insert(key.clone(), pipeline);
        Ok(pipeline)
    }

    /// how many pipelines are being compiled, and for how long the oldest.
    pub(crate) fn compiling(&self) -> (usize, f32) {
        (self.compiling.len(), self.compiling.values().map(|started| started.elapsed().as_secs_f32()).fold(0.0, f32::max))
    }

    /// the set holding a draw's textures, its blocks bound at the ring's
    /// start and moved by the offsets given as it is bound.
    fn descriptors(&mut self, textures: [Option<(TextureId, vk::Sampler)>; UNITS], uniforms: u64, tables: u64, nearest: vk::Sampler) -> Result<vk::DescriptorSet, String> {
        if let Some((held, u, t, set)) = self.set {
            if held == textures && u == uniforms && t == tables {
                return Ok(set);
            }
        }
        let frame = &self.frames[self.frame];
        let layouts = [self.set_layout];
        // SAFETY: the pool is this frame's; a full one is told apart below
        let set = unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(frame.sets).set_layouts(&layouts)) }.map_err(failed("allocate a set"))?[0];
        let images: [[vk::DescriptorImageInfo; 1]; UNITS] = std::array::from_fn(|i| {
            let (id, sampler) = textures[i].unwrap_or((self.blank, nearest));
            let view = self.textures.get(&id).unwrap_or(&self.textures[&self.blank]).view;
            [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }]
        });
        let buffers = [
            [vk::DescriptorBufferInfo { buffer: frame.ring.buffer, offset: 0, range: uniforms }],
            [vk::DescriptorBufferInfo { buffer: frame.ring.buffer, offset: 0, range: tables }],
            [vk::DescriptorBufferInfo { buffer: frame.ring.buffer, offset: 0, range: SHADING_SIZE }],
        ];
        let mut writes: Vec<_> = SAMPLER_BINDINGS
            .iter()
            .zip(&images)
            .map(|(&binding, image)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(image))
            .collect();
        writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(UNIFORM_BINDING).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC).buffer_info(&buffers[0]));
        writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(TABLES_BINDING).descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC).buffer_info(&buffers[1]));
        writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(SHADING_BINDING).descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC).buffer_info(&buffers[2]));
        // SAFETY: a set nothing has used yet
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        self.sets_used += 1;
        self.set = Some((textures, uniforms, tables, set));
        Ok(set)
    }

    /// makes room in the heap for what a draw keeps there and it lacks,
    /// starting over once it is full.
    fn heap_room(&mut self, draw: &Draw) -> Result<(), String> {
        let wanted: u64 = draw
            .blobs
            .iter()
            .filter_map(|blob| match blob {
                Blob::Kept(bytes) if !self.kept.contains_key(&(bytes.as_ptr() as usize)) => Some(bytes.len() as u64 + 32),
                _ => None,
            })
            .sum();
        if self.heap.used + wanted > HEAP_SIZE {
            self.flush()?;
            // SAFETY: nothing reads the heap once the GPU is idle
            unsafe { self.device.device_wait_idle() }.map_err(failed("wait for the GPU"))?;
            self.kept.clear();
            self.heap.used = 0;
            if wanted > HEAP_SIZE {
                return Err(format!("{wanted} bytes do not fit the heap"));
            }
        }
        Ok(())
    }

    fn keep(&mut self, bytes: &Arc<[u8]>) -> u64 {
        let heap = &mut self.heap;
        self.kept
            .entry(bytes.as_ptr() as usize)
            .or_insert_with(|| {
                let at = heap.used.next_multiple_of(16);
                // SAFETY: within the mapped buffer, as heap_room() checked
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), heap.mapped.add(at as usize), bytes.len()) };
                // and room for a value read a component past the end
                heap.used = at + bytes.len() as u64 + 16;
                (at, bytes.clone())
            })
            .0
    }

    pub(crate) fn draw(&mut self, draw: &Draw) -> Result<(), String> {
        let len: usize = draw.blobs.iter().map(|blob| if let Blob::Bytes(bytes) = blob { bytes.len() + 32 } else { 0 }).sum::<usize>()
            + draw.indices.map_or(0, |(i, _)| i.len())
            + draw.uniforms.len()
            + draw.tables.len()
            + draw.shading.len();
        if self.sets_used + 1 >= SETS_A_FRAME {
            self.end_pass("no descriptor sets left");
            self.flush()?;
        }
        self.heap_room(draw)?;
        self.room(len as u64 + self.uniform_alignment + 2 * self.storage_alignment + 64)?;
        let nearest = self.sampler(vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::SamplerAddressMode::CLAMP_TO_EDGE)?;
        for (id, _) in draw.textures.into_iter().flatten() {
            if self.target.0 == Some(id) || self.target.1 == Some(id) {
                return Err("a draw reads the texture it draws into".into());
            }
            self.transition(id, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        }
        self.transition(self.blank, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        // the GPU gets what is recorded between passes only: cutting one in
        // two has a tiling GPU store the whole target and load it again
        if !self.rendering && self.draws >= DRAWS_BEFORE_SUBMIT {
            self.flush()?;
            self.commands()?;
        }
        let (color, depth) = self.target;
        let key = PipelineKey {
            program: draw.program,
            arrays: draw.arrays.iter().map(|(layout, _, _)| layout.clone()).collect(),
            blend: draw.state.blend,
            logic_op: draw.state.logic_op,
            color_mask: draw.state.color_mask,
            color: color.map_or(vk::Format::UNDEFINED, |id| self.textures[&id].format),
            depth: depth.map_or(vk::Format::UNDEFINED, |id| self.textures[&id].format),
        };
        let pipeline = self.pipeline(&key, draw.shading.is_empty())?;
        self.begin_pass()?;
        // each blob's place: in the heap or with this frame
        let blobs: Vec<(bool, u64)> = draw
            .blobs
            .iter()
            .map(|blob| match blob {
                Blob::Bytes(_) => {
                    let at = self.push(blob.bytes(), 16);
                    self.frames[self.frame].ring.used += 16;
                    (false, at)
                }
                Blob::Kept(bytes) => (true, self.keep(bytes)),
            })
            .collect();
        let indices = draw.indices.map(|(bytes, kind)| (self.push(bytes, 4), kind));
        let shading = if draw.shading.is_empty() { 0 } else { self.push(draw.shading, self.storage_alignment) };
        let uniforms = self.push(draw.uniforms, self.uniform_alignment);
        let tables = match self.tables_at {
            Some((id, at)) if id == draw.tables_id => at,
            _ => {
                let at = self.push(draw.tables, self.storage_alignment);
                self.tables_at = Some((draw.tables_id, at));
                at
            }
        };
        let set = self.descriptors(draw.textures, draw.uniforms.len() as u64, draw.tables.len() as u64, nearest)?;

        self.draws += 1;
        let state = draw.state;
        let frame = &self.frames[self.frame];
        let (device, commands) = (&self.device, frame.commands);
        // SAFETY: inside a pass, the ring holding what is bound
        unsafe {
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, pipeline);
            let [x, y, width, height] = state.viewport;
            device.cmd_set_viewport(commands, 0, &[vk::Viewport { x, y, width, height, min_depth: state.depth_range.0, max_depth: state.depth_range.1 }]);
            let [x, y, width, height] = state.scissor;
            device.cmd_set_scissor(commands, 0, &[vk::Rect2D { offset: vk::Offset2D { x, y }, extent: vk::Extent2D { width: width as u32, height: height as u32 } }]);
            device.cmd_set_blend_constants(commands, &state.blend_constants);
            device.cmd_set_cull_mode(commands, state.cull);
            // GL's rows run the other way up from how Vulkan takes winding
            device.cmd_set_front_face(commands, if state.front_ccw { vk::FrontFace::CLOCKWISE } else { vk::FrontFace::COUNTER_CLOCKWISE });
            device.cmd_set_primitive_topology(commands, state.topology);
            device.cmd_set_depth_test_enable(commands, state.depth.is_some());
            let (compare, write) = state.depth.unwrap_or((vk::CompareOp::ALWAYS, false));
            device.cmd_set_depth_compare_op(commands, compare);
            device.cmd_set_depth_write_enable(commands, write);
            device.cmd_set_stencil_test_enable(commands, state.stencil.is_some());
            let stencil = state.stencil.unwrap_or(Stencil { compare: vk::CompareOp::ALWAYS, fail: vk::StencilOp::KEEP, pass: vk::StencilOp::KEEP, depth_fail: vk::StencilOp::KEEP, compare_mask: 0, write_mask: 0, reference: 0 });
            let both = vk::StencilFaceFlags::FRONT_AND_BACK;
            device.cmd_set_stencil_op(commands, both, stencil.fail, stencil.pass, stencil.depth_fail, stencil.compare);
            device.cmd_set_stencil_compare_mask(commands, both, stencil.compare_mask);
            device.cmd_set_stencil_write_mask(commands, both, stencil.write_mask);
            device.cmd_set_stencil_reference(commands, both, stencil.reference);
            for (i, &(_, blob, offset)) in draw.arrays.iter().enumerate() {
                let (heap, at) = blobs[blob];
                let buffer = if heap { self.heap.buffer } else { frame.ring.buffer };
                device.cmd_bind_vertex_buffers(commands, i as u32, &[buffer], &[at + offset]);
            }
            device.cmd_bind_descriptor_sets(commands, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[set], &[uniforms as u32, tables as u32, shading as u32]);
            match indices {
                Some((at, kind)) => {
                    device.cmd_bind_index_buffer(commands, frame.ring.buffer, at, kind);
                    device.cmd_draw_indexed(commands, draw.count, 1, 0, 0, 0);
                }
                None => device.cmd_draw(commands, draw.count, 1, 0, 0),
            }
        }
        Ok(())
    }
}

impl Gpu {
    /// writes the pipeline cache to disk if pipelines were made since.
    pub(crate) fn save_cache(&mut self) {
        let Some(path) = self.cache_path.clone() else { return };
        if self.unsaved == 0 {
            return;
        }
        self.unsaved = 0;
        // SAFETY: the cache is the live device's
        let Ok(data) = (unsafe { self.device.get_pipeline_cache_data(self.cache) }) else { return };
        std::thread::spawn(move || {
            let beside = path.with_extension("tmp");
            if let Err(error) = std::fs::write(&beside, data).and_then(|()| std::fs::rename(&beside, &path)) {
                log::warn!("could not keep the pipeline cache, {error}");
            }
        });
    }

    pub(crate) fn size(&self, id: TextureId) -> (u32, u32) {
        self.textures.get(&id).map_or((0, 0), |t| (t.width, t.height))
    }

    fn pass_pipeline(&mut self, fragment: vk::ShaderModule, format: vk::Format) -> Result<vk::Pipeline, String> {
        if let Some(&pipeline) = self.passes.get(&(fragment, format)) {
            return Ok(pipeline);
        }
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(self.pass_vertex).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fragment).name(c"main"),
        ];
        let input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
        let colors = [format];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&colors);
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.pass_layout)
            .push_next(&mut rendering)];
        // SAFETY: everything the create info points at lives until here
        let pipeline = unsafe { self.device.create_graphics_pipelines(self.cache, &info, None) }.map_err(|(_, e)| format!("could not create a pass, {e}"))?[0];
        self.passes.insert((fragment, format), pipeline);
        Ok(pipeline)
    }

    /// draws a rectangle, x, y, width and height, of the target with a
    /// fragment shader that reads the source.
    pub(crate) fn pass(&mut self, fragment: vk::ShaderModule, target: TextureId, rect: [u32; 4], source: TextureId, push: &[u32]) -> Result<(), String> {
        if source == target {
            return Err("a pass reads the texture it draws into".into());
        }
        if self.sets_used + 1 >= SETS_A_FRAME {
            self.flush()?;
        }
        self.end_pass("a transfer");
        self.commands()?;
        let nearest = self.sampler(vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::SamplerAddressMode::CLAMP_TO_EDGE)?;
        self.transition(source, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
        let format = self.textures.get(&target).ok_or("no such texture")?.format;
        let pipeline = self.pass_pipeline(fragment, format)?;
        self.set_target(Some(target), None);
        let extent = self.begin_pass()?;
        let frame = &self.frames[self.frame];
        let layouts = [self.pass_set_layout];
        // SAFETY: the pool is this frame's, the set new
        let set = unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(frame.sets).set_layouts(&layouts)) }.map_err(failed("allocate a set"))?[0];
        let image = [vk::DescriptorImageInfo { sampler: nearest, image_view: self.textures[&source].view, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }];
        let writes = [vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&image)];
        let mut words = [0u32; PASS_WORDS];
        words[..push.len()].copy_from_slice(push);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let [x, y, width, height] = rect;
        let commands = frame.commands;
        // SAFETY: inside a pass on the target, the rectangle within it
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
            self.device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, pipeline);
            self.device.cmd_bind_descriptor_sets(commands, vk::PipelineBindPoint::GRAPHICS, self.pass_layout, 0, &[set], &[]);
            self.device.cmd_push_constants(commands, self.pass_layout, vk::ShaderStageFlags::FRAGMENT, 0, &bytes);
            self.device.cmd_set_viewport(commands, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 }]);
            self.device.cmd_set_scissor(commands, 0, &[vk::Rect2D { offset: vk::Offset2D { x: x as i32, y: y as i32 }, extent: vk::Extent2D { width, height } }]);
            self.device.cmd_draw(commands, 3, 1, 0, 0);
        }
        self.sets_used += 1;
        // the draws after bind their own set again
        self.set = None;
        Ok(())
    }

    /// copies a rectangle between two textures of one format, depth and
    /// stencil both.
    pub(crate) fn copy(&mut self, source: TextureId, from: [u32; 2], target: TextureId, to: [u32; 2], size: [u32; 2]) -> Result<(), String> {
        self.commands()?;
        self.end_pass("a copy");
        self.transition(source, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        self.transition(target, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
        let (s, t) = (&self.textures[&source], &self.textures[&target]);
        let layers = |aspect| vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
        let at = |p: [u32; 2]| vk::Offset3D { x: p[0] as i32, y: p[1] as i32, z: 0 };
        let region = [vk::ImageCopy::default().src_subresource(layers(s.aspect)).src_offset(at(from)).dst_subresource(layers(t.aspect)).dst_offset(at(to)).extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 })];
        // SAFETY: recording, both images in the layouts named
        unsafe { self.device.cmd_copy_image(self.frames[self.frame].commands, s.image, s.layout, t.image, t.layout, &region) };
        Ok(())
    }

    /// copies a rectangle of a colour texture turned upside down, each given
    /// by two corners.
    pub(crate) fn blit(&mut self, source: TextureId, from: [[u32; 2]; 2], target: TextureId, to: [[u32; 2]; 2]) -> Result<(), String> {
        self.commands()?;
        self.end_pass("a copy");
        self.transition(source, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        self.transition(target, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
        let (s, t) = (&self.textures[&source], &self.textures[&target]);
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let corner = |p: [u32; 2], z: i32| vk::Offset3D { x: p[0] as i32, y: p[1] as i32, z };
        let region = [vk::ImageBlit::default().src_subresource(layers).src_offsets([corner(from[0], 0), corner(from[1], 1)]).dst_subresource(layers).dst_offsets([corner(to[0], 0), corner(to[1], 1)])];
        // SAFETY: recording, both images in the layouts named
        unsafe { self.device.cmd_blit_image(self.frames[self.frame].commands, s.image, s.layout, t.image, t.layout, &region, vk::Filter::NEAREST) };
        Ok(())
    }

    pub(crate) fn create_readback(&mut self, len: u64) -> Result<usize, String> {
        // SAFETY: the buffer is bound to memory of its own, mapped for good
        let made = unsafe {
            let buffer = self.device.create_buffer(&vk::BufferCreateInfo::default().size(len).usage(vk::BufferUsageFlags::TRANSFER_DST), None).map_err(failed("create a buffer"))?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            use vk::MemoryPropertyFlags as M;
            // read by the CPU, so cached above all: Mali's cached memory is
            // not coherent, and its coherent memory is read a word at a time
            let both = M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED;
            let (memory, coherent) = match self.memory(requirements, both) {
                Ok(memory) => (memory, true),
                Err(_) => match self.memory(requirements, M::HOST_VISIBLE | M::HOST_CACHED) {
                    Ok(memory) => (memory, false),
                    Err(_) => (self.memory(requirements, M::HOST_VISIBLE | M::HOST_COHERENT)?, true),
                },
            };
            if self.readbacks.is_empty() {
                let kinds: Vec<u32> = self.memory_types.memory_types[..self.memory_types.memory_type_count as usize].iter().map(|kind| kind.property_flags.as_raw()).collect();
                log::info!("vk2: screens read back through {}coherent memory, the kinds there are {kinds:?}", if coherent { "" } else { "cached, not " });
            }
            self.device.bind_buffer_memory(buffer, memory, 0).map_err(failed("bind a buffer"))?;
            let mapped = self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(failed("map a buffer"))? as *mut u8;
            Readback { buffer, memory, mapped, len, coherent, filled: None }
        };
        self.readbacks.push(made);
        Ok(self.readbacks.len() - 1)
    }

    /// has the GPU put a colour texture into a readback buffer.
    pub(crate) fn fill_readback(&mut self, readback: usize, id: TextureId) -> Result<(), String> {
        self.commands()?;
        self.end_pass("a screen");
        self.transition(id, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let texture = &self.textures[&id];
        let buffer = &self.readbacks[readback];
        if u64::from(texture.width * texture.height * 4) > buffer.len {
            return Err("the picture does not fit its buffer".into());
        }
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width: texture.width, height: texture.height, depth: 1 })];
        let frame = &self.frames[self.frame];
        // SAFETY: recording, the buffer large enough, its write then made
        // visible to the host
        unsafe {
            self.device.cmd_copy_image_to_buffer(frame.commands, texture.image, texture.layout, buffer.buffer, &region);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            self.device.cmd_pipeline_barrier2(frame.commands, &vk::DependencyInfo::default().memory_barriers(&barrier));
        }
        let at = (self.frame, frame.serial);
        self.readbacks[readback].filled = Some(at);
        Ok(())
    }

    /// what a readback buffer was last filled with, waiting if the GPU has
    /// not got to it.
    pub(crate) fn read_readback(&mut self, readback: usize) -> Result<Option<Vec<u8>>, String> {
        let Some((frame, serial)) = self.readbacks[readback].filled else { return Ok(None) };
        // recorded again since means it was waited on
        if self.frames[frame].serial == serial {
            if self.recording && self.frame == frame {
                self.flush()?;
            }
            let since = std::time::Instant::now();
            // SAFETY: the frame was handed over
            unsafe { self.device.wait_for_fences(&[self.frames[frame].fence], true, u64::MAX) }.map_err(failed("wait for the GPU"))?;
            if since.elapsed().as_micros() > 100 {
                self.waited.0 += since.elapsed();
                self.waited.1 += 1;
            }
        }
        let buffer = &self.readbacks[readback];
        if !buffer.coherent {
            let range = [vk::MappedMemoryRange::default().memory(buffer.memory).size(vk::WHOLE_SIZE)];
            // SAFETY: the whole of a mapped allocation the GPU has finished with
            unsafe { self.device.invalidate_mapped_memory_ranges(&range) }.map_err(failed("read the GPU's memory"))?;
        }
        // SAFETY: filled and finished, within the mapping
        Ok(Some(unsafe { std::slice::from_raw_parts(buffer.mapped, buffer.len as usize) }.to_vec()))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: the GPU is idle before anything it used is destroyed
        unsafe {
            let _ = self.flush();
            let _ = self.device.device_wait_idle();
            for texture in std::mem::take(&mut self.textures).into_values() {
                self.destroy(texture);
            }
            for mut frame in std::mem::take(&mut self.frames) {
                for texture in std::mem::take(&mut frame.garbage) {
                    self.destroy(texture);
                }
                self.device.destroy_fence(frame.fence, None);
                self.device.destroy_descriptor_pool(frame.sets, None);
                self.device.destroy_buffer(frame.ring.buffer, None);
                self.device.free_memory(frame.ring.memory, None);
            }
            self.save_cache();
            // a compile still going uses the layout and the cache: the rest
            // goes with the process, the threads holding the device alive
            if !self.compiling.is_empty() {
                return;
            }
            self.device.destroy_buffer(self.heap.buffer, None);
            self.device.free_memory(self.heap.memory, None);
            for readback in std::mem::take(&mut self.readbacks) {
                self.device.destroy_buffer(readback.buffer, None);
                self.device.free_memory(readback.memory, None);
            }
            for &pipeline in self.passes.values() {
                self.device.destroy_pipeline(pipeline, None);
            }
            self.device.destroy_pipeline_layout(self.pass_layout, None);
            self.device.destroy_descriptor_set_layout(self.pass_set_layout, None);
            for pipeline in self.pipelines.values() {
                self.device.destroy_pipeline(*pipeline, None);
            }
            for &module in &self.modules {
                self.device.destroy_shader_module(module, None);
            }
            for &sampler in self.samplers.values() {
                self.device.destroy_sampler(sampler, None);
            }
            self.device.destroy_pipeline_cache(self.cache, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_command_pool(self.pool, None);
        }
    }
}
