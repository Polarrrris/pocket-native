//! the Vulkan side: images, buffers and descriptors, and recording draws
//! into render passes that last as long as they keep to one framebuffer.

use super::pipeline::{Key, Linked, Shared, UNITS};
use super::{SamplerState, State};
use ash::vk;
use std::collections::HashMap;
use std::sync::Arc;

/// submissions in flight at most.
const FRAMES: usize = 4;
/// draws after which the work so far goes to the GPU, between passes.
const DRAWS_BEFORE_SUBMIT: u32 = 200;
const QUERIES: u32 = 4096;
const STAGING_CHUNK: usize = 2 << 20;

pub(crate) enum Call {
    Arrays { first: u32, count: u32 },
    Elements { count: u32, short: bool, offset: u32, base: i32 },
}

struct Memory {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: usize,
    mapped: *mut u8,
    coherent: bool,
}

struct Image {
    image: vk::Image,
    memory: vk::DeviceMemory,
    /// every level, as sampled: swizzled, or a depth image's depth.
    view: vk::ImageView,
    stencil_view: vk::ImageView,
    /// the first level, as drawn into.
    attach: vk::ImageView,
    gl_format: u32,
    aspect: vk::ImageAspectFlags,
    width: u32,
    height: u32,
    levels: u32,
    layout: vk::ImageLayout,
    /// the submission whose draws or copies last touched it.
    used: u64,
    clear: Option<vk::ClearValue>,
}

enum Garbage {
    Buffer(vk::Buffer, vk::DeviceMemory),
    Image(Box<Image>),
}

struct Frame {
    main: vk::CommandBuffer,
    /// what goes before the frame's draws: textures no draw has read yet.
    upload: vk::CommandBuffer,
    uploading: bool,
    fence: vk::Fence,
    serial: u64,
    pool: vk::DescriptorPool,
    sets: HashMap<[(u64, u64); UNITS as usize], vk::DescriptorSet>,
    garbage: Vec<Garbage>,
    staging: Vec<Memory>,
    staged: (usize, usize),
}

struct Pass {
    color: u32,
    depth: u32,
    extent: vk::Extent2D,
}

struct Later {
    buffers: [Option<Memory>; 2],
    /// which buffer the last copy went into, its submission and tag.
    pending: Option<(usize, u64, u64)>,
}

pub(crate) struct Recorder {
    shared: Arc<Shared>,
    command_pool: vk::CommandPool,
    frames: Vec<Frame>,
    at: usize,
    recording: bool,
    serial: u64,
    completed: u64,
    pass: Option<Pass>,
    draws: u32,
    images: HashMap<u32, Image>,
    /// swizzles asked of textures before they have storage.
    swizzles: HashMap<u32, [u32; 4]>,
    stencil_mode: HashMap<u32, bool>,
    buffers: HashMap<u32, Memory>,
    samplers: HashMap<SamplerState, vk::Sampler>,
    uniform_pool: vk::DescriptorPool,
    uniform_sets: HashMap<[u64; 4], vk::DescriptorSet>,
    storage_sets: HashMap<[u64; 2], vk::DescriptorSet>,
    blank: Image,
    /// for ZAKURO_PASS_TIMES: a texture reading as white, bound in place of
    /// every texture of the draws with a depth buffer while the file
    /// /storage/prof/white-textures is there.
    white: Image,
    whiten: bool,
    /// for ZAKURO_PASS_TIMES: while /storage/prof/fresh-attachments is there,
    /// passes with a depth buffer start cleared, colour black and depth as
    /// far as the opening draw's test goes, rather than loading. not for
    /// playing.
    fresh: bool,
    far: f32,
    dummy: Memory,
    constants: Vec<Memory>,
    constants_at: usize,
    queries: vk::QueryPool,
    query_slots: HashMap<u32, (u32, u64, bool)>,
    free_slots: Vec<u32>,
    later: HashMap<u64, Later>,
    memory_types: vk::PhysicalDeviceMemoryProperties,
    passes: u32,
    skipped: u32,
    waited: std::time::Duration,
    submits: u64,
    /// for finding where the GPU's time goes, ZAKURO_PASS_TIMES: every pass
    /// handed over on its own and waited for. None as usual.
    times: Option<Times>,
}

/// a pass's colour and depth sizes, zeros for one it has none of; (all zeros
/// is the work between passes: uploads, copies and barriers).
type Shape = [u32; 4];

#[derive(Default)]
struct Times {
    draws: u32,
    /// times begun, draws and microseconds by shape.
    by_shape: HashMap<Shape, (u32, u32, u64)>,
    /// draws and vertices of each program drawn with a depth buffer, by the
    /// colour's size.
    by_program: HashMap<([u32; 2], u32), (u32, u64)>,
    /// for passes with a depth buffer: how many began, how many of those
    /// cleared colour and depth, clears within a pass, and the box every
    /// draw's viewport and scissor kept to, as left, top, right, bottom.
    begun: [u32; 4],
    drawn_box: Option<[i32; 4]>,
    /// for ZAKURO_PASS_COUNTERS besides.
    counters: Option<super::counters::Counters>,
}

fn failed(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |error| format!("could not {what}, {error}")
}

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

fn barrier(device: &ash::Device, cmd: vk::CommandBuffer, image: &mut Image, to: vk::ImageLayout) {
    let ((from_stage, from_access), (to_stage, to_access)) = (usage_of(image.layout), usage_of(to));
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(from_stage)
        .src_access_mask(from_access)
        .dst_stage_mask(to_stage)
        .dst_access_mask(to_access)
        .old_layout(image.layout)
        .new_layout(to)
        .image(image.image)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: image.aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: 1 })];
    // SAFETY: the command buffer is recording, outside a render pass
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
    image.layout = to;
}

fn memory_type(types: &vk::PhysicalDeviceMemoryProperties, bits: u32, wanted: &[vk::MemoryPropertyFlags]) -> Option<(u32, vk::MemoryPropertyFlags)> {
    wanted.iter().find_map(|&wanted| {
        (0..types.memory_type_count).find(|&i| bits & 1 << i != 0 && types.memory_types[i as usize].property_flags.contains(wanted)).map(|i| (i, types.memory_types[i as usize].property_flags))
    })
}

fn make_memory(shared: &Shared, types: &vk::PhysicalDeviceMemoryProperties, size: usize, read_back: bool) -> Result<Memory, String> {
    use vk::{BufferUsageFlags as U, MemoryPropertyFlags as P};
    let device = &shared.device.device;
    let usage = U::TRANSFER_SRC | U::TRANSFER_DST | U::UNIFORM_BUFFER | U::STORAGE_BUFFER | U::VERTEX_BUFFER | U::INDEX_BUFFER;
    // SAFETY: the buffer and its memory are made from the live device
    unsafe {
        let buffer = device.create_buffer(&vk::BufferCreateInfo::default().size(size.max(16) as u64).usage(usage), None).map_err(failed("make a buffer"))?;
        let needs = device.get_buffer_memory_requirements(buffer);
        // what the CPU reads it reads from cached memory, what it only
        // writes goes to coherent
        let wanted: &[P] = if read_back { &[P::HOST_VISIBLE | P::HOST_CACHED, P::HOST_VISIBLE] } else { &[P::HOST_VISIBLE | P::HOST_COHERENT | P::DEVICE_LOCAL, P::HOST_VISIBLE | P::HOST_COHERENT] };
        let (index, flags) = memory_type(types, needs.memory_type_bits, wanted).ok_or("no memory the CPU reaches")?;
        let memory = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(needs.size).memory_type_index(index), None).map_err(failed("allocate buffer memory"))?;
        device.bind_buffer_memory(buffer, memory, 0).map_err(failed("bind buffer memory"))?;
        let mapped = device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(failed("map a buffer"))?.cast();
        Ok(Memory { buffer, memory, size, mapped, coherent: flags.contains(P::HOST_COHERENT) })
    }
}

#[allow(clippy::too_many_arguments)]
fn make_image(shared: &Shared, types: &vk::PhysicalDeviceMemoryProperties, levels: u32, gl_format: u32, width: u32, height: u32, swizzle: [u32; 4]) -> Result<Image, String> {
    use vk::{ImageAspectFlags as A, ImageUsageFlags as U};
    let device = &shared.device.device;
    let format = match gl_format {
        glow::RGBA8 => vk::Format::R8G8B8A8_UNORM,
        glow::RGB565 => vk::Format::R5G6B5_UNORM_PACK16,
        glow::RGB5_A1 => vk::Format::R5G5B5A1_UNORM_PACK16,
        glow::RGBA4 => vk::Format::R4G4B4A4_UNORM_PACK16,
        glow::R8 => vk::Format::R8_UNORM,
        glow::RG8 => vk::Format::R8G8_UNORM,
        glow::COMPRESSED_RGB8_ETC2 => vk::Format::ETC2_R8G8B8_UNORM_BLOCK,
        glow::DEPTH24_STENCIL8 => shared.depth_format,
        other => return Err(format!("no format for 0x{other:X}")),
    };
    let depth = gl_format == glow::DEPTH24_STENCIL8;
    let mut usage = U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
    if depth {
        usage |= U::DEPTH_STENCIL_ATTACHMENT;
    } else if gl_format == glow::RGBA8 {
        usage |= U::COLOR_ATTACHMENT;
    }
    // SAFETY: the image, its memory and views are made from the live device
    unsafe {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage);
        let image = device.create_image(&info, None).map_err(failed("make an image"))?;
        let needs = device.get_image_memory_requirements(image);
        let (index, _) = memory_type(types, needs.memory_type_bits, &[vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty()]).ok_or("no memory for an image")?;
        let memory = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(needs.size).memory_type_index(index), None).map_err(failed("allocate image memory"))?;
        device.bind_image_memory(image, memory, 0).map_err(failed("bind image memory"))?;
        let component = |source: u32| match source {
            glow::RED => vk::ComponentSwizzle::R,
            glow::GREEN => vk::ComponentSwizzle::G,
            glow::BLUE => vk::ComponentSwizzle::B,
            glow::ALPHA => vk::ComponentSwizzle::A,
            glow::ZERO => vk::ComponentSwizzle::ZERO,
            glow::ONE => vk::ComponentSwizzle::ONE,
            _ => vk::ComponentSwizzle::IDENTITY,
        };
        let components = vk::ComponentMapping { r: component(swizzle[0]), g: component(swizzle[1]), b: component(swizzle[2]), a: component(swizzle[3]) };
        let view = |aspect: A, levels: u32, components: vk::ComponentMapping| {
            let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: levels, base_array_layer: 0, layer_count: 1 };
            device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).components(components).subresource_range(range), None).map_err(failed("view an image"))
        };
        let aspect = if depth { A::DEPTH | A::STENCIL } else { A::COLOR };
        let identity = vk::ComponentMapping::default();
        let sampled = view(if depth { A::DEPTH } else { A::COLOR }, levels, components)?;
        let stencil_view = if depth { view(A::STENCIL, 1, identity)? } else { vk::ImageView::null() };
        let attach = if usage.intersects(U::COLOR_ATTACHMENT | U::DEPTH_STENCIL_ATTACHMENT) { view(aspect, 1, identity)? } else { vk::ImageView::null() };
        Ok(Image { image, memory, view: sampled, stencil_view, attach, gl_format, aspect, width, height, levels, layout: vk::ImageLayout::UNDEFINED, used: 0, clear: None })
    }
}

impl Recorder {
    pub fn new(shared: Arc<Shared>) -> Result<Recorder, String> {
        let device = shared.device.device.clone();
        // SAFETY: queries and creations on the live device
        unsafe {
            let memory_types = shared.device.instance.get_physical_device_memory_properties(shared.device.physical);
            let command_pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default().flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER).queue_family_index(shared.device.family), None).map_err(failed("make a command pool"))?;
            let mut frames = Vec::with_capacity(FRAMES);
            for _ in 0..FRAMES {
                let buffers = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(command_pool).command_buffer_count(2)).map_err(failed("make command buffers"))?;
                let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(failed("make a fence"))?;
                let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 4096 * UNITS }];
                let pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(4096).pool_sizes(&sizes), None).map_err(failed("make a descriptor pool"))?;
                frames.push(Frame { main: buffers[0], upload: buffers[1], uploading: false, fence, serial: 0, pool, sets: Default::default(), garbage: Vec::new(), staging: Vec::new(), staged: (0, 0) });
            }
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, descriptor_count: 128 }, vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, descriptor_count: 64 }];
            let uniform_pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(128).pool_sizes(&sizes), None).map_err(failed("make a descriptor pool"))?;
            let queries = device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::OCCLUSION).query_count(QUERIES), None).map_err(failed("make a query pool"))?;
            let blank = make_image(&shared, &memory_types, 1, glow::RGBA8, 1, 1, [glow::RED, glow::GREEN, glow::BLUE, glow::ALPHA])?;
            let white = make_image(&shared, &memory_types, 1, glow::RGBA8, 1, 1, [glow::ONE; 4])?;
            let dummy = make_memory(&shared, &memory_types, 64 << 10, false)?;
            std::ptr::write_bytes(dummy.mapped, 0, dummy.size);
            Ok(Recorder {
                shared,
                command_pool,
                frames,
                at: 0,
                recording: false,
                serial: 1,
                completed: 0,
                pass: None,
                draws: 0,
                images: Default::default(),
                swizzles: Default::default(),
                stencil_mode: Default::default(),
                buffers: Default::default(),
                samplers: Default::default(),
                uniform_pool,
                uniform_sets: Default::default(),
                storage_sets: Default::default(),
                blank,
                white,
                whiten: false,
                fresh: false,
                far: 1.0,
                dummy,
                constants: Vec::new(),
                constants_at: 0,
                queries,
                query_slots: Default::default(),
                free_slots: (0..QUERIES).collect(),
                later: Default::default(),
                memory_types,
                passes: 0,
                skipped: 0,
                waited: Default::default(),
                submits: 0,
                times: std::env::var_os("ZAKURO_PASS_TIMES").map(|_| Times { counters: std::env::var_os("ZAKURO_PASS_COUNTERS").and_then(|_| super::counters::Counters::open()), ..Times::default() }),
            })
        }
    }

    fn device(&self) -> ash::Device {
        self.shared.device.device.clone()
    }

    pub fn serial(&self) -> u64 {
        self.serial
    }

    pub fn counted(&mut self) -> (u32, u32, std::time::Duration) {
        self.report_times();
        (std::mem::take(&mut self.passes), std::mem::take(&mut self.skipped), std::mem::take(&mut self.waited))
    }

    /// the command buffer draws go into, begun if it wasn't.
    fn main(&mut self) -> vk::CommandBuffer {
        if !self.recording {
            let device = self.device();
            let frame = &mut self.frames[self.at];
            // SAFETY: the frame's last submission was waited for when this
            // one was taken up
            unsafe {
                if let Err(error) = device.begin_command_buffer(frame.main, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) {
                    log::error!("could not record, {error}");
                }
            }
            self.recording = true;
        }
        self.frames[self.at].main
    }

    fn upload_commands(&mut self) -> vk::CommandBuffer {
        self.main();
        let device = self.device();
        let frame = &mut self.frames[self.at];
        if !frame.uploading {
            // SAFETY: as for the main one
            unsafe {
                if let Err(error) = device.begin_command_buffer(frame.upload, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) {
                    log::error!("could not record, {error}");
                }
            }
            frame.uploading = true;
        }
        frame.upload
    }

    fn end_pass(&mut self) {
        if let Some(pass) = self.pass.take() {
            let device = self.device();
            // SAFETY: a pass is open in the main command buffer
            unsafe { device.cmd_end_rendering(self.frames[self.at].main) };
            if self.times.is_some() {
                let size = |texture: u32| self.images.get(&texture).map_or([0, 0], |image| [image.width, image.height]);
                let ([w, h], [dw, dh]) = (size(pass.color), size(pass.depth));
                self.time([w, h, dw, dh]);
            }
        }
    }

    /// hands over what is recorded, waits for it, and counts the time under
    /// a shape.
    fn time(&mut self, shape: Shape) {
        if self.times.is_none() || !self.recording {
            return;
        }
        let since = std::time::Instant::now();
        let serial = self.serial;
        // clearing what others did since the last pass
        if let Some(counters) = self.times.as_mut().and_then(|times| times.counters.as_mut()) {
            counters.read();
        }
        self.submit();
        self.wait(serial);
        let micros = since.elapsed().as_micros() as u64;
        if let Some(times) = &mut self.times {
            if let Some(counters) = &mut times.counters {
                counters.pass(shape);
            }
            let draws = if shape == [0; 4] { 0 } else { std::mem::take(&mut times.draws) };
            let held = times.by_shape.entry(shape).or_default();
            *held = (held.0 + 1, held.1 + draws, held.2 + micros);
        }
    }

    fn report_times(&mut self) {
        let Some(times) = &mut self.times else { return };
        let whiten = std::path::Path::new("/storage/prof/white-textures").exists();
        if whiten != self.whiten {
            self.whiten = whiten;
            log::info!("pass times: textures of the draws with depth now {}", if whiten { "white" } else { "their own" });
        }
        if let Some(counters) = &mut times.counters {
            counters.report();
        }
        let [begun, color_cleared, depth_cleared, within] = std::mem::take(&mut times.begun);
        if let Some([left, top, right, bottom]) = times.drawn_box.take() {
            log::info!("pass loads: {begun} passes with depth, colour cleared in {color_cleared}, depth in {depth_cleared}, {within} clears within one, drawn from {left},{top} to {right},{bottom}");
        }
        let fresh = std::path::Path::new("/storage/prof/fresh-attachments").exists();
        if fresh != self.fresh {
            self.fresh = fresh;
            log::info!("pass times: passes with depth now {}", if fresh { "start cleared" } else { "load what was there" });
        }
        let mut all: Vec<_> = times.by_shape.drain().collect();
        all.sort_by_key(|(_, (.., micros))| std::cmp::Reverse(*micros));
        let total: u64 = all.iter().map(|(_, (.., micros))| micros).sum();
        log::info!("pass times: {} ms in all", total / 1000);
        for ([w, h, dw, dh], (count, draws, micros)) in all.into_iter().take(12) {
            let what = if [w, h, dw, dh] == [0; 4] { "between passes".to_string() } else { format!("colour {w}x{h} depth {dw}x{dh}") };
            log::info!("pass times: {what}: {count} times, {draws} draws, {} ms, {:.2} ms each", micros / 1000, micros as f64 / 1000.0 / count as f64);
        }
        let mut programs: Vec<_> = times.by_program.drain().collect();
        programs.sort_by_key(|(_, (_, vertices))| std::cmp::Reverse(*vertices));
        for (([w, h], program), (draws, vertices)) in programs.into_iter().take(24) {
            log::info!("pass programs: {w}x{h} program {program}: {draws} draws, {vertices} vertices");
        }
    }

    pub fn submit(&mut self) {
        if !self.recording {
            return;
        }
        self.end_pass();
        // ending a timed pass hands it over itself
        if !self.recording {
            return;
        }
        let device = self.device();
        let frame = &mut self.frames[self.at];
        // SAFETY: both buffers are recording, the fence is unsignalled
        unsafe {
            let mut buffers = Vec::with_capacity(2);
            if frame.uploading {
                let _ = device.end_command_buffer(frame.upload);
                buffers.push(frame.upload);
            }
            // what the CPU reads back is made visible to it
            let barriers = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ)];
            device.cmd_pipeline_barrier2(frame.main, &vk::DependencyInfo::default().memory_barriers(&barriers));
            let _ = device.end_command_buffer(frame.main);
            buffers.push(frame.main);
            let submit = [vk::SubmitInfo::default().command_buffers(&buffers)];
            if let Err(error) = device.queue_submit(self.shared.device.queue, &submit, frame.fence) {
                log::error!("could not hand work to the GPU, {error}");
            }
        }
        frame.serial = self.serial;
        frame.uploading = false;
        self.recording = false;
        self.serial += 1;
        self.draws = 0;
        self.at = (self.at + 1) % FRAMES;
        self.recycle(self.at);
        self.submits += 1;
        if self.submits % 1500 == 0 {
            self.shared.save_cache();
        }
    }

    /// waits for a frame's submission and takes its things back.
    fn recycle(&mut self, at: usize) {
        let device = self.device();
        let frame = &mut self.frames[at];
        if frame.serial == 0 {
            return;
        }
        let since = std::time::Instant::now();
        // SAFETY: the fence was submitted with the frame
        unsafe {
            if let Err(error) = device.wait_for_fences(&[frame.fence], true, 5_000_000_000) {
                log::error!("could not wait for the GPU, {error}");
            }
            let _ = device.reset_fences(&[frame.fence]);
            let _ = device.reset_descriptor_pool(frame.pool, vk::DescriptorPoolResetFlags::empty());
        }
        self.waited += since.elapsed();
        self.completed = self.completed.max(frame.serial);
        frame.serial = 0;
        frame.sets.clear();
        frame.staged = (0, 0);
        for garbage in std::mem::take(&mut frame.garbage) {
            // SAFETY: the submission that used it is done
            unsafe {
                match garbage {
                    Garbage::Buffer(buffer, memory) => {
                        device.destroy_buffer(buffer, None);
                        device.free_memory(memory, None);
                    }
                    Garbage::Image(image) => {
                        for view in [image.view, image.stencil_view, image.attach] {
                            device.destroy_image_view(view, None);
                        }
                        device.destroy_image(image.image, None);
                        device.free_memory(image.memory, None);
                    }
                }
            }
        }
    }

    /// until a submission is done, handing it over first if it hasn't been.
    pub fn wait(&mut self, serial: u64) {
        if serial >= self.serial {
            self.submit();
        }
        if serial <= self.completed {
            return;
        }
        // the oldest first, so that what they used goes in order
        for step in 0..FRAMES {
            let at = (self.at + step) % FRAMES;
            if self.frames[at].serial != 0 && self.frames[at].serial <= serial {
                self.recycle(at);
            }
        }
    }

    /// keeps something until the work recorded so far is done.
    fn throw(&mut self, garbage: Garbage) {
        // what is recorded or in flight may use it: with the frame being
        // recorded it outlives both
        self.main();
        self.frames[self.at].garbage.push(garbage);
    }

    /// bytes put where the GPU copies them from.
    fn stage(&mut self, bytes: &[u8]) -> Option<(vk::Buffer, u64)> {
        self.main();
        let frame = &mut self.frames[self.at];
        let (mut chunk, mut offset) = frame.staged;
        offset = offset.next_multiple_of(16);
        while frame.staging.get(chunk).is_some_and(|held| offset + bytes.len() > held.size) {
            (chunk, offset) = (chunk + 1, 0);
        }
        if chunk == frame.staging.len() {
            match make_memory(&self.shared, &self.memory_types, bytes.len().max(STAGING_CHUNK), false) {
                Ok(memory) => frame.staging.push(memory),
                Err(error) => {
                    log::error!("could not stage an upload, {error}");
                    return None;
                }
            }
        }
        let held = &frame.staging[chunk];
        // SAFETY: the chunk holds the offset and length
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), held.mapped.add(offset), bytes.len()) };
        frame.staged = (chunk, offset + bytes.len());
        Some((held.buffer, offset as u64))
    }

    // textures

    pub fn storage(&mut self, texture: u32, levels: u32, format: u32, width: u32, height: u32) -> Result<(), String> {
        let swizzle = self.swizzles.remove(&texture).unwrap_or([glow::RED, glow::GREEN, glow::BLUE, glow::ALPHA]);
        let image = make_image(&self.shared, &self.memory_types, levels, format, width, height, swizzle)?;
        if let Some(old) = self.images.insert(texture, image) {
            self.throw(Garbage::Image(Box::new(old)));
        }
        Ok(())
    }

    pub fn parameter(&mut self, texture: u32, parameter: u32, value: u32) {
        match parameter {
            glow::DEPTH_STENCIL_TEXTURE_MODE => {
                self.stencil_mode.insert(texture, value == glow::STENCIL_INDEX);
            }
            glow::TEXTURE_SWIZZLE_R..=glow::TEXTURE_SWIZZLE_A => {
                let swizzle = self.swizzles.entry(texture).or_insert([glow::RED, glow::GREEN, glow::BLUE, glow::ALPHA]);
                swizzle[(parameter - glow::TEXTURE_SWIZZLE_R) as usize] = value;
            }
            _ => {}
        }
    }

    pub fn delete_texture(&mut self, texture: u32) {
        self.stencil_mode.remove(&texture);
        if self.pass.as_ref().is_some_and(|pass| pass.color == texture || pass.depth == texture) {
            self.end_pass();
        }
        if let Some(image) = self.images.remove(&texture) {
            self.throw(Garbage::Image(Box::new(image)));
        }
    }

    /// puts an image in a layout, a clear still owed to it done first.
    fn ready(&mut self, texture: u32, layout: vk::ImageLayout) {
        let Some(image) = self.images.get(&texture) else { return };
        if image.layout == layout && image.clear.is_none() {
            let serial = self.serial;
            self.images.get_mut(&texture).unwrap().used = serial;
            return;
        }
        self.end_pass();
        let cmd = self.main();
        let device = self.device();
        let serial = self.serial;
        let image = self.images.get_mut(&texture).unwrap();
        image.used = serial;
        if let Some(value) = image.clear.take() {
            barrier(&device, cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let range = [vk::ImageSubresourceRange { aspect_mask: image.aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }];
            // SAFETY: recording, outside a pass, the image in the layout
            unsafe {
                if image.aspect == vk::ImageAspectFlags::COLOR {
                    device.cmd_clear_color_image(cmd, image.image, image.layout, &value.color, &range);
                } else {
                    device.cmd_clear_depth_stencil_image(cmd, image.image, image.layout, &value.depth_stencil, &range);
                }
            }
        }
        if image.layout != layout || layout == vk::ImageLayout::TRANSFER_DST_OPTIMAL {
            barrier(&device, cmd, image, layout);
        }
    }

    fn clear(&mut self, texture: u32, value: vk::ClearValue) {
        let Some(image) = self.images.get_mut(&texture) else { return };
        let open = self.pass.as_ref().and_then(|pass| (pass.color == texture || pass.depth == texture).then_some(pass.extent));
        let Some(extent) = open else {
            // done as the next pass into it begins, which costs nothing
            image.clear = Some(value);
            return;
        };
        let attachment = [vk::ClearAttachment { aspect_mask: image.aspect, color_attachment: 0, clear_value: value }];
        let rect = [vk::ClearRect { rect: vk::Rect2D { offset: Default::default(), extent }, base_array_layer: 0, layer_count: 1 }];
        let device = self.device();
        if let Some(times) = self.times.as_mut().filter(|_| self.pass.as_ref().is_some_and(|pass| pass.depth != 0)) {
            times.begun[3] += 1;
        }
        // SAFETY: the pass open has the image as this attachment
        unsafe { device.cmd_clear_attachments(self.frames[self.at].main, &attachment, &rect) };
    }

    pub fn clear_color(&mut self, texture: u32, color: [f32; 4]) {
        self.clear(texture, vk::ClearValue { color: vk::ClearColorValue { float32: color } });
    }

    pub fn clear_depth(&mut self, texture: u32, depth: f32, stencil: u32) {
        self.clear(texture, vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil } });
    }

    pub fn upload(&mut self, texture: u32, level: u32, [x, y, width, height]: [i32; 4], bytes: &[u8]) {
        let Some(image) = self.images.get(&texture) else { return };
        if level >= image.levels || width <= 0 || height <= 0 {
            return;
        }
        // one the frame's draws have not touched is filled ahead of them,
        // without breaking their pass
        let ahead = image.used != self.serial && image.clear.is_none();
        let (depth, gl_format) = (image.aspect != vk::ImageAspectFlags::COLOR, image.gl_format);
        let pixels = width as usize * height as usize;
        let (planes, stencils);
        let mut regions = Vec::with_capacity(2);
        let region = |aspect, offset| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: level, base_array_layer: 0, layer_count: 1 })
                .image_offset(vk::Offset3D { x, y, z: 0 })
                .image_extent(vk::Extent3D { width: width as u32, height: height as u32, depth: 1 })
        };
        let buffer = if depth {
            if bytes.len() < pixels * 4 {
                return;
            }
            let float = self.shared.depth_format == vk::Format::D32_SFLOAT_S8_UINT;
            let words = bytes.chunks_exact(4).take(pixels).map(|word| u32::from_ne_bytes([word[0], word[1], word[2], word[3]]));
            planes = words.clone().flat_map(|word| if float { ((word >> 8) as f32 / 16_777_215.0).to_bits() } else { word >> 8 }.to_le_bytes()).collect::<Vec<u8>>();
            stencils = words.map(|word| word as u8).collect::<Vec<u8>>();
            let mut both = planes;
            both.extend_from_slice(&stencils);
            let Some((buffer, at)) = self.stage(&both) else { return };
            regions.push(region(vk::ImageAspectFlags::DEPTH, at));
            regions.push(region(vk::ImageAspectFlags::STENCIL, at + pixels as u64 * 4));
            buffer
        } else {
            let needed = match gl_format {
                glow::RGBA8 => pixels * 4,
                glow::R8 => pixels,
                glow::COMPRESSED_RGB8_ETC2 => (width as usize).div_ceil(4) * (height as usize).div_ceil(4) * 8,
                _ => pixels * 2,
            };
            if bytes.len() < needed {
                return;
            }
            let Some((buffer, at)) = self.stage(&bytes[..needed]) else { return };
            regions.push(region(vk::ImageAspectFlags::COLOR, at));
            buffer
        };
        let device = self.device();
        let cmd = if ahead {
            self.upload_commands()
        } else {
            self.ready(texture, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            self.end_pass();
            self.main()
        };
        let image = self.images.get_mut(&texture).unwrap();
        if ahead {
            barrier(&device, cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        }
        // SAFETY: recording outside a pass, the regions lie in the staged
        // bytes and the image
        unsafe { device.cmd_copy_buffer_to_image(cmd, buffer, image.image, image.layout, &regions) };
        barrier(&device, cmd, image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    }

    pub fn blit(&mut self, from: u32, to: u32, source: [i32; 4], target: [i32; 4], linear: bool) {
        if from == to || !self.images.contains_key(&from) || !self.images.contains_key(&to) {
            return;
        }
        self.end_pass();
        self.ready(from, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        self.ready(to, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let cmd = self.main();
        let device = self.device();
        let (source_image, target_image) = (&self.images[&from], &self.images[&to]);
        let layers = |aspect| vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let size = |r: [i32; 4]| (r[2] - r[0], r[3] - r[1]);
        // SAFETY: recording outside a pass, both images in their layouts
        unsafe {
            if size(source) == size(target) && size(source).0 > 0 && size(source).1 > 0 {
                let copy = [vk::ImageCopy::default()
                    .src_subresource(layers(source_image.aspect))
                    .src_offset(vk::Offset3D { x: source[0], y: source[1], z: 0 })
                    .dst_subresource(layers(target_image.aspect))
                    .dst_offset(vk::Offset3D { x: target[0], y: target[1], z: 0 })
                    .extent(vk::Extent3D { width: size(source).0 as u32, height: size(source).1 as u32, depth: 1 })];
                device.cmd_copy_image(cmd, source_image.image, source_image.layout, target_image.image, target_image.layout, &copy);
            } else {
                let corners = |r: [i32; 4]| [vk::Offset3D { x: r[0], y: r[1], z: 0 }, vk::Offset3D { x: r[2], y: r[3], z: 1 }];
                let region = [vk::ImageBlit::default().src_subresource(layers(source_image.aspect)).src_offsets(corners(source)).dst_subresource(layers(target_image.aspect)).dst_offsets(corners(target))];
                let filter = if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
                device.cmd_blit_image(cmd, source_image.image, source_image.layout, target_image.image, target_image.layout, &region, filter);
            }
        }
    }

    fn copy_to(&mut self, texture: u32, [x, y, width, height]: [i32; 4], buffer: vk::Buffer) {
        self.end_pass();
        self.ready(texture, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let cmd = self.main();
        let device = self.device();
        let Some(image) = self.images.get(&texture) else { return };
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_offset(vk::Offset3D { x, y, z: 0 })
            .image_extent(vk::Extent3D { width: width as u32, height: height as u32, depth: 1 })];
        // SAFETY: recording outside a pass, the buffer holds the region
        unsafe { device.cmd_copy_image_to_buffer(cmd, image.image, image.layout, buffer, &region) };
    }

    fn fetch(&self, memory: &Memory, out: &mut [u8]) {
        if !memory.coherent {
            let range = [vk::MappedMemoryRange::default().memory(memory.memory).size(vk::WHOLE_SIZE)];
            // SAFETY: the memory is mapped whole
            unsafe {
                let _ = self.shared.device.device.invalidate_mapped_memory_ranges(&range);
            }
        }
        // SAFETY: the GPU is done writing the buffer, which covers this
        unsafe { std::ptr::copy_nonoverlapping(memory.mapped, out.as_mut_ptr(), out.len().min(memory.size)) };
    }

    pub fn read(&mut self, texture: u32, rect: [i32; 4], out: &mut [u8]) {
        if !self.images.contains_key(&texture) || rect[2] <= 0 || rect[3] <= 0 {
            return;
        }
        let memory = match make_memory(&self.shared, &self.memory_types, rect[2] as usize * rect[3] as usize * 4, true) {
            Ok(memory) => memory,
            Err(error) => return log::error!("could not read back, {error}"),
        };
        self.copy_to(texture, rect, memory.buffer);
        let serial = self.serial;
        self.wait(serial);
        self.fetch(&memory, out);
        self.throw(Garbage::Buffer(memory.buffer, memory.memory));
    }

    pub fn read_later(&mut self, key: u64, tag: u64, texture: u32, width: i32, height: i32) -> Option<(Vec<u8>, u64)> {
        if !self.images.contains_key(&texture) || width <= 0 || height <= 0 {
            return None;
        }
        let size = width as usize * height as usize * 4;
        let mut later = self.later.remove(&key).unwrap_or(Later { buffers: [None, None], pending: None });
        let into = later.pending.map_or(0, |(buffer, ..)| 1 - buffer);
        if later.buffers[into].as_ref().is_none_or(|memory| memory.size != size) {
            if let Some(old) = later.buffers[into].take() {
                self.throw(Garbage::Buffer(old.buffer, old.memory));
            }
            later.buffers[into] = make_memory(&self.shared, &self.memory_types, size, true).map_err(|error| log::error!("could not read back, {error}")).ok();
        }
        let buffer = later.buffers[into].as_ref()?.buffer;
        self.copy_to(texture, [0, 0, width, height], buffer);
        let serial = self.serial;
        self.submit();
        let (ready, ready_serial, ready_tag) = later.pending.filter(|&(at, ..)| later.buffers[at].as_ref().is_some_and(|memory| memory.size == size)).unwrap_or((into, serial, tag));
        self.wait(ready_serial);
        let mut out = vec![0u8; size];
        self.fetch(later.buffers[ready].as_ref()?, &mut out);
        later.pending = Some((into, serial, tag));
        self.later.insert(key, later);
        Some((out, ready_tag))
    }

    // buffers

    pub fn buffer(&mut self, name: u32, size: usize, data: Option<&[u8]>) -> Result<(), String> {
        let memory = make_memory(&self.shared, &self.memory_types, size, false)?;
        if let Some(data) = data {
            // SAFETY: the buffer is at least this long
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), memory.mapped, data.len().min(size)) };
        }
        if let Some(old) = self.buffers.insert(name, memory) {
            self.throw(Garbage::Buffer(old.buffer, old.memory));
        }
        Ok(())
    }

    pub fn mapped(&self, name: u32) -> *mut u8 {
        self.buffers.get(&name).map_or(std::ptr::null_mut(), |memory| memory.mapped)
    }

    pub fn is_buffer(&self, name: u32) -> bool {
        self.buffers.contains_key(&name)
    }

    pub fn delete_buffer(&mut self, name: u32) {
        if let Some(memory) = self.buffers.remove(&name) {
            self.uniform_sets.retain(|key, _| key[0] != vk::Handle::as_raw(memory.buffer) && key[2] != vk::Handle::as_raw(memory.buffer));
            self.throw(Garbage::Buffer(memory.buffer, memory.memory));
        }
    }

    // queries

    pub fn create_query(&mut self, name: u32) -> Result<(), String> {
        let slot = self.free_slots.pop().ok_or("no queries left")?;
        self.query_slots.insert(name, (slot, 0, false));
        Ok(())
    }

    pub fn reset_query(&mut self, name: u32) {
        let device = self.device();
        if let Some(held) = self.query_slots.get_mut(&name) {
            // SAFETY: its last use, if any, was read back before it came
            // round again
            unsafe { device.reset_query_pool(self.queries, held.0, 1) };
            (held.1, held.2) = (0, false);
        }
    }

    /// what the query counted and whether that is known, one no draw went
    /// into counting as seen.
    pub fn query_result(&mut self, name: u32) -> (u32, bool) {
        let Some(&(slot, serial, used)) = self.query_slots.get(&name) else { return (1, true) };
        if !used {
            return (1, true);
        }
        if serial >= self.serial {
            return (1, false);
        }
        let mut result = [[0u32; 2]; 1];
        // SAFETY: the query was submitted
        let asked = unsafe { self.device().get_query_pool_results(self.queries, slot, &mut result, vk::QueryResultFlags::WITH_AVAILABILITY) };
        match asked {
            Ok(()) | Err(vk::Result::NOT_READY) => (result[0][0], result[0][1] != 0),
            Err(_) => (1, true),
        }
    }

    // draws

    fn sampler(&mut self, state: SamplerState) -> vk::Sampler {
        let device = self.device();
        *self.samplers.entry(state).or_insert_with(|| {
            let filter = |gl: u32| if matches!(gl, glow::LINEAR | glow::LINEAR_MIPMAP_NEAREST | glow::LINEAR_MIPMAP_LINEAR) { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
            let mips = !matches!(state.min, glow::NEAREST | glow::LINEAR);
            let between = matches!(state.min, glow::NEAREST_MIPMAP_LINEAR | glow::LINEAR_MIPMAP_LINEAR);
            let wrap = |gl: u32| match gl {
                glow::REPEAT => vk::SamplerAddressMode::REPEAT,
                glow::MIRRORED_REPEAT => vk::SamplerAddressMode::MIRRORED_REPEAT,
                _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            };
            // without mips, a level of detail short of the next keeps the
            // two filters apart as GL has them
            let (min_lod, max_lod) = if mips { (state.min_lod.max(0) as f32, state.max_lod.clamp(0, 16) as f32) } else { (0.0, 0.25) };
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(filter(state.mag))
                .min_filter(filter(state.min))
                .mipmap_mode(if between { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
                .address_mode_u(wrap(state.wrap[0]))
                .address_mode_v(wrap(state.wrap[1]))
                .min_lod(min_lod)
                .max_lod(max_lod);
            // SAFETY: a sampler from the live device
            unsafe { device.create_sampler(&info, None) }.unwrap_or_default()
        })
    }

    fn sampler_set(&mut self, state: &State, linked: &Linked, textures: [u32; UNITS as usize], white: bool) -> Option<vk::DescriptorSet> {
        let mut images = [(vk::ImageView::null(), vk::Sampler::null()); UNITS as usize];
        for (unit, held) in images.iter_mut().enumerate() {
            let texture = if linked.meta.units & 1 << unit != 0 { textures[unit] } else { 0 };
            let sampler = state.sampler_states.get(&state.samplers[unit]).copied().unwrap_or_default();
            let sampler = self.sampler(sampler);
            let view = self.images.get(&texture).map_or(self.blank.view, |image| if self.stencil_mode.get(&texture) == Some(&true) { image.stencil_view } else { image.view });
            *held = (if white { self.white.view } else { view }, sampler);
        }
        let device = self.device();
        let key = images.map(|(view, sampler)| (vk::Handle::as_raw(view), vk::Handle::as_raw(sampler)));
        let frame = &mut self.frames[self.at];
        if let Some(&set) = frame.sets.get(&key) {
            return Some(set);
        }
        let layouts = [self.shared.set_layouts[0]];
        // SAFETY: the pool is the frame's, the views and samplers live
        unsafe {
            let set = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(frame.pool).set_layouts(&layouts)).ok()?[0];
            let infos = images.map(|(view, sampler)| [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }]);
            let writes: Vec<_> = infos.iter().enumerate().map(|(unit, info)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(unit as u32).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(info)).collect();
            device.update_descriptor_sets(&writes, &[]);
            frame.sets.insert(key, set);
            Some(set)
        }
    }

    /// the sets of the uniform blocks and of the tables, their offsets given
    /// as they are bound.
    fn buffer_sets(&mut self, state: &State) -> Option<(vk::DescriptorSet, [u32; 2], vk::DescriptorSet, u32)> {
        let device = self.device();
        let of = |(name, offset, size): (u32, u32, u32)| match self.buffers.get(&name) {
            Some(memory) => (memory.buffer, offset, size as u64),
            None => (self.dummy.buffer, 0, self.dummy.size as u64),
        };
        let [a, b, c] = state.ranges.map(of);
        let raw = vk::Handle::as_raw;
        let allocate = |layout: vk::DescriptorSetLayout| {
            let layouts = [layout];
            // SAFETY: the pool is the recorder's
            unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.uniform_pool).set_layouts(&layouts)) }.ok().map(|sets| sets[0])
        };
        let write = |set, binding, ty, buffer, range| {
            let info = [vk::DescriptorBufferInfo { buffer, offset: 0, range }];
            // SAFETY: the set is new and the buffer live
            unsafe { device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(ty).buffer_info(&info)], &[]) };
        };
        let key = [raw(a.0), a.2, raw(b.0), b.2];
        let uniforms = match self.uniform_sets.get(&key) {
            Some(&set) => set,
            None => {
                let set = allocate(self.shared.set_layouts[1])?;
                write(set, 3, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, a.0, a.2);
                write(set, 6, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, b.0, b.2);
                self.uniform_sets.insert(key, set);
                set
            }
        };
        let key = [raw(c.0), c.2];
        let storage = match self.storage_sets.get(&key) {
            Some(&set) => set,
            None => {
                let set = allocate(self.shared.set_layouts[2])?;
                write(set, 4, vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, c.0, c.2);
                self.storage_sets.insert(key, set);
                set
            }
        };
        Some((uniforms, [a.1, b.1], storage, c.1))
    }

    /// a slot switched off reads its constant, from a buffer it never steps in.
    fn constant(&mut self, value: [f32; 4]) -> Option<(vk::Buffer, u64)> {
        const SIZE: usize = 64 << 10;
        if self.constants_at + 16 > SIZE * self.constants.len().max(1) || self.constants.is_empty() {
            // a ring the frames in flight cannot lap
            if self.constants.is_empty() {
                self.constants.push(make_memory(&self.shared, &self.memory_types, SIZE * 8, false).ok()?);
            }
            self.constants_at = 0;
        }
        let memory = &self.constants[0];
        if self.constants_at + 16 > memory.size {
            self.constants_at = 0;
        }
        let at = self.constants_at;
        // SAFETY: inside the ring
        unsafe { std::ptr::copy_nonoverlapping(value.as_ptr().cast::<u8>(), memory.mapped.add(at), 16) };
        self.constants_at += 16;
        Some((memory.buffer, at as u64))
    }

    /// opens a pass over the framebuffer's images, unless one is open.
    fn pass(&mut self, [color, depth]: [u32; 2]) -> Option<vk::Extent2D> {
        let color = if self.images.contains_key(&color) { color } else { 0 };
        let depth = if self.images.contains_key(&depth) { depth } else { 0 };
        if let Some(pass) = &self.pass {
            if pass.color == color && pass.depth == depth {
                return Some(pass.extent);
            }
        }
        self.end_pass();
        if self.draws >= DRAWS_BEFORE_SUBMIT {
            self.submit();
        }
        // so that the pass's time is its own
        self.time([0; 4]);
        let extent = [color, depth].iter().filter_map(|t| self.images.get(t)).fold(None, |least: Option<vk::Extent2D>, image| {
            Some(least.map_or(vk::Extent2D { width: image.width, height: image.height }, |e| vk::Extent2D { width: e.width.min(image.width), height: e.height.min(image.height) }))
        })?;
        let cmd = self.main();
        let device = self.device();
        let serial = self.serial;
        let mut attachment = |texture: u32, layout: vk::ImageLayout, fresh: Option<vk::ClearValue>| {
            let image = self.images.get_mut(&texture)?;
            // a barrier even in the same layout: the pass before may have
            // drawn into it
            barrier(&device, cmd, image, layout);
            image.used = serial;
            let clear = image.clear.take().or(fresh);
            Some(
                vk::RenderingAttachmentInfo::default()
                    .image_view(image.attach)
                    .image_layout(layout)
                    .load_op(if clear.is_some() { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD })
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(clear.unwrap_or_default()),
            )
        };
        let mut cleared = [false; 2];
        let fresh = self.fresh && depth != 0;
        let black = fresh.then(vk::ClearValue::default);
        let far = fresh.then_some(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: self.far, stencil: 0 } });
        let colors: Vec<_> = attachment(color, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, black).into_iter().collect();
        let depths = attachment(depth, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, far);
        let mut info = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: Default::default(), extent }).layer_count(1).color_attachments(&colors);
        if let Some(depths) = &depths {
            info = info.depth_attachment(depths).stencil_attachment(depths);
        }
        // SAFETY: recording, every attachment in its layout
        unsafe { device.cmd_begin_rendering(cmd, &info) };
        cleared[0] = colors.first().is_some_and(|attachment| attachment.load_op == vk::AttachmentLoadOp::CLEAR);
        cleared[1] = depths.as_ref().is_some_and(|attachment| attachment.load_op == vk::AttachmentLoadOp::CLEAR);
        if depth != 0 {
            if let Some(times) = &mut self.times {
                times.begun[0] += 1;
                times.begun[1] += u32::from(cleared[0]);
                times.begun[2] += u32::from(cleared[1]);
            }
        }
        self.passes += 1;
        self.pass = Some(Pass { color, depth, extent });
        Some(extent)
    }

    pub fn draw(&mut self, state: &State, query: u32, call: Call) {
        let Some(linked) = self.shared.programs.lock().unwrap().get(&state.program).cloned() else { return };
        let Some(&[color, depth]) = state.framebuffers.get(&state.draw) else { return };
        let Some(array) = state.arrays.get(&state.vertex_array) else { return };
        if state.viewport[2] <= 0 || state.viewport[3] <= 0 {
            return;
        }
        let has = |t: u32| self.images.contains_key(&t);
        let mut formats = [0i32; 16];
        for (slot, format) in formats.iter_mut().enumerate() {
            if linked.meta.inputs & 1 << slot != 0 {
                *format = if array.enabled & 1 << slot != 0 { array.slots[slot].format } else { vk::Format::R32G32B32A32_SFLOAT.as_raw() };
            }
        }
        let gl_factor = |factor: u32| {
            use vk::BlendFactor as F;
            match factor {
                glow::ZERO => F::ZERO,
                glow::ONE => F::ONE,
                glow::SRC_COLOR => F::SRC_COLOR,
                glow::ONE_MINUS_SRC_COLOR => F::ONE_MINUS_SRC_COLOR,
                glow::DST_COLOR => F::DST_COLOR,
                glow::ONE_MINUS_DST_COLOR => F::ONE_MINUS_DST_COLOR,
                glow::SRC_ALPHA => F::SRC_ALPHA,
                glow::ONE_MINUS_SRC_ALPHA => F::ONE_MINUS_SRC_ALPHA,
                glow::DST_ALPHA => F::DST_ALPHA,
                glow::ONE_MINUS_DST_ALPHA => F::ONE_MINUS_DST_ALPHA,
                glow::CONSTANT_COLOR => F::CONSTANT_COLOR,
                glow::ONE_MINUS_CONSTANT_COLOR => F::ONE_MINUS_CONSTANT_COLOR,
                glow::CONSTANT_ALPHA => F::CONSTANT_ALPHA,
                glow::ONE_MINUS_CONSTANT_ALPHA => F::ONE_MINUS_CONSTANT_ALPHA,
                _ => F::SRC_ALPHA_SATURATE,
            }
            .as_raw() as u32
        };
        let gl_equation = |equation: u32| {
            use vk::BlendOp as O;
            match equation {
                glow::FUNC_SUBTRACT => O::SUBTRACT,
                glow::FUNC_REVERSE_SUBTRACT => O::REVERSE_SUBTRACT,
                glow::MIN => O::MIN,
                glow::MAX => O::MAX,
                _ => O::ADD,
            }
            .as_raw() as u32
        };
        let key = Key {
            program: state.program,
            blend: state.blending.then(|| {
                let [src_rgb, dst_rgb, src_alpha, dst_alpha] = state.factors.map(gl_factor);
                [gl_equation(state.equations[0]), gl_equation(state.equations[1]), src_rgb, dst_rgb, src_alpha, dst_alpha]
            }),
            color_mask: state.color_mask,
            color: has(color),
            depth: has(depth),
            formats,
        };
        // one with a game's vertex program is built aside, its draws left out
        // till then; the others are waited for
        let Some(pipeline) = self.shared.pipeline(key, &linked, !linked.meta.translated) else {
            self.skipped += 1;
            return;
        };
        // what is sampled is made ready before the pass opens
        let mut textures = state.textures;
        for (unit, texture) in textures.iter_mut().enumerate() {
            if linked.meta.units & 1 << unit == 0 || *texture == color || *texture == depth {
                *texture = 0;
            } else if self.images.contains_key(texture) {
                self.ready(*texture, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            }
        }
        if self.blank.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
            self.end_pass();
            let cmd = self.main();
            let device = self.device();
            barrier(&device, cmd, &mut self.blank, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        }
        if self.white.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
            self.end_pass();
            let cmd = self.main();
            let device = self.device();
            barrier(&device, cmd, &mut self.white, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        }
        self.far = if matches!(state.depth_func, glow::GREATER | glow::GEQUAL) { 0.0 } else { 1.0 };
        let Some(extent) = self.pass([color, depth]) else { return };
        if let Some(times) = self.times.as_mut().filter(|_| depth != 0) {
            let [x, y, w, h] = state.viewport;
            let [sx, sy, sw, sh] = if state.scissor_test { state.scissor } else { state.viewport };
            let kept = [x.max(sx), y.max(sy), (x + w).min(sx + sw), (y + h).min(sy + sh)];
            let held = times.drawn_box.unwrap_or(kept);
            times.drawn_box = Some([held[0].min(kept[0]), held[1].min(kept[1]), held[2].max(kept[2]), held[3].max(kept[3])]);
        }
        let Some(samplers) = self.sampler_set(state, &linked, textures, self.whiten && depth != 0) else { return };
        let Some((uniforms, uniform_offsets, storage, storage_offset)) = self.buffer_sets(state) else { return };
        let (mut buffers, mut offsets, mut strides) = ([vk::Buffer::null(); 16], [0u64; 16], [0u64; 16]);
        for slot in 0..16 {
            if linked.meta.inputs & 1 << slot == 0 {
                continue;
            }
            let held = array.slots[slot];
            match self.buffers.get(&held.buffer).filter(|_| array.enabled & 1 << slot != 0) {
                Some(memory) => (buffers[slot], offsets[slot], strides[slot]) = (memory.buffer, held.offset as u64, held.stride as u64),
                None => {
                    let Some((buffer, offset)) = self.constant(state.constants[slot]) else { return };
                    (buffers[slot], offsets[slot], strides[slot]) = (buffer, offset, 0);
                }
            }
        }
        let cmd = self.frames[self.at].main;
        let device = self.device();
        let [x, y, width, height] = state.viewport;
        let viewport = [vk::Viewport { x: x as f32, y: y as f32, width: width as f32, height: height as f32, min_depth: state.depth_range[0].clamp(0.0, 1.0), max_depth: state.depth_range[1].clamp(0.0, 1.0) }];
        let [x, y, width, height] = if state.scissor_test { state.scissor } else { [0, 0, extent.width as i32, extent.height as i32] };
        let (left, bottom) = (x.clamp(0, extent.width as i32), y.clamp(0, extent.height as i32));
        let (right, top) = ((x + width).clamp(left, extent.width as i32), (y + height).clamp(bottom, extent.height as i32));
        let scissor = [vk::Rect2D { offset: vk::Offset2D { x: left, y: bottom }, extent: vk::Extent2D { width: (right - left) as u32, height: (top - bottom) as u32 } }];
        let compare = |func: u32| vk::CompareOp::from_raw((func - glow::NEVER) as i32);
        let stencil = |op: u32| match op {
            glow::ZERO => vk::StencilOp::ZERO,
            glow::REPLACE => vk::StencilOp::REPLACE,
            glow::INCR => vk::StencilOp::INCREMENT_AND_CLAMP,
            glow::DECR => vk::StencilOp::DECREMENT_AND_CLAMP,
            glow::INVERT => vk::StencilOp::INVERT,
            glow::INCR_WRAP => vk::StencilOp::INCREMENT_AND_WRAP,
            glow::DECR_WRAP => vk::StencilOp::DECREMENT_AND_WRAP,
            _ => vk::StencilOp::KEEP,
        };
        let cull = match (state.culling, state.cull_face) {
            (false, _) => vk::CullModeFlags::NONE,
            (true, glow::FRONT) => vk::CullModeFlags::FRONT,
            _ => vk::CullModeFlags::BACK,
        };
        // Vulkan reckons winding with y the other way round
        let front = if state.front_face == glow::CCW { vk::FrontFace::CLOCKWISE } else { vk::FrontFace::COUNTER_CLOCKWISE };
        let both = vk::StencilFaceFlags::FRONT_AND_BACK;
        let slot = (query != 0).then(|| self.query_slots.get(&query).map(|held| held.0)).flatten();
        let push = state.push.get(&state.program).copied().unwrap_or([0; super::PUSH_BYTES]);
        // SAFETY: recording inside the pass, with a pipeline made for its
        // attachments and everything it reads bound
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);
            device.cmd_set_blend_constants(cmd, &state.blend_color);
            device.cmd_set_cull_mode(cmd, cull);
            device.cmd_set_front_face(cmd, front);
            device.cmd_set_depth_test_enable(cmd, state.depth_test && key.depth);
            device.cmd_set_depth_write_enable(cmd, state.depth_test && state.depth_mask && key.depth);
            device.cmd_set_depth_compare_op(cmd, compare(state.depth_func));
            device.cmd_set_stencil_test_enable(cmd, state.stencil_test && key.depth);
            device.cmd_set_stencil_op(cmd, both, stencil(state.stencil_op[0]), stencil(state.stencil_op[2]), stencil(state.stencil_op[1]), compare(state.stencil_func.0));
            device.cmd_set_stencil_reference(cmd, both, state.stencil_func.1 as u32);
            device.cmd_set_stencil_compare_mask(cmd, both, state.stencil_func.2);
            device.cmd_set_stencil_write_mask(cmd, both, state.stencil_mask);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.shared.layout, 0, &[samplers, uniforms, storage], &[uniform_offsets[0], uniform_offsets[1], storage_offset]);
            device.cmd_push_constants(cmd, self.shared.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, &push);
            for slot in (0..16).filter(|slot| linked.meta.inputs & 1 << slot != 0) {
                device.cmd_bind_vertex_buffers2(cmd, slot as u32, &buffers[slot..slot + 1], &offsets[slot..slot + 1], None, Some(&strides[slot..slot + 1]));
            }
            if let Some(slot) = slot {
                device.cmd_begin_query(cmd, self.queries, slot, vk::QueryControlFlags::empty());
            }
            match call {
                Call::Arrays { first, count } => device.cmd_draw(cmd, count, 1, first, 0),
                Call::Elements { count, short, offset, base } => {
                    if let Some(memory) = self.buffers.get(&array.elements) {
                        let kind = if short { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 };
                        device.cmd_bind_index_buffer(cmd, memory.buffer, offset as u64, kind);
                        device.cmd_draw_indexed(cmd, count, 1, 0, base, 0);
                    }
                }
            }
            if let Some(slot) = slot {
                device.cmd_end_query(cmd, self.queries, slot);
                let serial = self.serial;
                if let Some(held) = self.query_slots.get_mut(&query) {
                    (held.1, held.2) = (serial, true);
                }
            }
        }
        self.draws += 1;
        if let Some(times) = &mut self.times {
            times.draws += 1;
            if let Some(image) = self.pass.as_ref().filter(|pass| pass.depth != 0).and_then(|pass| self.images.get(&pass.color)) {
                let held = times.by_program.entry(([image.width, image.height], state.program)).or_default();
                let (Call::Arrays { count, .. } | Call::Elements { count, .. }) = call;
                *held = (held.0 + 1, held.1 + u64::from(count));
            }
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let device = self.device();
        // SAFETY: idle before the pool goes
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_command_pool(self.command_pool, None);
        }
    }
}
