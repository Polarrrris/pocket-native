//! programs, kept as SPIR-V, and the pipelines a draw's state makes of them,
//! built on threads of their own.

use super::shader::{Meta, PUSH_BYTES};
use crate::device::SharedDevice;
use ash::vk;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};

pub(crate) struct Linked {
    pub vertex: Vec<u32>,
    pub fragment: Vec<u32>,
    pub modules: [vk::ShaderModule; 2],
    pub meta: Meta,
}

/// all of a draw's state a pipeline is built with, the rest is set as it goes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub program: u32,
    /// equation rgb, alpha and factors, when blending.
    pub blend: Option<[u32; 6]>,
    pub color_mask: u8,
    pub color: bool,
    pub depth: bool,
    /// each vertex input's format.
    pub formats: [i32; 16],
}

enum Built {
    Coming,
    Ready(vk::Pipeline),
    Failed,
}

pub(crate) struct Shared {
    pub device: Arc<SharedDevice>,
    pub depth_format: vk::Format,
    pub set_layouts: [vk::DescriptorSetLayout; 3],
    pub layout: vk::PipelineLayout,
    pub cache: vk::PipelineCache,
    cache_path: Option<std::path::PathBuf>,
    /// where programs are written, when asked for.
    pub dump: Option<std::path::PathBuf>,
    pub programs: Mutex<HashMap<u32, Arc<Linked>>>,
    pub names: AtomicU32,
    built: Mutex<HashMap<Key, Built>>,
    changed: Condvar,
    jobs: Mutex<Option<std::sync::mpsc::Sender<(Key, Arc<Linked>)>>>,
    pub compiled: [AtomicU32; 2],
}

pub(crate) const UNITS: u32 = 6;

impl Shared {
    pub fn new(device: Arc<SharedDevice>, cache_path: Option<std::path::PathBuf>) -> Result<Arc<Shared>, String> {
        let vk_device = device.device.clone();
        let failed = |what: &'static str| move |error: vk::Result| format!("could not {what}, {error}");
        let dump = crate::raster::vulkan::shader_dump(&device.instance, device.physical);
        if let Some(to) = &dump {
            let _ = std::fs::create_dir_all(to);
        }
        // a pipeline out of the cache has no statistics to tell, and the
        // cache kept for playing is left alone
        let cache_path = cache_path.filter(|_| dump.is_none());
        let depth_format = crate::raster::vulkan::depth_format(&device.instance, device.physical).ok_or("the GPU can't draw into a depth and stencil format")?;
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let binding = |binding: u32, ty: vk::DescriptorType| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(ty).descriptor_count(1).stage_flags(stages);
        let samplers: Vec<_> = (0..UNITS).map(|unit| binding(unit, vk::DescriptorType::COMBINED_IMAGE_SAMPLER)).collect();
        let uniforms = [binding(3, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC), binding(6, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)];
        let storage = [binding(4, vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)];
        // SAFETY: everything is made from the live device, with create infos
        // that outlive their calls
        unsafe {
            let set = |bindings: &[vk::DescriptorSetLayoutBinding]| vk_device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings), None).map_err(failed("lay out descriptors"));
            let set_layouts = [set(&samplers)?, set(&uniforms)?, set(&storage)?];
            let push = [vk::PushConstantRange::default().stage_flags(stages).size(PUSH_BYTES as u32)];
            let layout = vk_device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&push), None).map_err(failed("lay out pipelines"))?;
            let initial = cache_path.as_ref().and_then(|path| std::fs::read(path).ok()).unwrap_or_default();
            let cache = vk_device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&initial), None).map_err(failed("make a pipeline cache"))?;
            let (sender, receiver) = std::sync::mpsc::channel::<(Key, Arc<Linked>)>();
            let shared = Arc::new(Shared {
                device,
                depth_format,
                set_layouts,
                layout,
                cache,
                cache_path,
                dump,
                programs: Default::default(),
                names: AtomicU32::new(1),
                built: Default::default(),
                changed: Condvar::new(),
                jobs: Mutex::new(Some(sender)),
                compiled: Default::default(),
            });
            let receiver = Arc::new(Mutex::new(receiver));
            for _ in 0..2 {
                let (receiver, shared) = (receiver.clone(), Arc::downgrade(&shared));
                std::thread::Builder::new()
                    .name("vkes-pipelines".into())
                    .spawn(move || {
                        // SAFETY: lowers this thread's priority alone
                        unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 10) };
                        loop {
                            let job = receiver.lock().unwrap().recv();
                            let (Ok((key, linked)), Some(shared)) = (job, shared.upgrade()) else { break };
                            shared.build(key, &linked);
                        }
                    })
                    .map_err(|error| error.to_string())?;
            }
            Ok(shared)
        }
    }

    pub fn name(&self) -> u32 {
        self.names.fetch_add(1, Ordering::Relaxed)
    }

    pub fn module(&self, words: &[u32]) -> Result<vk::ShaderModule, String> {
        // SAFETY: the words are a module glslang made
        unsafe { self.device.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }.map_err(|error| format!("could not load a shader, {error}"))
    }

    fn build(&self, key: Key, linked: &Linked) {
        let started = std::time::Instant::now();
        let built = match self.create(&key, linked) {
            Ok(pipeline) => Built::Ready(pipeline),
            Err(error) => {
                log::error!("could not build a pipeline, {error}");
                Built::Failed
            }
        };
        self.compiled[0].fetch_add(1, Ordering::Relaxed);
        self.compiled[1].fetch_add(started.elapsed().as_millis() as u32, Ordering::Relaxed);
        self.built.lock().unwrap().insert(key, built);
        self.changed.notify_all();
    }

    /// the state's pipeline, none while it is built elsewhere, unless the
    /// caller would rather wait for it.
    pub fn pipeline(&self, key: Key, linked: &Arc<Linked>, wait: bool) -> Option<vk::Pipeline> {
        let mut built = self.built.lock().unwrap();
        loop {
            match built.get(&key) {
                Some(Built::Ready(pipeline)) => return Some(*pipeline),
                Some(Built::Failed) => return None,
                Some(Built::Coming) if wait => built = self.changed.wait(built).unwrap(),
                Some(Built::Coming) => return None,
                None => {
                    built.insert(key, Built::Coming);
                    if wait {
                        drop(built);
                        self.build(key, linked);
                        built = self.built.lock().unwrap();
                    } else {
                        if let Some(jobs) = &*self.jobs.lock().unwrap() {
                            let _ = jobs.send((key, linked.clone()));
                        }
                        return None;
                    }
                }
            }
        }
    }

    fn create(&self, key: &Key, linked: &Linked) -> Result<vk::Pipeline, vk::Result> {
        use vk::DynamicState as D;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(linked.modules[0]).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(linked.modules[1]).name(c"main"),
        ];
        let used = |slot: u32| linked.meta.inputs & 1 << slot != 0;
        let bindings: Vec<_> = (0..16).filter(|&slot| used(slot)).map(|slot| vk::VertexInputBindingDescription::default().binding(slot)).collect();
        let attributes: Vec<_> = (0..16).filter(|&slot| used(slot)).map(|slot| vk::VertexInputAttributeDescription::default().location(slot).binding(slot).format(vk::Format::from_raw(key.formats[slot as usize]))).collect();
        let input = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&bindings).vertex_attribute_descriptions(&attributes);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default();
        let mut attachment = vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::from_raw(key.color_mask as u32));
        if let Some([equation_rgb, equation_alpha, src_rgb, dst_rgb, src_alpha, dst_alpha]) = key.blend {
            attachment = attachment
                .blend_enable(true)
                .color_blend_op(vk::BlendOp::from_raw(equation_rgb as i32))
                .alpha_blend_op(vk::BlendOp::from_raw(equation_alpha as i32))
                .src_color_blend_factor(vk::BlendFactor::from_raw(src_rgb as i32))
                .dst_color_blend_factor(vk::BlendFactor::from_raw(dst_rgb as i32))
                .src_alpha_blend_factor(vk::BlendFactor::from_raw(src_alpha as i32))
                .dst_alpha_blend_factor(vk::BlendFactor::from_raw(dst_alpha as i32));
        }
        let attachments = [attachment];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(if key.color { &attachments[..] } else { &[] });
        let dynamic = [
            D::VIEWPORT,
            D::SCISSOR,
            D::BLEND_CONSTANTS,
            D::CULL_MODE,
            D::FRONT_FACE,
            D::DEPTH_TEST_ENABLE,
            D::DEPTH_WRITE_ENABLE,
            D::DEPTH_COMPARE_OP,
            D::STENCIL_TEST_ENABLE,
            D::STENCIL_OP,
            D::STENCIL_COMPARE_MASK,
            D::STENCIL_WRITE_MASK,
            D::STENCIL_REFERENCE,
            D::VERTEX_INPUT_BINDING_STRIDE,
        ];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(if bindings.is_empty() { &dynamic[..dynamic.len() - 1] } else { &dynamic });
        let color = [vk::Format::R8G8B8A8_UNORM];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(if key.color { &color[..] } else { &[] });
        if key.depth {
            rendering = rendering.depth_attachment_format(self.depth_format).stencil_attachment_format(self.depth_format);
        }
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewports)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .push_next(&mut rendering);
        let info = if self.dump.is_some() { info.flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR) } else { info };
        // SAFETY: the modules and layout are live, the cache takes several
        // threads at once
        let pipeline = unsafe { self.device.device.create_graphics_pipelines(self.cache, &[info], None) }.map(|pipelines| pipelines[0]).map_err(|(_, error)| error)?;
        if self.dump.is_some() {
            self.tell(key.program, pipeline);
        }
        Ok(pipeline)
    }

    /// the compiler's statistics of a program's stages, logged once.
    fn tell(&self, program: u32, pipeline: vk::Pipeline) {
        static TOLD: Mutex<std::collections::BTreeSet<u32>> = Mutex::new(std::collections::BTreeSet::new());
        if !TOLD.lock().unwrap().insert(program) {
            return;
        }
        let executables = ash::khr::pipeline_executable_properties::Device::new(&self.device.instance, &self.device.device);
        // SAFETY: the pipeline is live and was made to be asked
        unsafe {
            let Ok(stages) = executables.get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipeline)) else { return };
            for (index, stage) in stages.iter().enumerate() {
                let asked = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(index as u32);
                let Ok(statistics) = executables.get_pipeline_executable_statistics(&asked) else { continue };
                let told: Vec<String> = statistics
                    .iter()
                    .map(|one| {
                        let value = match one.format {
                            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => (one.value.b32 != 0).to_string(),
                            vk::PipelineExecutableStatisticFormatKHR::INT64 => one.value.i64.to_string(),
                            vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => format!("{:.3}", one.value.f64),
                            _ => one.value.u64.to_string(),
                        };
                        format!("{}={value}", one.name_as_c_str().map_or_else(|_| "?".into(), |name| name.to_string_lossy()))
                    })
                    .collect();
                let name = stage.name_as_c_str().map_or_else(|_| "?".into(), |name| name.to_string_lossy());
                log::info!("shader stats: program {program} {name}: {}", told.join(", "));
            }
        }
    }

    /// the driver's compiled pipelines, for the next start.
    pub fn save_cache(&self) {
        let Some(path) = &self.cache_path else { return };
        // SAFETY: the cache is live
        if let Ok(data) = unsafe { self.device.device.get_pipeline_cache_data(self.cache) } {
            let _ = std::fs::write(path, data);
        }
    }
}
