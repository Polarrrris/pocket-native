//! one Vulkan device for the renderer and presenter when they'd pick the same GPU,
//! so the screens the renderer draws get shown straight from its images instead of copied out to the host and back
//! up

use ash::vk;

/// a device, the instance it came from and its one queue, gone once the last of the renderer and presenter lets go of it
/// both record and submit on the window's thread, so the queue needs no lock
pub struct SharedDevice {
    pub(crate) _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) physical: vk::PhysicalDevice,
    pub(crate) family: u32,
    pub(crate) device: ash::Device,
    pub(crate) queue: vk::Queue,
    /// does the device do logic ops, and count pipeline statistics
    pub(crate) logic_ops: bool,
    pub(crate) statistics: bool,
    /// the blend state draws set as they go
    pub(crate) dynamic: Dynamic,
}

impl SharedDevice {
    /// a device on the GPU the renderer would pick, w/ no presenter, to time showing the screens straight from the GPU w/o a window
    pub fn new() -> Result<SharedDevice, String> {
        own_device()
    }
}

impl std::fmt::Debug for SharedDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedDevice").field("family", &self.family).finish_non_exhaustive()
    }
}

impl Drop for SharedDevice {
    fn drop(&mut self) {
        // safe bc whoever made something from the device destroyed it b4 letting go, the instance's surface went w/ the presenter
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// the device and the choice of GPU, kept from the Vulkan renderer that came first

const DEPTH_FORMAT: vk::Format = vk::Format::D24_UNORM_S8_UINT;
/// the depth format on GPUs that can't draw into DEPTH_FORMAT (AMD's and Apple's),
/// its floats standing for the console's 24 bits
pub(crate) const FLOAT_DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;

/// the state draws set as they go instead of their pipelines holding it, when the device can,
/// so draws differing only in it share a pipeline
/// the generic pipelines are then few enough to make them all at the start,
/// instead of each on the draw that first needs it, which stalled the game for as long as the driver took,
/// up to a third of a second
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Dynamic {
    /// blending on or off, its equation, and the color write mask
    pub(crate) blend: bool,
    /// the logic op on or off, and which
    pub(crate) logic_op: bool,
}

fn vk_error(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |error| format!("could not {what}, {error}")
}

/// can the renderer draw on a GPU, Vulkan 1.3, push descriptors, depth clamping and a depth format, see depth_format
fn renders_on(instance: &ash::Instance, device: vk::PhysicalDevice) -> bool {
    // safe bc these are queries on a GPU of the instance
    let (properties, features, extensions) = unsafe {
        (
            instance.get_physical_device_properties(device),
            instance.get_physical_device_features(device),
            instance.enumerate_device_extension_properties(device).unwrap_or_default(),
        )
    };
    let _ = (features, extensions);
    log::info!("Vulkan {}.{} on the GPU", vk::api_version_major(properties.api_version), vk::api_version_minor(properties.api_version));
    properties.api_version >= vk::API_VERSION_1_3 && depth_format(instance, device).is_some()
}

/// the format a GPU draws depth buffers into, DEPTH_FORMAT (the console's 24 bits) or where it can't, FLOAT_DEPTH_FORMAT
/// Vulkan makes every GPU do one of the two, AMD's and Apple's only the floats
/// ZAKURO_FLOAT_DEPTH set has the floats wherever the GPU does them, to tell the two apart
pub(crate) fn depth_format(instance: &ash::Instance, device: vk::PhysicalDevice) -> Option<vk::Format> {
    let draws_into = |format| {
        // safe bc it's a query on a GPU of the instance
        let features = unsafe { instance.get_physical_device_format_properties(device, format) }.optimal_tiling_features;
        features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
    };
    let mut formats = [DEPTH_FORMAT, FLOAT_DEPTH_FORMAT];
    if std::env::var_os("ZAKURO_FLOAT_DEPTH").is_some() {
        formats.reverse();
    }
    formats.into_iter().find(|&format| draws_into(format))
}

/// can the renderer draw on a GPU thru a family of its queues, which has to do compute too, for display transfers
pub(crate) fn can_render(instance: &ash::Instance, device: vk::PhysicalDevice, family: u32) -> bool {
    // safe for the same reason
    let families = unsafe { instance.get_physical_device_queue_family_properties(device) };
    let both = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
    families.get(family as usize).is_some_and(|f| f.queue_flags.contains(both)) && renders_on(instance, device)
}

/// a device the renderer draws w/, on a GPU can_render or pick chose, w/ the extensions given besides its own
/// it owns the instance from then on and destroys it when it goes, the instance stays the caller's when it fails
pub(crate) fn render_device(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    family: u32,
    extra: &[*const std::ffi::c_char],
) -> Result<SharedDevice, String> {
    let priorities = [1.0];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
    let mut extensions: Vec<*const std::ffi::c_char> = Vec::new();
    extensions.extend_from_slice(extra);
    extensions.extend(crate::instance::portability_subset(instance, physical).map(std::ffi::CStr::as_ptr));
    // safe bc the physical device came from this instance
    let supported = unsafe { instance.get_physical_device_features(physical) };
    let logic_ops = supported.logic_op == vk::TRUE;
    let dynamic = dynamic_state(instance, physical, logic_ops);
    if dynamic.blend {
        extensions.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
    }
    if dynamic.logic_op {
        extensions.push(ash::ext::extended_dynamic_state2::NAME.as_ptr());
    }
    let mut blend_state = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
        .extended_dynamic_state3_color_blend_enable(true)
        .extended_dynamic_state3_color_blend_equation(true)
        .extended_dynamic_state3_color_write_mask(true)
        .extended_dynamic_state3_logic_op_enable(dynamic.logic_op);
    let mut logic_op_state = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default().extended_dynamic_state2_logic_op(true);
    let dumping = shader_dump(instance, physical).is_some();
    if dumping {
        extensions.push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
    }
    let mut executables = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
    // what the GPU shades counted along w/ its times
    let statistics = std::env::var_os("ZAKURO_GPU_TIMES").is_some() && supported.pipeline_statistics_query == vk::TRUE;
    let features = vk::PhysicalDeviceFeatures::default()
        .texture_compression_etc2(supported.texture_compression_etc2 == vk::TRUE)
        .logic_op(logic_ops)
        .pipeline_statistics_query(statistics);
    // the cache control, to make a pipeline only when the disk cache has it, every Vulkan 1.3 device does
    let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true)
        .pipeline_creation_cache_control(true);
    // every Vulkan 1.2 device resets queries from the CPU
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default().host_query_reset(true);
    let mut info = vk::DeviceCreateInfo::default()
        .push_next(&mut features12)
        .queue_create_infos(&queues)
        .enabled_extension_names(&extensions)
        .enabled_features(&features)
        .push_next(&mut features13);
    if dynamic.blend {
        info = info.push_next(&mut blend_state);
    }
    if dynamic.logic_op {
        info = info.push_next(&mut logic_op_state);
    }
    if dumping {
        info = info.push_next(&mut executables);
    }
    // safe bc the caller checked the device has all of this
    let device = unsafe { instance.create_device(physical, &info, None) }.map_err(vk_error("create a device"))?;
    // safe bc it's a queue the device was made w/
    let queue = unsafe { device.get_device_queue(family, 0) };
    let (_entry, instance) = (entry.clone(), instance.clone());
    Ok(SharedDevice { _entry, instance, physical, family, device, queue, logic_ops, statistics, dynamic })
}

/// where ZAKURO_SHADER_DUMP asks the programs to be written, their compiler's
/// statistics logged along, if the driver tells them.
pub(crate) fn shader_dump(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Option<std::path::PathBuf> {
    let to = std::env::var_os("ZAKURO_SHADER_DUMP")?;
    // safe bc the physical device came from this instance
    let available = unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let told = available.iter().any(|extension| extension.extension_name_as_c_str() == Ok(ash::khr::pipeline_executable_properties::NAME));
    if !told {
        log::warn!("this driver tells no shader statistics");
    }
    told.then(|| to.into())
}

/// which of the blend state the device lets draws set as they go, none w/ ZAKURO_STATIC_BLEND set, to compare the two
fn dynamic_state(instance: &ash::Instance, physical: vk::PhysicalDevice, logic_ops: bool) -> Dynamic {
    if std::env::var_os("ZAKURO_STATIC_BLEND").is_some() {
        return Dynamic::default();
    }
    // safe bc the physical device came from this instance
    let available = unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let has = |name: &std::ffi::CStr| available.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
    let (three, two) = (has(ash::ext::extended_dynamic_state3::NAME), has(ash::ext::extended_dynamic_state2::NAME));
    let mut supported3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
    let mut supported2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
    {
        let mut features = vk::PhysicalDeviceFeatures2::default();
        if three {
            features = features.push_next(&mut supported3);
        }
        if two {
            features = features.push_next(&mut supported2);
        }
        // safe for the same reason, w/ a chain of structs that live as long
        unsafe { instance.get_physical_device_features2(physical, &mut features) };
    }
    let blend = three
        && supported3.extended_dynamic_state3_color_blend_enable == vk::TRUE
        && supported3.extended_dynamic_state3_color_blend_equation == vk::TRUE
        && supported3.extended_dynamic_state3_color_write_mask == vk::TRUE;
    let logic_op = blend
        && logic_ops
        && two
        && supported2.extended_dynamic_state2_logic_op == vk::TRUE
        && supported3.extended_dynamic_state3_logic_op_enable == vk::TRUE;
    Dynamic { blend, logic_op }
}

/// a device of the renderer's own, on the GPU pick chooses
pub(crate) fn own_device() -> Result<SharedDevice, String> {
    let entry = crate::instance::entry().map_err(|e| format!("no Vulkan loader, {e}"))?;
    let app = vk::ApplicationInfo::default().application_name(c"zakuro").api_version(vk::API_VERSION_1_3);
    let instance = crate::instance::new(&entry, &app, &[]).map_err(vk_error("create an instance"))?;
    let made = pick(&instance).and_then(|(physical, family)| render_device(&entry, &instance, physical, family, &[]));
    if made.is_err() {
        // safe bc nothing made from the instance is left
        unsafe { instance.destroy_instance(None) };
    }
    made
}

/// the device to draw w/ and its graphics queue family, a discrete GPU when there's one
fn pick(instance: &ash::Instance) -> Result<(vk::PhysicalDevice, u32), String> {
    // safe bc these are queries on an instance we own
    let devices = unsafe { instance.enumerate_physical_devices() }.map_err(vk_error("list the GPUs"))?;
    let mut best: Option<(u32, vk::PhysicalDevice, u32)> = None;
    for device in devices {
        // safe for the same reason
        let (properties, families) =
            unsafe { (instance.get_physical_device_properties(device), instance.get_physical_device_queue_family_properties(device)) };
        let Some(family) = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS)) else { continue };
        if !renders_on(instance, device) {
            continue;
        }
        let rank = match properties.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 0,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            _ => 2,
        };
        if best.is_none_or(|(best, ..)| rank < best) {
            best = Some((rank, device, family as u32));
        }
    }
    best.map(|(_, device, family)| (device, family))
        .ok_or_else(|| "no GPU with Vulkan 1.3 and a depth format".to_owned())
}
