//! descriptor sets for GPUs without VK_KHR_push_descriptor, the R36S's
//! Mali-G31 among them: a fresh set for every change, out of pools kept for
//! each command buffer and reset with it.

use ash::vk;
use std::collections::HashMap;

/// sets one pool holds.
const SETS: u32 = 512;

#[derive(Default)]
pub(super) struct Sets {
    /// the set layout behind each pipeline layout.
    layouts: HashMap<vk::PipelineLayout, vk::DescriptorSetLayout>,
    /// each command buffer's pools, and which of them sets come from now.
    pools: HashMap<vk::CommandBuffer, (Vec<vk::DescriptorPool>, usize)>,
}

impl Sets {
    pub(super) fn register(&mut self, layout: vk::PipelineLayout, set_layout: vk::DescriptorSetLayout) {
        self.layouts.insert(layout, set_layout);
    }

    /// binds a new set holding the writes, which have to name every binding
    /// the pipeline reads.
    pub(super) fn bind(
        &mut self,
        device: &ash::Device,
        commands: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        writes: &[vk::WriteDescriptorSet],
    ) -> Result<(), vk::Result> {
        let set = self.make(device, commands, layout, writes)?;
        // safe bc the set was just made for this layout
        unsafe { device.cmd_bind_descriptor_sets(commands, point, layout, 0, &[set], &[]) };
        Ok(())
    }

    /// a new set holding the writes, for binding in the command buffer till it's reset
    pub(super) fn make(
        &mut self,
        device: &ash::Device,
        commands: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        writes: &[vk::WriteDescriptorSet],
    ) -> Result<vk::DescriptorSet, vk::Result> {
        let set_layouts = [*self.layouts.get(&layout).ok_or(vk::Result::ERROR_UNKNOWN)?];
        let (pools, current) = self.pools.entry(commands).or_default();
        let set = loop {
            if *current == pools.len() {
                pools.push(new_pool(device)?);
            }
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pools[*current]).set_layouts(&set_layouts);
            // safe bc the pool and layout are this device's and live
            match unsafe { device.allocate_descriptor_sets(&info) } {
                Ok(sets) => break sets[0],
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => *current += 1,
                Err(error) => return Err(error),
            }
        };
        let mut writes = writes.to_vec();
        for write in &mut writes {
            write.dst_set = set;
            write.descriptor_count = 1;
        }
        // safe bc the set is new, so nothing the GPU runs uses it
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    pub(super) fn reset(&mut self, device: &ash::Device, commands: vk::CommandBuffer) {
        if let Some((pools, current)) = self.pools.get_mut(&commands) {
            for &pool in pools.iter() {
                // safe bc the batch using the sets was waited for
                let _ = unsafe { device.reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty()) };
            }
            *current = 0;
        }
    }

    pub(super) fn destroy(&mut self, device: &ash::Device) {
        for (_, (pools, _)) in self.pools.drain() {
            for pool in pools {
                // safe bc the device is idle when the renderer goes
                unsafe { device.destroy_descriptor_pool(pool, None) };
            }
        }
    }
}

fn new_pool(device: &ash::Device) -> Result<vk::DescriptorPool, vk::Result> {
    let size = |ty, count| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(count * SETS);
    let sizes = [
        size(vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 6),
        size(vk::DescriptorType::UNIFORM_BUFFER, 1),
        size(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, 1),
        size(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, 4),
        size(vk::DescriptorType::STORAGE_BUFFER, 5),
        size(vk::DescriptorType::STORAGE_IMAGE, 2),
        size(vk::DescriptorType::SAMPLED_IMAGE, 1),
    ];
    let info = vk::DescriptorPoolCreateInfo::default().max_sets(SETS).pool_sizes(&sizes);
    // safe bc it's a plain create call
    unsafe { device.create_descriptor_pool(&info, None) }
}
