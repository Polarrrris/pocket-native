//! the host renderer behind the rasterizer: OpenGL ES, or Vulkan with OpenGL ES
//! only putting its pictures on the panel. ZAKURO_VULKAN=1 picks Vulkan, and
//! a device that cannot run it falls back to OpenGL ES.

use super::host::{Draw, Geometry, Transfer};
use super::{gles, vulkan, DrawnTexture};
use crate::format::ColorFormat;
use crate::shader::glsl::SEMANTICS;
use crate::{GpuMemory, PanelImage, Picture, ScreenRef};
use std::sync::Arc;

const _: () = assert!(SEMANTICS == 24);

pub(crate) enum Backend {
    Gles(gles::Gles),
    Vulkan(Box<Vk>),
}

pub(crate) struct Vk {
    hardware: vulkan::Hardware,
    /// shows what Vulkan drew, read back.
    panel: gles::Gles,
    name: String,
    /// what each screen showed a presentation ago, which the GPU is done with,
    /// so showing it does not wait for the frame being drawn.
    before: [Option<ScreenRef>; 2],
}

/// calls the method the same way on either renderer.
macro_rules! both {
    ($self:ident, $hardware:ident => $call:expr) => {
        match $self {
            Backend::Gles($hardware) => $call,
            Backend::Vulkan(vk) => {
                let $hardware = &mut vk.hardware;
                $call
            }
        }
    };
}

fn vulkan() -> Result<Box<Vk>, String> {
    let device = vulkan::own_device()?;
    let hardware = vulkan::Hardware::with_device(Arc::new(device), false, vulkan::pipeline_cache(0))?;
    let panel = gles::Gles::new()?;
    let name = format!("Vulkan, {}", hardware.name());
    Ok(Box::new(Vk { hardware, panel, name, before: [None; 2] }))
}

impl Backend {
    pub(crate) fn new() -> Result<Backend, String> {
        if std::env::var_os("ZAKURO_VULKAN").is_some_and(|value| value != "0") {
            match vulkan() {
                Ok(vk) => return Ok(Backend::Vulkan(vk)),
                Err(error) => log::error!("no Vulkan renderer, {error}, using OpenGL ES"),
            }
        }
        gles::Gles::new().map(Backend::Gles)
    }

    pub(crate) fn is_vulkan(&self) -> bool {
        matches!(self, Backend::Vulkan(_))
    }

    pub(crate) fn name(&self) -> &str {
        match self {
            Backend::Gles(hardware) => hardware.name(),
            Backend::Vulkan(vk) => &vk.name,
        }
    }

    pub(crate) fn shades(&self) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.shades(),
            Backend::Vulkan(vk) => vk.hardware.shades(),
        }
    }

    pub(crate) fn fetches(&self) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.fetches(),
            Backend::Vulkan(_) => false,
        }
    }

    pub(crate) fn scale(&self) -> u32 {
        match self {
            Backend::Gles(hardware) => hardware.scale(),
            Backend::Vulkan(vk) => vk.hardware.scale(),
        }
    }

    pub(crate) fn set_scale(&mut self, scale: f32) -> f32 {
        match self {
            Backend::Gles(hardware) => hardware.set_scale(scale),
            Backend::Vulkan(vk) => vk.hardware.set_scale(scale.round().max(1.0) as u32) as f32,
        }
    }

    pub(crate) fn holds(&self, texture: &DrawnTexture) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.holds(texture),
            Backend::Vulkan(vk) => vk.hardware.holds(texture),
        }
    }

    pub(crate) fn texture_copy<M: GpuMemory>(&mut self, memory: &mut M, input: u32, output: u32, size: u32, input_line: (u32, u32), output_line: (u32, u32)) -> Result<bool, String> {
        match self {
            Backend::Gles(hardware) => hardware.texture_copy(memory, input, output, size, input_line, output_line),
            Backend::Vulkan(vk) => vk.hardware.texture_copy(memory, &vulkan::TileCopy { input, output, size, input_line, output_line }),
        }
    }

    pub(crate) fn display_transfer<M: GpuMemory>(&mut self, memory: &mut M, t: &Transfer) -> Result<bool, String> {
        match self {
            Backend::Gles(hardware) => hardware.display_transfer(memory, t),
            Backend::Vulkan(vk) => vk.hardware.display_transfer(
                memory,
                &vulkan::Transfer {
                    input: t.input,
                    output: t.output,
                    input_width: t.input_width,
                    output_width: t.output_width,
                    output_height: t.output_height,
                    copy: t.copy,
                    scale: t.scale,
                    flip: t.flip,
                    input_linear: t.input_linear,
                    output_tiled: t.output_tiled,
                    input_format: t.input_format,
                    output_format: t.output_format,
                },
            ),
        }
    }

    pub(crate) fn draw<M: GpuMemory>(&mut self, memory: &mut M, draw: &Draw) -> Result<(), String> {
        let vk = match self {
            Backend::Gles(hardware) => return hardware.draw(memory, draw),
            Backend::Vulkan(vk) => vk,
        };
        let shading;
        let in_order: Vec<u32>;
        let geometry = match draw.geometry {
            Geometry::Triangles(triangles) => {
                let vertices = triangles.as_flattened();
                in_order = (0..vertices.len() as u32).collect();
                vulkan::Geometry::Placed { vertices, indices: &in_order }
            }
            Geometry::Shaded(from) => {
                shading = vulkan::Shading {
                    unit: from.unit,
                    inputs: vulkan::Inputs::Decoded(from.inputs),
                    primitives: vulkan::Primitives::Triangles(from.indices),
                    semantics: from.semantics,
                    viewport: from.viewport,
                    cull: from.cull,
                };
                vulkan::Geometry::Shaded(&shading)
            }
        };
        vk.hardware.draw(
            memory,
            &vulkan::Draw {
                registers: draw.registers,
                target: draw.target,
                format: draw.format,
                width: draw.width,
                height: draw.height,
                scissor: draw.scissor,
                depth: draw.depth,
                depth_map: draw.depth_map,
                geometry,
                textures: draw.textures,
                lighting: draw.lighting,
                tables: draw.tables,
                proctex: draw.proctex,
                proctex_tables: draw.proctex_tables,
                fog: draw.fog,
                fog_table: draw.fog_table,
            },
        )
    }

    pub(crate) fn screen(&mut self, addr: u32, size: (u32, u32), stride: u32, format: ColorFormat, guest: &[u8]) -> Option<ScreenRef> {
        both!(self, hardware => hardware.screen(addr, size, stride, format, guest))
    }

    pub(crate) fn picture(&mut self, screen: ScreenRef) -> Result<Option<Picture>, String> {
        both!(self, hardware => hardware.picture(screen))
    }

    pub(crate) fn filled(&mut self, addr: u32, bytes: &[u8]) -> Result<(), String> {
        both!(self, hardware => hardware.filled(addr, bytes))
    }

    pub(crate) fn fill_only(&mut self, addr: u32, len: u32, pattern: &[u8]) -> Result<bool, String> {
        match self {
            Backend::Gles(hardware) => hardware.fill_only(addr, len, pattern),
            Backend::Vulkan(_) => Ok(false),
        }
    }

    pub(crate) fn prepare_read<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32, texture: Option<&DrawnTexture>) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.prepare_read(memory, addr, len, texture),
            Backend::Vulkan(vk) => vk.hardware.prepare_read(memory, addr, len),
        }
    }

    pub(crate) fn before_fill<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32, width: u32) -> Result<(), String> {
        both!(self, hardware => hardware.before_fill(memory, addr, len, width))
    }

    pub(crate) fn before_overwrite<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.before_overwrite(memory, addr, len),
            Backend::Vulkan(vk) => vk.hardware.sync(memory, addr, len),
        }
    }

    pub(crate) fn flush<M: GpuMemory>(&mut self, memory: &mut M) -> Result<(), String> {
        both!(self, hardware => hardware.flush(memory))
    }

    pub(crate) fn sync<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        both!(self, hardware => hardware.sync(memory, addr, len))
    }

    /// stereo twins, which only the OpenGL ES renderer draws.
    pub(crate) fn can_mirror(&self, first: [(u32, u32); 2], other: [(u32, u32); 2]) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.can_mirror(first, other),
            Backend::Vulkan(_) => false,
        }
    }

    pub(crate) fn mirror(&mut self, first: [(u32, u32); 2], other: [(u32, u32); 2]) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.mirror(first, other),
            Backend::Vulkan(_) => Ok(()),
        }
    }

    pub(crate) fn flush_draws(&self) {
        if let Backend::Gles(hardware) = self {
            hardware.flush_draws();
        }
    }

    pub(crate) fn present(&mut self, mut shown: [Option<(PanelImage, [i32; 4])>; 2], cursor: Option<(i32, i32)>, overlays: Vec<Arc<crate::Overlay>>, smooth: bool, interpolate: bool, frames: u32) {
        let vk = match self {
            Backend::Gles(hardware) => return hardware.present(shown, cursor, overlays, smooth, interpolate, frames),
            Backend::Vulkan(vk) => vk,
        };
        let scale = vk.hardware.scale();
        for (index, item) in shown.iter_mut().enumerate() {
            let Some((image, _)) = item else { continue };
            let PanelImage::Gpu(now) = *image else {
                vk.before[index] = None;
                continue;
            };
            let before = vk.before[index].replace(now).unwrap_or(now);
            let mut take = |screen: ScreenRef| match vk.hardware.picture(screen) {
                Ok(picture) => picture.map(|(pixels, _)| (pixels, screen)),
                Err(error) => {
                    log::error!("the GPU could not show a screen, {error}");
                    None
                }
            };
            match take(before).or_else(|| take(now)) {
                Some((pixels, screen)) => *image = PanelImage::Pixels(Arc::unwrap_or_clone(pixels), screen.rows.1 * scale, screen.columns * scale),
                None => *item = None,
            }
        }
        vk.panel.present(shown, cursor, overlays, smooth, false, frames);
    }

    pub(crate) fn stop(&mut self) {
        match self {
            Backend::Gles(hardware) => hardware.stop(),
            Backend::Vulkan(vk) => vk.panel.stop(),
        }
    }
}
