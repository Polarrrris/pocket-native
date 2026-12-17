//! the host renderer behind the rasterizer: OpenGL ES, or the same renderer on
//! Vulkan with OpenGL ES only putting its pictures on the panel. ZAKURO_VKES=1
//! picks Vulkan, and a device that cannot run it falls back to OpenGL ES.

use super::host::{Draw, Geometry, Transfer};
use super::{gles, vkes, DrawnTexture};
use crate::format::ColorFormat;
use crate::shader::glsl::SEMANTICS;
use crate::{GpuMemory, PanelImage, Picture, ScreenRef};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

const _: () = assert!(SEMANTICS == 24);

pub(crate) enum Backend {
    Gles(gles::Gles),
    /// the GLES renderer itself on Vulkan, ZAKURO_VKES=1
    Vkes(Box<Vkes>),
}

pub(crate) struct Vkes {
    renderer: vkes::Gles,
    /// shows the screens, from the pictures read back
    panel: gles::Gles,
    name: String,
    since: std::time::Instant,
}

impl Vkes {
    fn report(&mut self) {
        let seconds = self.since.elapsed().as_secs_f32();
        if seconds < 5.0 {
            return;
        }
        self.since = std::time::Instant::now();
        let (passes, skipped, [built, millis], waited) = self.renderer.counted();
        log::info!("vkes in {seconds:.1} s: {passes} render passes, {skipped} draws left out for a pipeline, {built} pipelines built in {millis} ms, {:.2} s waiting for the GPU", waited.as_secs_f32());
        let odd = vkes::ODD.each_ref().map(|count| count.swap(0, Ordering::Relaxed));
        if odd != [0; 3] {
            log::info!("vkes odd screens: {} shown shrunk, {} not shown, {} left to memory", odd[0], odd[1], odd[2]);
        }
        for line in vkes::moved_report() {
            log::info!("vkes moved {line}");
        }
    }
}

/// calls the method the same way on either renderer.
macro_rules! both {
    ($self:ident, $why:literal, $hardware:ident => $call:expr) => {
        match $self {
            Backend::Gles($hardware) => $call,
            Backend::Vkes(vk) => {
                let $hardware = &mut vk.renderer;
                $call
            }
        }
    };
}

impl Backend {
    pub(crate) fn new() -> Result<Backend, String> {
        if std::env::var_os("ZAKURO_VKES").is_some_and(|value| value != "0") {
            // the panel first: Arm's Vulkan opens the card as it starts, and the
            // first to open it holds the panel
            match gles::Gles::panel_only().and_then(|panel| Ok((vkes::Gles::new()?, panel))) {
                Ok((renderer, panel)) => {
                    let name = format!("the GLES renderer on {}", renderer.name());
                    return Ok(Backend::Vkes(Box::new(Vkes { renderer, panel, name, since: std::time::Instant::now() })));
                }
                Err(error) => log::error!("no GLES renderer on Vulkan, {error}"),
            }
        }
        gles::Gles::new().map(Backend::Gles)
    }

    pub(crate) fn name(&self) -> &str {
        match self {
            Backend::Gles(hardware) => hardware.name(),
            Backend::Vkes(vk) => &vk.name,
        }
    }

    pub(crate) fn shades(&self) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.shades(),
            Backend::Vkes(vk) => vk.renderer.shades(),
        }
    }

    pub(crate) fn fetches(&self) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.fetches(),
            Backend::Vkes(vk) => vk.renderer.fetches(),
        }
    }

    /// whether textures may come packed rather than decoded.
    pub(crate) fn packs(&self) -> bool {
        true
    }

    pub(crate) fn scale(&self) -> u32 {
        match self {
            Backend::Gles(hardware) => hardware.scale(),
            Backend::Vkes(vk) => vk.renderer.scale(),
        }
    }

    pub(crate) fn set_scale(&mut self, scale: f32) -> f32 {
        match self {
            Backend::Gles(hardware) => hardware.set_scale(scale),
            Backend::Vkes(vk) => vk.renderer.set_scale(scale),
        }
    }

    pub(crate) fn holds(&self, texture: &DrawnTexture) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.holds(texture),
            Backend::Vkes(vk) => vk.renderer.holds(texture),
        }
    }

    pub(crate) fn texture_copy<M: GpuMemory>(&mut self, memory: &mut M, input: u32, output: u32, size: u32, input_line: (u32, u32), output_line: (u32, u32)) -> Result<bool, String> {
        match self {
            Backend::Gles(hardware) => hardware.texture_copy(memory, input, output, size, input_line, output_line),
            Backend::Vkes(vk) => vk.renderer.texture_copy(memory, input, output, size, input_line, output_line),
        }
    }

    pub(crate) fn display_transfer<M: GpuMemory>(&mut self, memory: &mut M, t: &Transfer) -> Result<bool, String> {
        tally(|tally| {
            tally.transfers += 1;
            let (draws, triangles) = std::mem::take(&mut tally.since_transfer);
            let into = tally.outputs.entry((t.output, t.input)).or_default();
            into.0 += 1;
            into.1 += draws;
            into.2 += triangles;
        });
        match self {
            Backend::Gles(hardware) => hardware.display_transfer(memory, t),
            Backend::Vkes(vk) => vk.renderer.display_transfer(memory, t),
        }
    }

    pub(crate) fn draw<M: GpuMemory>(&mut self, memory: &mut M, draw: &Draw) -> Result<(), String> {
        let drawn = self.draw_on(memory, draw);
        if drawn.is_ok() {
            tally(|tally| {
                let triangles = match draw.geometry {
                    Geometry::Triangles(triangles) => triangles.len(),
                    Geometry::Shaded(shading) => shading.indices.len() / 3,
                };
                let [left, bottom, right, top] = draw.scissor;
                let area = (right.min(draw.width as i32) - left.max(0)).max(0) as u64 * (top.min(draw.height as i32) - bottom.max(0)).max(0) as u64;
                let into = tally.targets.entry((draw.target, draw.width, draw.height)).or_default();
                into.0 += 1;
                into.1 += triangles as u64;
                into.2 += area;
                tally.since_transfer.0 += 1;
                tally.since_transfer.1 += triangles as u64;
            });
        }
        drawn
    }

    fn draw_on<M: GpuMemory>(&mut self, memory: &mut M, draw: &Draw) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.draw(memory, draw),
            Backend::Vkes(vk) => vk.renderer.draw(memory, draw),
        }
    }

    pub(crate) fn screen(&mut self, addr: u32, size: (u32, u32), stride: u32, format: ColorFormat, guest: &[u8]) -> Option<ScreenRef> {
        both!(self, "screen", hardware => hardware.screen(addr, size, stride, format, guest))
    }

    pub(crate) fn picture(&mut self, screen: ScreenRef) -> Result<Option<Picture>, String> {
        both!(self, "picture", hardware => hardware.picture(screen))
    }

    pub(crate) fn filled(&mut self, addr: u32, bytes: &[u8]) -> Result<(), String> {
        both!(self, "fill", hardware => hardware.filled(addr, bytes))
    }

    pub(crate) fn fill_only(&mut self, addr: u32, len: u32, pattern: &[u8]) -> Result<bool, String> {
        match self {
            Backend::Gles(hardware) => hardware.fill_only(addr, len, pattern),
            Backend::Vkes(vk) => vk.renderer.fill_only(addr, len, pattern),
        }
    }

    pub(crate) fn prepare_read<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32, texture: Option<&DrawnTexture>) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.prepare_read(memory, addr, len, texture),
            Backend::Vkes(vk) => vk.renderer.prepare_read(memory, addr, len, texture),
        }
    }

    pub(crate) fn before_fill<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32, width: u32) -> Result<(), String> {
        both!(self, "fill", hardware => hardware.before_fill(memory, addr, len, width))
    }

    pub(crate) fn before_overwrite<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.before_overwrite(memory, addr, len),
            Backend::Vkes(vk) => vk.renderer.before_overwrite(memory, addr, len),
        }
    }

    pub(crate) fn flush<M: GpuMemory>(&mut self, memory: &mut M) -> Result<(), String> {
        both!(self, "flush", hardware => hardware.flush(memory))
    }

    pub(crate) fn sync<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        both!(self, "sync", hardware => hardware.sync(memory, addr, len))
    }

    /// stereo twins, which only the OpenGL ES renderer draws.
    pub(crate) fn can_mirror(&self, first: [(u32, u32); 2], other: [(u32, u32); 2]) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.can_mirror(first, other),
            Backend::Vkes(vk) => vk.renderer.can_mirror(first, other),
        }
    }

    pub(crate) fn mirror(&mut self, first: [(u32, u32); 2], other: [(u32, u32); 2]) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.mirror(first, other),
            Backend::Vkes(vk) => vk.renderer.mirror(first, other),
        }
    }

    pub(crate) fn flush_draws(&self) {
        match self {
            Backend::Gles(hardware) => hardware.flush_draws(),
            Backend::Vkes(vk) => vk.renderer.flush_draws(),
        }
    }

    pub(crate) fn present(&mut self, mut shown: [Option<(PanelImage, [i32; 4])>; 2], cursor: Option<(i32, i32)>, overlays: Vec<Arc<crate::Overlay>>, smooth: bool, interpolate: bool, frames: u32) {
        tally(Tally::presented);
        match self {
            Backend::Gles(hardware) => hardware.present(shown, cursor, overlays, smooth, interpolate, frames),
            Backend::Vkes(vk) => {
                for item in shown.iter_mut() {
                    let Some((image, _)) = item else { continue };
                    let PanelImage::Gpu(now) = *image else { continue };
                    match vk.renderer.shown(now) {
                        Ok(Some((pixels, width, height))) => *image = PanelImage::Pixels(Arc::unwrap_or_clone(pixels), width, height),
                        Ok(None) => {
                            vkes::ODD[1].fetch_add(1, Ordering::Relaxed);
                            *item = None;
                        }
                        Err(error) => {
                            log::error!("the GPU could not show a screen, {error}");
                            *item = None;
                        }
                    }
                }
                vk.renderer.frame();
                vk.report();
                vk.panel.present(shown, cursor, overlays, smooth, false, frames);
            }
        }
    }

    pub(crate) fn stop(&mut self) {
        match self {
            Backend::Gles(hardware) => hardware.stop(),
            Backend::Vkes(vk) => {
                vk.renderer.stop();
                vk.panel.stop();
            }
        }
    }
}

/// what either renderer was asked to draw, to set one against the other.
#[derive(Default)]
struct Tally {
    since: Option<std::time::Instant>,
    presents: u32,
    transfers: u32,
    /// by colour buffer and size: draws, triangles and scissored pixels
    targets: std::collections::HashMap<(u32, u32, u32), (u32, u64, u64)>,
    since_transfer: (u64, u64),
    /// by output and input of a transfer: times, and the draws and triangles
    /// before each
    outputs: std::collections::HashMap<(u32, u32), (u32, u64, u64)>,
}

impl Tally {
    fn presented(&mut self) {
        self.presents += 1;
        let since = *self.since.get_or_insert_with(std::time::Instant::now);
        if since.elapsed().as_secs_f32() < 5.0 {
            return;
        }
        let mut targets: Vec<_> = self.targets.drain().collect();
        targets.sort_by_key(|&(_, (draws, ..))| std::cmp::Reverse(draws));
        let sum = targets.iter().fold((0, 0, 0), |sum, &(_, t)| (sum.0 + t.0, sum.1 + t.1, sum.2 + t.2));
        let each: Vec<String> = targets.iter().take(8).map(|&((addr, width, height), (draws, triangles, area))| format!("{addr:08X} {width}x{height}: {draws} draws {triangles} tris {:.1} Mpx", area as f64 / 1e6)).collect();
        log::info!(
            "asked in {:.1} s: {} presents, {} transfers, {} draws {} triangles {:.1} Mpx scissored; {}",
            since.elapsed().as_secs_f32(),
            self.presents,
            self.transfers,
            sum.0,
            sum.1,
            sum.2 as f64 / 1e6,
            each.join("; ")
        );
        let mut outputs: Vec<_> = self.outputs.drain().collect();
        outputs.sort_unstable();
        let outputs: Vec<String> = outputs.iter().map(|&((output, input), (times, draws, triangles))| format!("{input:08X}>{output:08X} x{times}: {} draws {} tris each", draws / times as u64, triangles / times as u64)).collect();
        let pictures = crate::PICTURES.each_ref().map(|count| count.swap(0, std::sync::atomic::Ordering::Relaxed));
        log::info!(
            "asked: pictures begun {} other {} top, left out {} as frames {} right eye {} bottom; of the top, {} stereo {} taken for the right eye {} with skipping given up; {}",
            pictures[0], pictures[1], pictures[2], pictures[3], pictures[4], pictures[5], pictures[6], pictures[7],
            outputs.join("; ")
        );
        *self = Tally { since: Some(std::time::Instant::now()), ..Default::default() };
    }
}

fn tally(count: impl FnOnce(&mut Tally)) {
    static TALLY: std::sync::LazyLock<std::sync::Mutex<Tally>> = std::sync::LazyLock::new(Default::default);
    if let Ok(mut tally) = TALLY.lock() {
        count(&mut tally);
    }
}
