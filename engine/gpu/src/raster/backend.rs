//! the host renderer behind the rasterizer: OpenGL ES, or Vulkan with OpenGL ES
//! only putting its pictures on the panel. ZAKURO_VULKAN=1 picks Vulkan, and
//! a device that cannot run it falls back to OpenGL ES.

use super::host::{Draw, Fetched, FetchedArray, Geometry, Input, Transfer};
use super::vk2::renderer as vk2;
use super::{gles, vkes, vulkan, DrawnTexture};
use crate::format::ColorFormat;
use crate::shader::glsl::SEMANTICS;
use crate::shader::INPUT_REGISTERS;
use crate::{GpuMemory, PanelImage, Picture, ScreenRef};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

const _: () = assert!(SEMANTICS == 24);

fn renderer_draw<'a>(draw: &Draw<'a>, geometry: vulkan::Geometry<'a>) -> vulkan::Draw<'a>
where
{
    vulkan::Draw {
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
    }
}

/// draws the raster sent to the CPU before they reached a renderer, under
/// Vulkan: immediate mode, arrays that could not be fetched, a geometry
/// shader, a buffer not made of whole tiles.
pub(crate) static SKIPPED: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
pub(crate) const IMMEDIATE: usize = 0;
pub(crate) const UNFETCHED: usize = 1;
pub(crate) const GEOMETRY: usize = 2;
pub(crate) const PARTIAL_TILES: usize = 3;

pub(crate) enum Backend {
    Gles(gles::Gles),
    Vulkan(Box<Vk>),
    /// the Vulkan renderer being rewritten after the GLES one, ZAKURO_VK2=1
    Vk2(Box<Vk2>),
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

pub(crate) struct Vk2 {
    renderer: vk2::Renderer,
    /// shows the screens, from guest memory
    panel: gles::Gles,
    name: String,
}

pub(crate) struct Vk {
    hardware: vulkan::Hardware,
    /// shows what Vulkan drew, read back.
    panel: gles::Gles,
    name: String,
    /// what each screen showed a presentation ago, which the GPU is done with,
    /// so showing it does not wait for the frame being drawn.
    before: [Option<ScreenRef>; 2],
    raw: vulkan::RawInputs,
    counts: Counts,
}

/// where the draws went since the last report.
#[derive(Default)]
struct Counts {
    /// vertices shaded on the GPU from the title's own arrays.
    gpu: u32,
    /// triangles the CPU shaded and placed.
    cpu: u32,
    /// sent back to the CPU: the program still translating, or one that
    /// cannot be, or the draw failed.
    pending: u32,
    untranslated: u32,
    failed: u32,
    last_error: String,
    since: Option<std::time::Instant>,
}

impl Counts {
    fn report(&mut self, hardware: &mut vulkan::Hardware) {
        let since = *self.since.get_or_insert_with(std::time::Instant::now);
        let seconds = since.elapsed().as_secs_f64();
        if seconds < 5.0 {
            return;
        }
        log::info!(
            "vulkan draws: {} shaded on the GPU ({} from the heap), {} placed by the CPU; sent back {} translating, {} untranslatable, {} failed {}",
            self.gpu, std::mem::take(&mut hardware.from_heap), self.cpu, self.pending, self.untranslated, self.failed, self.last_error
        );
        let [immediate, unfetched, geometry, partial] = [IMMEDIATE, UNFETCHED, GEOMETRY, PARTIAL_TILES].map(|which| SKIPPED[which].swap(0, Ordering::Relaxed));
        log::info!("vulkan draws kept off the GPU: {immediate} immediate mode, {unfetched} arrays not fetched, {geometry} geometry shader, {partial} partial tiles");
        let mut waited = std::mem::take(&mut hardware.waited);
        waited.sort_by_key(|&(_, total, _)| std::cmp::Reverse(total));
        let total: f64 = waited.iter().map(|(_, took, _)| took.as_secs_f64()).sum();
        let each: Vec<String> = waited.iter().map(|(why, took, times)| format!("{why} {:.0}% x{times}", took.as_secs_f64() / seconds * 100.0)).collect();
        log::info!("vulkan waits for the GPU: {:.0}% of the time: {}", total / seconds * 100.0, each.join(", "));
        log::info!("vulkan copied tiles between buffers {} times", std::mem::take(&mut hardware.adopted));
        let dropped = std::mem::take(&mut hardware.dropped);
        if dropped > 0 {
            log::info!("vulkan forgot {dropped} depth buffers instead of writing them back");
        }
        let half = std::mem::take(&mut hardware.half_sent_back);
        if half > 0 {
            log::info!("vulkan left {half} transfers or copies to the CPU over half size buffers");
        }
        let mut noted = std::mem::take(&mut hardware.noted);
        noted.sort_by_key(|&(_, times)| std::cmp::Reverse(times));
        for (note, times) in noted.iter().take(6) {
            log::info!("vulkan written back x{times}: {note}");
        }
        *self = Counts { since: Some(std::time::Instant::now()), ..Default::default() };
    }
}

/// guest memory with a draw's fetched arrays at addresses 0, 1 and so on,
/// which no title uses, so the renderer stages them like arrays it read.
struct Arrays<'a, M> {
    memory: &'a mut M,
    arrays: &'a [FetchedArray],
}

impl<M: GpuMemory> GpuMemory for Arrays<'_, M> {
    fn read(&mut self, addr: u32, out: &mut [u8]) {
        self.memory.read(addr, out)
    }
    fn write(&mut self, addr: u32, data: &[u8]) {
        self.memory.write(addr, data)
    }
    fn slice(&mut self, addr: u32, len: usize) -> Option<&[u8]> {
        match self.arrays.get(addr as usize) {
            Some(array) => array.bytes.get(..len),
            None => self.memory.slice(addr, len),
        }
    }
    fn slice_mut(&mut self, addr: u32, len: usize) -> Option<&mut [u8]> {
        self.memory.slice_mut(addr, len)
    }
    fn translate(&self, paddr: u32) -> u32 {
        self.memory.translate(paddr)
    }
    fn guard(&mut self, addr: u32, len: u32) {
        self.memory.guard(addr, len)
    }
    fn guard_writes(&mut self, addr: u32, len: u32) {
        self.memory.guard_writes(addr, len)
    }
    fn watch(&mut self, addr: u32, len: u32) -> Option<u64> {
        match self.arrays.get(addr as usize) {
            Some(_) => None,
            None => self.memory.watch(addr, len),
        }
    }
    fn unchanged(&mut self, addr: u32, len: u32, watch: u64) -> bool {
        self.memory.unchanged(addr, len, watch)
    }
}

/// the fetched arrays and attributes in the renderer's terms.
fn describe(fetched: &Fetched, raw: &mut vulkan::RawInputs) {
    raw.held.clear();
    raw.held.extend(fetched.arrays.iter().map(|array| (!array.changed).then(|| array.bytes.clone())));
    raw.arrays.clear();
    raw.arrays.extend(fetched.arrays.iter().enumerate().map(|(index, array)| (index as u32, array.bytes.len() as u32)));
    for (register, input) in fetched.inputs.iter().enumerate() {
        (raw.fields[register], raw.defaults[register]) = match *input {
            Input::Constant(value) => (None, value),
            Input::Array { array, offset, ty, count } => {
                let stride = fetched.arrays[array].stride;
                (Some(vulkan::RawField { array, stride, offset, ty, count }), [0.0, 0.0, 0.0, 1.0])
            }
        };
    }
}

/// calls the method the same way on either renderer.
macro_rules! both {
    ($self:ident, $why:literal, $hardware:ident => $call:expr) => {
        match $self {
            Backend::Gles($hardware) => $call,
            Backend::Vulkan(vk) => {
                vk.hardware.why = $why;
                let $hardware = &mut vk.hardware;
                $call
            }
            Backend::Vk2(vk) => {
                vk.renderer.why = $why;
                let $hardware = &mut vk.renderer;
                $call
            }
            Backend::Vkes(vk) => {
                let $hardware = &mut vk.renderer;
                $call
            }
        }
    };
}

fn rewritten() -> Result<Box<Vk2>, String> {
    let renderer = vk2::Renderer::new(Arc::new(vulkan::own_device()?))?;
    let panel = gles::Gles::panel_only()?;
    Ok(Box::new(Vk2 { renderer, panel, name: "Vulkan (rewrite)".to_owned() }))
}

fn vulkan() -> Result<Box<Vk>, String> {
    let device = vulkan::own_device()?;
    let hardware = vulkan::Hardware::with_device(Arc::new(device), false, vulkan::pipeline_cache(0))?;
    let panel = gles::Gles::new()?;
    let name = format!("Vulkan, {}", hardware.name());
    let raw = vulkan::RawInputs { arrays: Vec::new(), held: Vec::new(), fields: [None; INPUT_REGISTERS], defaults: [[0.0; 4]; INPUT_REGISTERS] };
    Ok(Box::new(Vk { hardware, panel, name, before: [None; 2], raw, counts: Counts::default() }))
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
        if std::env::var_os("ZAKURO_VK2").is_some_and(|value| value != "0") {
            match rewritten() {
                Ok(vk) => return Ok(Backend::Vk2(vk)),
                Err(error) => log::error!("no rewritten Vulkan renderer, {error}"),
            }
        }
        if std::env::var_os("ZAKURO_VULKAN").is_some_and(|value| value != "0") {
            match vulkan() {
                Ok(vk) => return Ok(Backend::Vulkan(vk)),
                Err(error) => log::error!("no Vulkan renderer, {error}, using OpenGL ES"),
            }
        }
        gles::Gles::new().map(Backend::Gles)
    }

    pub(crate) fn is_vulkan(&self) -> bool {
        matches!(self, Backend::Vulkan(_) | Backend::Vk2(_))
    }

    pub(crate) fn name(&self) -> &str {
        match self {
            Backend::Gles(hardware) => hardware.name(),
            Backend::Vulkan(vk) => &vk.name,
            Backend::Vk2(vk) => &vk.name,
            Backend::Vkes(vk) => &vk.name,
        }
    }

    pub(crate) fn shades(&self) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.shades(),
            // the draws it fetched arrays for
            Backend::Vulkan(_) | Backend::Vk2(_) => true,
            Backend::Vkes(vk) => vk.renderer.shades(),
        }
    }

    pub(crate) fn fetches(&self) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.fetches(),
            Backend::Vulkan(_) | Backend::Vk2(_) => true,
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
            Backend::Vulkan(vk) => vk.hardware.scale(),
            Backend::Vk2(_) => 1,
            Backend::Vkes(vk) => vk.renderer.scale(),
        }
    }

    pub(crate) fn set_scale(&mut self, scale: f32) -> f32 {
        match self {
            Backend::Gles(hardware) => hardware.set_scale(scale),
            Backend::Vulkan(vk) => vk.hardware.set_scale(scale.round().max(1.0) as u32) as f32,
            Backend::Vk2(_) => 1.0,
            Backend::Vkes(vk) => vk.renderer.set_scale(scale),
        }
    }

    pub(crate) fn holds(&self, texture: &DrawnTexture) -> bool {
        match self {
            Backend::Gles(hardware) => hardware.holds(texture),
            Backend::Vulkan(vk) => vk.hardware.holds(texture),
            Backend::Vk2(vk) => vk.renderer.holds(texture),
            Backend::Vkes(vk) => vk.renderer.holds(texture),
        }
    }

    pub(crate) fn texture_copy<M: GpuMemory>(&mut self, memory: &mut M, input: u32, output: u32, size: u32, input_line: (u32, u32), output_line: (u32, u32)) -> Result<bool, String> {
        match self {
            Backend::Gles(hardware) => hardware.texture_copy(memory, input, output, size, input_line, output_line),
            Backend::Vkes(vk) => vk.renderer.texture_copy(memory, input, output, size, input_line, output_line),
            Backend::Vulkan(vk) => { vk.hardware.why = "texture copy"; &mut vk.hardware }.texture_copy(memory, &vulkan::TileCopy { input, output, size, input_line, output_line }),
            Backend::Vk2(vk) => {
                vk.renderer.why = "texture copy";
                vk.renderer.texture_copy(memory, input, output, size, input_line, output_line)
            }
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
            Backend::Vulkan(vk) => { vk.hardware.why = "display transfer"; &mut vk.hardware }.display_transfer(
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
            Backend::Vk2(vk) => {
                vk.renderer.why = "display transfer";
                vk.renderer.display_transfer(memory, t)
            }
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
        let vk = match self {
            Backend::Gles(hardware) => return hardware.draw(memory, draw),
            Backend::Vk2(vk) => return vk.renderer.draw(memory, draw),
            Backend::Vkes(vk) => return vk.renderer.draw(memory, draw),
            Backend::Vulkan(vk) => vk,
        };
        let vk = &mut **vk;
        match draw.geometry {
            Geometry::Triangles(triangles) => {
                let vertices = triangles.as_flattened();
                let indices: Vec<u32> = (0..vertices.len() as u32).collect();
                vk.counts.cpu += 1;
                vk.hardware.why = "draw";
                vk.hardware.draw(memory, &renderer_draw(draw, vulkan::Geometry::Placed { vertices, indices: &indices }))
            }
            Geometry::Shaded(from) => {
                let Some(fetched) = from.fetched else { return Err("only fetched arrays go to the GPU".to_owned()) };
                if let Err(unready) = vk.hardware.ready(from.unit, from.semantics) {
                    match unready {
                        vulkan::Unready::Pending => vk.counts.pending += 1,
                        vulkan::Unready::Failed => vk.counts.untranslated += 1,
                    }
                    return Err("the vertex program is not translated".to_owned());
                }
                describe(fetched, &mut vk.raw);
                vk.hardware.why = "draw";
                let shading = vulkan::Shading {
                    unit: from.unit,
                    inputs: vulkan::Inputs::Raw(&vk.raw),
                    primitives: vulkan::Primitives::Triangles(from.indices),
                    semantics: from.semantics,
                    viewport: from.viewport,
                    cull: from.cull,
                };
                let mut memory = Arrays { memory, arrays: &fetched.arrays };
                let drawn = vk.hardware.draw(&mut memory, &renderer_draw(draw, vulkan::Geometry::Shaded(&shading)));
                match &drawn {
                    Ok(()) => vk.counts.gpu += 1,
                    Err(error) => {
                        vk.counts.failed += 1;
                        vk.counts.last_error.clone_from(error);
                    }
                }
                drawn
            }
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
            Backend::Vulkan(_) => Ok(false),
            Backend::Vk2(vk) => vk.renderer.fill_only(addr, len, pattern),
            Backend::Vkes(vk) => vk.renderer.fill_only(addr, len, pattern),
        }
    }

    pub(crate) fn prepare_read<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32, texture: Option<&DrawnTexture>) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.prepare_read(memory, addr, len, texture),
            Backend::Vkes(vk) => vk.renderer.prepare_read(memory, addr, len, texture),
            Backend::Vulkan(vk) => { vk.hardware.why = "texture read"; &mut vk.hardware }.prepare_read(memory, addr, len),
            Backend::Vk2(vk) => {
                vk.renderer.why = "read by the CPU";
                vk.renderer.sync(memory, addr, len)
            }
        }
    }

    pub(crate) fn before_fill<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32, width: u32) -> Result<(), String> {
        both!(self, "fill", hardware => hardware.before_fill(memory, addr, len, width))
    }

    pub(crate) fn before_overwrite<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.before_overwrite(memory, addr, len),
            Backend::Vkes(vk) => vk.renderer.before_overwrite(memory, addr, len),
            Backend::Vulkan(vk) => { vk.hardware.why = "before overwrite"; &mut vk.hardware }.sync(memory, addr, len),
            Backend::Vk2(vk) => {
                vk.renderer.why = "before overwrite";
                vk.renderer.before_overwrite(memory, addr, len)
            }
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
            Backend::Vulkan(_) | Backend::Vk2(_) => false,
        }
    }

    pub(crate) fn mirror(&mut self, first: [(u32, u32); 2], other: [(u32, u32); 2]) -> Result<(), String> {
        match self {
            Backend::Gles(hardware) => hardware.mirror(first, other),
            Backend::Vkes(vk) => vk.renderer.mirror(first, other),
            Backend::Vulkan(_) | Backend::Vk2(_) => Ok(()),
        }
    }

    pub(crate) fn flush_draws(&self) {
        match self {
            Backend::Gles(hardware) => hardware.flush_draws(),
            Backend::Vkes(vk) => vk.renderer.flush_draws(),
            Backend::Vulkan(_) | Backend::Vk2(_) => {}
        }
    }

    pub(crate) fn present(&mut self, mut shown: [Option<(PanelImage, [i32; 4])>; 2], cursor: Option<(i32, i32)>, overlays: Vec<Arc<crate::Overlay>>, smooth: bool, interpolate: bool, frames: u32) {
        tally(Tally::presented);
        let vk = match self {
            Backend::Gles(hardware) => return hardware.present(shown, cursor, overlays, smooth, interpolate, frames),
            Backend::Vk2(vk) => {
                for (index, item) in shown.iter_mut().enumerate() {
                    let Some((image, _)) = item else { continue };
                    let PanelImage::Gpu(now) = *image else { continue };
                    match vk.renderer.show(index, now) {
                        Ok(Some((pixels, screen))) => *image = PanelImage::Pixels(Arc::unwrap_or_clone(pixels), screen.rows.1, screen.columns),
                        Ok(None) => *item = None,
                        Err(error) => {
                            log::error!("the GPU could not show a screen, {error}");
                            *item = None;
                        }
                    }
                }
                if let Err(error) = vk.renderer.submit() {
                    log::error!("could not hand the frame to the GPU, {error}");
                }
                return vk.panel.present(shown, cursor, overlays, smooth, false, frames);
            }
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
                return vk.panel.present(shown, cursor, overlays, smooth, false, frames);
            }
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
            vk.hardware.why = "show";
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
        vk.counts.report(&mut vk.hardware);
        vk.panel.present(shown, cursor, overlays, smooth, false, frames);
    }

    pub(crate) fn stop(&mut self) {
        match self {
            Backend::Gles(hardware) => hardware.stop(),
            Backend::Vulkan(vk) => vk.panel.stop(),
            Backend::Vk2(vk) => vk.panel.stop(),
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
