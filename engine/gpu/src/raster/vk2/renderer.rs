//! the renderer behind the rasterizer, after the GLES one: the console's
//! buffers as surfaces kept against guest memory, its textures, transfers,
//! copies, the screens and draws.

use super::pica::{self, Units};
use super::shade::{self, Shaders, Vertices};
use super::{as_bytes, Array, Blob, Draw as Call, Gpu, ProgramId, State, TextureId, CONSTANTS, UNITS};
use crate::device::SharedDevice;
use crate::format::{morton_offset, ColorFormat};
use crate::raster::gles::{crop, format_index, pixel_offset, same, store_rows, Gles};
use crate::raster::host::{Draw, Geometry, Transfer};
use crate::raster::{BoundTexture, DrawnTexture, Wrap};
use crate::texture::Packing;
use crate::{GpuMemory, Picture, ScreenRef};
use ash::vk;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

const VERTEX: &[u8] = include_bytes!("../../../shaders/vk/raster.vert.spv");
const FRAGMENT: &[u8] = include_bytes!("../../../shaders/vk2/raster.frag.spv");
const FRAGMENT_DEPTH: &[u8] = include_bytes!("../../../shaders/vk2/raster_depth.frag.spv");
const TABLES_SIZE: usize = (24 * 256 + 3 * crate::proctex::MAP_ENTRIES + 4 * crate::proctex::COLOR_ENTRIES + crate::fog::ENTRIES) * 8;
/// batches a texture nothing drew with is kept for
const TEXTURE_KEEP_FLUSHES: u64 = 600;
/// the largest screen picture, in bytes
const PICTURE_SIZE: u64 = 512 * 1024 * 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Color(ColorFormat),
    Depth(u32),
}

impl Kind {
    fn bytes(self) -> u32 {
        match self {
            Kind::Color(format) => format.bytes_per_pixel() as u32,
            Kind::Depth(bytes) => bytes,
        }
    }
}

/// a console buffer as a texture, its rows from the bottom as the GLES
/// renderer has them.
struct Surface {
    texture: TextureId,
    addr: u32,
    width: u32,
    height: u32,
    kind: Kind,
    tiled: bool,
    /// what guest memory held when the two were last alike
    shadow: Vec<u8>,
    checked: bool,
    /// rows of memory drawn and not yet written back
    dirty: Option<(u32, u32)>,
    /// how many transfers drew it, which a screen's picture names
    screen_batch: u64,
    version: u64,
    /// rows of it went to another surface since
    stale: bool,
    /// the picture turned upright for a screen
    upright: Option<TextureId>,
    /// bytes at the end a transfer into it never writes, which another has
    tail_gap: u32,
}

impl Surface {
    fn size(&self) -> u32 {
        self.width * self.height * self.kind.bytes()
    }

    fn row_bytes(&self) -> u32 {
        self.width * self.kind.bytes()
    }

    fn overlaps(&self, addr: u32, len: u32) -> bool {
        addr < self.addr + self.size() - self.tail_gap && self.addr < addr + len
    }

    fn dirty_overlaps(&self, addr: u32, len: u32) -> bool {
        self.dirty.is_some_and(|(start, end)| {
            let (from, to) = (self.addr + start * self.row_bytes(), (self.addr + end * self.row_bytes()).min(self.addr + self.size() - self.tail_gap));
            addr < to && from < addr + len
        })
    }

    fn drew(&mut self, (start, end): (u32, u32)) {
        let rows = ((start / 8 * 8).min(self.height), end.div_ceil(8).saturating_mul(8).min(self.height));
        self.dirty = Some(self.dirty.map_or(rows, |(from, to)| (from.min(rows.0), to.max(rows.1))));
        self.version += 1;
    }
}

struct Cached {
    texture: TextureId,
    /// ETC1A4's alpha, a texture apart
    alpha: Option<TextureId>,
    held: Held,
    used: u64,
}

/// what a texture was uploaded from, held so nothing else takes its address.
enum Held {
    Texels(Arc<[[u8; 4]]>),
    Packed(Arc<[u8]>),
}

/// a screen's picture on its way to the host.
#[derive(Clone, Copy)]
struct Slot {
    readback: usize,
    screen: Option<ScreenRef>,
}

/// where the time went since the last report.
#[derive(Default)]
struct Counts {
    draws: u32,
    /// of them, the CPU placed, and how often the GPU could not shade one
    placed: u32,
    refused: u32,
    /// of the draws testing depth, the ones whose shader writes it or throws
    /// pixels away, which costs the GPU its early depth test
    tested: u32,
    deep: u32,
    holed: u32,
    /// screens handed to the panel
    screens: u32,
    transfers: u32,
    copies: u32,
    /// transfers and texture copies left to the CPU, and the last one
    left: u32,
    last_left: String,
    /// write backs by what asked for them
    written: HashMap<&'static str, (u32, Duration)>,
    since: Option<Instant>,
}

pub(crate) struct Renderer {
    gpu: Gpu,
    logic_ops: bool,
    vertex: vk::ShaderModule,
    fragment: [vk::ShaderModule; 2],
    transfer: vk::ShaderModule,
    reinterpreter: vk::ShaderModule,
    copier: vk::ShaderModule,
    turner: vk::ShaderModule,
    programs: HashMap<(vk::ShaderModule, [u32; CONSTANTS]), ProgramId>,
    shaders: Shaders,
    surfaces: Vec<Surface>,
    textures: HashMap<usize, Cached>,
    /// the copies drawn textures are sampled through, what each was made
    /// from, and the memory rows of those that start outside a drawing
    copies: HashMap<DrawnTexture, TextureId>,
    copied: HashMap<DrawnTexture, (TextureId, u64, u32)>,
    over_drawing: HashMap<DrawnTexture, Vec<u8>>,
    /// each screen's pictures, filled in turn, and one read at once
    screens: [[Slot; 2]; 2],
    turn: [usize; 2],
    at_once: Slot,
    flushes: u64,
    words: Vec<u32>,
    tables: Vec<u8>,
    tables_id: u64,
    /// room for a draw's indices in two bytes
    short: Vec<u16>,
    tables_of: Option<(u64, u64, u64)>,
    /// what the rasterizer is asking for, for the report
    pub(crate) why: &'static str,
    counts: Counts,
}

impl Renderer {
    pub(crate) fn new(shared: Arc<SharedDevice>) -> Result<Renderer, String> {
        let logic_ops = shared.logic_ops;
        // textures the decoding cache leaves compressed: ETC1's two, and no
        // other packed format
        {
            use std::sync::atomic::Ordering::Relaxed;
            // SAFETY: the physical device is the instance's
            let etc2 = unsafe { shared.instance.get_physical_device_features(shared.physical) }.texture_compression_etc2 == vk::TRUE;
            crate::raster::SAMPLES_ETC1.store(etc2, Relaxed);
            crate::raster::SAMPLES_ETC1A4.store(etc2, Relaxed);
            crate::raster::PACKS_ETC1_ONLY.store(true, Relaxed);
        }
        let shaders = Shaders::new(&shared)?;
        let cache = std::env::var_os("ZAKURO_DATA").map(|data| std::path::PathBuf::from(data).join("vk2-pipelines.bin"));
        let mut gpu = Gpu::new(shared, cache)?;
        let vertex = gpu.module(VERTEX)?;
        let fragment = [gpu.module(FRAGMENT)?, gpu.module(FRAGMENT_DEPTH)?];
        let transfer = gpu.module(include_bytes!("../../../shaders/vk2/transfer.frag.spv"))?;
        let reinterpreter = gpu.module(include_bytes!("../../../shaders/vk2/reinterpret.frag.spv"))?;
        let copier = gpu.module(include_bytes!("../../../shaders/vk2/copy.frag.spv"))?;
        let turner = gpu.module(include_bytes!("../../../shaders/vk2/upright.frag.spv"))?;
        let slot = |gpu: &mut Gpu| Ok::<_, String>(Slot { readback: gpu.create_readback(PICTURE_SIZE)?, screen: None });
        let screens = [[slot(&mut gpu)?, slot(&mut gpu)?], [slot(&mut gpu)?, slot(&mut gpu)?]];
        let at_once = slot(&mut gpu)?;
        Ok(Renderer {
            gpu,
            logic_ops,
            vertex,
            fragment,
            transfer,
            reinterpreter,
            copier,
            turner,
            programs: HashMap::new(),
            shaders,
            surfaces: Vec::new(),
            textures: HashMap::new(),
            copies: HashMap::new(),
            copied: HashMap::new(),
            over_drawing: HashMap::new(),
            screens,
            turn: [0; 2],
            at_once,
            flushes: 0,
            words: Vec::new(),
            tables: vec![0; TABLES_SIZE],
            tables_id: 0,
            short: Vec::new(),
            tables_of: None,
            why: "",
            counts: Counts::default(),
        })
    }

    fn taller(&self, addr: u32, kind: Kind, width: u32, height: u32) -> u32 {
        self.surfaces.iter().filter(|s| s.addr == addr && s.kind == kind && s.tiled && s.width == width).map(|s| s.height).fold(height, u32::max)
    }

    /// the surface of a buffer, holding what memory or its own draws left.
    fn surface<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, (width, height): (u32, u32), kind: Kind, tiled: bool, rows: Option<(u32, u32)>) -> Result<usize, String> {
        let found = self.surfaces.iter().position(|s| s.addr == addr && s.width == width && s.height == height && s.kind == kind && s.tiled == tiled);
        let index = match found {
            Some(index) => index,
            None => {
                let format = match kind {
                    Kind::Color(_) => super::COLOR_FORMAT,
                    Kind::Depth(_) => self.gpu.depth_format,
                };
                let texture = self.gpu.create_texture(width, height, format)?;
                self.surfaces.push(Surface { texture, addr, width, height, kind, tiled, shadow: Vec::new(), checked: false, dirty: None, screen_batch: 0, version: 0, stale: false, upright: None, tail_gap: 0 });
                self.surfaces.len() - 1
            }
        };
        if self.surfaces[index].checked {
            return Ok(index);
        }
        let size = self.surfaces[index].size();
        let row = self.surfaces[index].row_bytes();
        let (from, to) = rows.map_or((addr, size), |(start, end)| (addr + start * row, (end - start) * row));
        let mut others = self.adopt_all(index, from, to)?;
        // a depth buffer a colour buffer is drawn over is another buffer's
        // memory by now
        if matches!(self.surfaces[index].kind, Kind::Color(_)) && crate::fast_with(crate::speedup::CLEARS) {
            for &other in &others {
                let s = &mut self.surfaces[other];
                if matches!(s.kind, Kind::Depth(_)) {
                    s.shadow.resize(s.size() as usize, 0);
                    memory.read(s.addr, &mut s.shadow);
                    (s.dirty, s.checked) = (None, false);
                }
            }
            others.retain(|&other| !matches!(self.surfaces[other].kind, Kind::Depth(_)));
        }
        if !others.is_empty() {
            self.write_back(memory, others)?;
        }
        if memory.slice(addr, size as usize).is_some_and(|bytes| same(bytes, &self.surfaces[index].shadow)) {
            (self.surfaces[index].checked, self.surfaces[index].stale) = (true, false);
            return Ok(index);
        }
        let mut bytes = vec![0; size as usize];
        memory.read(addr, &mut bytes);
        if bytes != self.surfaces[index].shadow {
            self.upload(index, &bytes)?;
            self.surfaces[index].shadow = bytes;
        }
        (self.surfaces[index].checked, self.surfaces[index].stale) = (true, false);
        Ok(index)
    }

    /// the surfaces drawn over a surface's memory whose tiles could not come
    /// over, tried again while any does.
    fn adopt_all(&mut self, index: usize, addr: u32, len: u32) -> Result<Vec<usize>, String> {
        let mut others: Vec<usize> = (0..self.surfaces.len()).filter(|&i| i != index && self.surfaces[i].dirty_overlaps(addr, len)).collect();
        loop {
            let before = others.len();
            let mut left = Vec::new();
            for other in others {
                if !self.adopt(index, other)? {
                    left.push(other);
                }
            }
            others = left;
            if others.is_empty() || others.len() == before {
                return Ok(others);
            }
        }
    }

    /// tiles another surface drew over this one's memory come over on the
    /// GPU when whole rows of tiles of both line up, as the GLES renderer's
    /// adopt has it.
    fn adopt(&mut self, index: usize, other: usize) -> Result<bool, String> {
        let (s, o) = (&self.surfaces[index], &self.surfaces[other]);
        if !crate::fast_with(crate::speedup::TILES) {
            return Ok(false);
        }
        if matches!((s.kind, o.kind), (Kind::Color(_), Kind::Color(_))) && (s.kind != o.kind || s.tiled != o.tiled) {
            return self.reinterpret(index, other);
        }
        if s.kind != o.kind || !s.tiled || !o.tiled || s.width % 8 != 0 || o.width % 8 != 0 || s.height % 8 != 0 || o.height % 8 != 0 {
            return Ok(false);
        }
        let (across, other_across) = ((s.width / 8) as i64, (o.width / 8) as i64);
        if across % other_across != 0 && other_across % across != 0 {
            return Ok(false);
        }
        let Some((first, last)) = o.dirty else { return Ok(false) };
        let tile = 64 * s.kind.bytes() as i64;
        let offset = s.addr as i64 - o.addr as i64;
        if offset % tile != 0 || first % 8 != 0 || last % 8 != 0 {
            return Ok(false);
        }
        let offset = offset / tile;
        let (start, end) = ((first / 8) as i64 * other_across, (last / 8) as i64 * other_across);
        let (start, end) = (start.max(offset), end.min(offset + (s.height / 8) as i64 * across));
        if start >= end || start % other_across != 0 || end % other_across != 0 || (start - offset) % across != 0 || (end - offset) % across != 0 {
            return Ok(false);
        }
        let (gone_from, gone_to) = ((start / other_across * 8) as u32, (end / other_across * 8) as u32);
        let left = match first < gone_from {
            true if gone_to < last => return Ok(false),
            true => Some((first, gone_from)),
            false if gone_to < last => Some((gone_to, last)),
            false => None,
        };
        let (from, to) = (((start - offset) / across * 8) as u32, ((end - offset) / across * 8) as u32);
        let merged = match s.dirty {
            None => (from, to),
            Some((a, b)) if b >= from && to >= a => (a.min(from), b.max(to)),
            Some(_) => return Ok(false),
        };
        let (other_height, height) = (o.height as i64, s.height as i64);
        let (source, target) = (o.texture, s.texture);
        let mut runs = Vec::new();
        if across == other_across {
            runs.push(((0, start / across * 8), (0, (start - offset) / across * 8), (across * 8, (end - start) / across * 8)));
        } else {
            let segment = across.min(other_across);
            for at in (start..end).step_by(segment as usize) {
                let to = at - offset;
                runs.push(((at % other_across * 8, at / other_across * 8), (to % across * 8, to / across * 8), (segment * 8, 8)));
            }
        }
        for ((x, y), (to_x, to_y), (wide, high)) in runs {
            self.gpu.copy(source, [x as u32, (other_height - y - high) as u32], target, [to_x as u32, (height - to_y - high) as u32], [wide as u32, high as u32])?;
        }
        let o = &mut self.surfaces[other];
        (o.dirty, o.checked, o.stale) = (left, false, true);
        // the rows that came over no longer match memory
        let row = o.row_bytes() as usize;
        if let Some(rows) = o.shadow.get_mut(gone_from as usize * row..gone_to as usize * row) {
            rows.iter_mut().for_each(|byte| *byte = !*byte);
        }
        let s = &mut self.surfaces[index];
        s.dirty = Some(merged);
        s.version += 1;
        Ok(true)
    }

    /// rows another colour surface drew in another format or layout, taken
    /// through memory's bytes on the GPU.
    fn reinterpret(&mut self, index: usize, other: usize) -> Result<bool, String> {
        let (s, o) = (&self.surfaces[index], &self.surfaces[other]);
        let Some((first, last)) = o.dirty else { return Ok(false) };
        let unit = |x: &Surface| x.row_bytes() * if x.tiled { 8 } else { 1 };
        let lo = (o.addr + first * o.row_bytes()).max(s.addr);
        let hi = (o.addr + last * o.row_bytes()).min(s.addr + s.size());
        if lo >= hi || (lo - s.addr) % unit(s) != 0 || (hi - s.addr) % unit(s) != 0 || (lo - o.addr) % unit(o) != 0 || (hi - o.addr) % unit(o) != 0 {
            return Ok(false);
        }
        let (from, to) = ((lo - s.addr) / s.row_bytes(), (hi - s.addr) / s.row_bytes());
        let (gone_from, gone_to) = ((lo - o.addr) / o.row_bytes(), (hi - o.addr) / o.row_bytes());
        let left = match (first < gone_from, gone_to < last) {
            (true, true) => return Ok(false),
            (true, false) => Some((first, gone_from)),
            (false, true) => Some((gone_to, last)),
            (false, false) => None,
        };
        let merged = match s.dirty {
            None => (from, to),
            Some((a, b)) if b >= from && to >= a => (a.min(from), b.max(to)),
            Some(_) => return Ok(false),
        };
        let shape = |x: &Surface| {
            let Kind::Color(format) = x.kind else { unreachable!() };
            [x.width, x.height, x.kind.bytes(), format_index(format) as u32]
        };
        let delta = (lo - o.addr) as i32 - (from * s.row_bytes()) as i32;
        let mut push = [0u32; 11];
        push[..4].copy_from_slice(&shape(s));
        push[4..8].copy_from_slice(&shape(o));
        push[8..].copy_from_slice(&[s.tiled as u32, o.tiled as u32, delta as u32]);
        let (rect, source, target) = ([0, s.height - to, s.width, to - from], o.texture, s.texture);
        self.gpu.pass(self.reinterpreter, target, rect, source, &push)?;
        let o = &mut self.surfaces[other];
        (o.dirty, o.checked, o.stale, o.shadow) = (left, false, true, Vec::new());
        let s = &mut self.surfaces[index];
        s.dirty = Some(merged);
        s.version += 1;
        Ok(true)
    }

    /// puts memory's rows into a surface, all but those drawn since.
    fn upload(&mut self, index: usize, bytes: &[u8]) -> Result<(), String> {
        self.surfaces[index].version += 1;
        let s = &self.surfaces[index];
        let (width, height, kind, tiled, texture) = (s.width, s.height, s.kind, s.tiled, s.texture);
        let ranges: Vec<(u32, u32)> = match s.dirty {
            Some((start, end)) => [(0, start), (end, height)].into_iter().filter(|(from, to)| from < to).collect(),
            None => vec![(0, height)],
        };
        for (from, to) in ranges {
            let rect = [0, height - to, width, to - from];
            let places = (from..to).rev().flat_map(|y| (0..width).map(move |x| (x, y)));
            match kind {
                Kind::Color(format) => {
                    let bpp = format.bytes_per_pixel();
                    let staging: Vec<u8> = places.flat_map(|(x, y)| format.decode(&bytes[pixel_offset(tiled, x, y, width, bpp as u32)..][..bpp])).collect();
                    self.gpu.upload(texture, rect, &staging)?;
                }
                Kind::Depth(sample) => {
                    let (depth, stencil): (Vec<u32>, Vec<u8>) = places.map(|(x, y)| depth_of(&bytes[morton_offset(x, y, width, sample) as usize..][..sample as usize])).unzip();
                    self.gpu.upload_depth(texture, rect, &depth, &stencil)?;
                }
            }
        }
        Ok(())
    }

    fn write_back<M: GpuMemory>(&mut self, memory: &mut M, dirty: Vec<usize>) -> Result<(), String> {
        if dirty.is_empty() {
            return Ok(());
        }
        let since = Instant::now();
        for index in dirty {
            let s = &self.surfaces[index];
            let (width, height, kind, addr, texture, tiled) = (s.width, s.height, s.kind, s.addr, s.texture, s.tiled);
            let Some((first, last)) = s.dirty else { continue };
            let row = s.row_bytes() as usize;
            let (from, to) = (first as usize * row, (last as usize * row).min((s.size() - s.tail_gap) as usize));
            let mut now = vec![0u8; to - from];
            memory.read(addr + from as u32, &mut now);
            // memory the CPU wrote since is newer than the drawing
            if s.shadow.len() == s.size() as usize && now != s.shadow[from..to] {
                let surface = &mut self.surfaces[index];
                (surface.dirty, surface.checked) = (None, false);
                continue;
            }
            let mut bytes = vec![0u8; (width * height * kind.bytes()) as usize];
            let rows = (first, last);
            match kind {
                Kind::Color(format) => {
                    let data = self.gpu.read_pixels(texture, [0, 0, width, height])?;
                    match format {
                        ColorFormat::Rgba8 => store_rows::<4>(&data, &mut bytes, width, height, tiled, rows, |p| [p[3], p[2], p[1], p[0]]),
                        ColorFormat::Rgb8 => store_rows::<3>(&data, &mut bytes, width, height, tiled, rows, |p| [p[2], p[1], p[0]]),
                        _ => store_rows::<2>(&data, &mut bytes, width, height, tiled, rows, |p| {
                            let mut out = [0; 2];
                            format.encode(p, &mut out);
                            out
                        }),
                    }
                }
                Kind::Depth(sample) => {
                    let (depth, stencil) = self.gpu.read_depth(texture, [0, 0, width, height])?;
                    for y in first..last {
                        for x in 0..width {
                            let at = ((height - 1 - y) * width + x) as usize;
                            let out = morton_offset(x, y, width, sample) as usize;
                            let d24 = depth[at];
                            match sample {
                                2 => {
                                    let d16 = ((d24 as u64 * 0xFFFF + 0x7F_FFFF) / 0xFF_FFFF) as u16;
                                    bytes[out..out + 2].copy_from_slice(&d16.to_le_bytes());
                                }
                                3 => bytes[out..out + 3].copy_from_slice(&d24.to_le_bytes()[..3]),
                                _ => bytes[out..out + 4].copy_from_slice(&(d24 | (stencil[at] as u32) << 24).to_le_bytes()),
                            }
                        }
                    }
                }
            }
            memory.write(addr + from as u32, &bytes[from..to]);
            // memory holds what was just written, and around it what was there
            if rows != (0, height) {
                memory.read(addr, &mut bytes);
            }
            let surface = &mut self.surfaces[index];
            surface.shadow = bytes;
            surface.dirty = None;
        }
        let counted = self.counts.written.entry(self.why).or_default();
        counted.0 += 1;
        counted.1 += since.elapsed();
        self.end_batch();
        Ok(())
    }

    fn end_batch(&mut self) {
        for surface in &mut self.surfaces {
            surface.checked = false;
        }
        self.flushes += 1;
        let flushes = self.flushes;
        let gpu = &mut self.gpu;
        self.textures.retain(|_, cached| {
            // one whose texels the decoding cache let go of is never asked for again
            let holders = match &cached.held {
                Held::Texels(texels) => Arc::strong_count(texels),
                Held::Packed(bytes) => Arc::strong_count(bytes),
            };
            let keep = flushes - cached.used < TEXTURE_KEEP_FLUSHES && holders > 1;
            if !keep {
                gpu.delete_texture(cached.texture);
                if let Some(alpha) = cached.alpha {
                    gpu.delete_texture(alpha);
                }
            }
            keep
        });
    }

    /// a decoded or compressed texture on the GPU, and its alpha where that
    /// is apart. the largest size alone.
    fn texture(&mut self, bound: &BoundTexture) -> Result<(TextureId, Option<TextureId>), String> {
        let key = match &bound.packed {
            Some((_, bytes)) => bytes.as_ptr() as usize,
            None => bound.texels.as_ptr() as usize,
        };
        if let Some(cached) = self.textures.get_mut(&key) {
            cached.used = self.flushes;
            return Ok((cached.texture, cached.alpha));
        }
        let (width, height) = (bound.width, bound.height);
        let whole = [0, 0, width, height];
        let pixels = (width * height) as usize;
        let (texture, alpha, held) = match &bound.packed {
            Some((packing, bytes)) => {
                if !matches!(packing, Packing::Etc1 | Packing::Etc1A4) {
                    return Err("a packed texture the renderer did not ask for".to_owned());
                }
                // ETC1's blocks are ETC2's, half a byte a texel
                let texture = self.gpu.create_texture(width, height, vk::Format::ETC2_R8G8B8_UNORM_BLOCK)?;
                self.gpu.upload(texture, whole, &bytes[..pixels / 2])?;
                let alpha = match packing {
                    Packing::Etc1A4 => {
                        let alpha = self.gpu.create_texture(width, height, vk::Format::R8_UNORM)?;
                        self.gpu.upload(alpha, whole, &bytes[pixels / 2..][..pixels])?;
                        Some(alpha)
                    }
                    _ => None,
                };
                (texture, alpha, Held::Packed(bytes.clone()))
            }
            None => {
                let texture = self.gpu.create_texture(width, height, super::COLOR_FORMAT)?;
                self.gpu.upload(texture, whole, bound.texels[..pixels].as_flattened())?;
                (texture, None, Held::Texels(bound.texels.clone()))
            }
        };
        self.textures.insert(key, Cached { texture, alpha, held, used: self.flushes });
        Ok((texture, alpha))
    }

    fn upload_tables(&mut self, draw: &Draw) {
        let generation = (draw.tables.generation(), draw.proctex_tables.generation(), draw.fog_table.generation());
        if self.tables_of == Some(generation) {
            return;
        }
        self.tables_of = Some(generation);
        let (colors, steps) = draw.proctex_tables.colors();
        let parts = [
            draw.tables.entries().as_flattened().as_flattened(),
            draw.proctex_tables.maps().as_flattened().as_flattened(),
            colors.as_flattened(),
            steps.as_flattened(),
            draw.fog_table.entries().as_flattened(),
        ];
        self.tables.clear();
        for part in parts {
            self.tables.extend_from_slice(as_bytes(part));
        }
        self.tables.resize(TABLES_SIZE, 0);
        self.tables_id += 1;
    }

    pub(crate) fn draw<M: GpuMemory>(&mut self, memory: &mut M, draw: &Draw) -> Result<(), String> {
        let [left, bottom, right, top] = draw.scissor;
        let (left, bottom) = (left.max(0), bottom.max(0));
        let (right, top) = (right.min(draw.width as i32), top.min(draw.height as i32));
        let empty = match draw.geometry {
            Geometry::Triangles(triangles) => triangles.is_empty(),
            Geometry::Shaded(shading) => shading.indices.is_empty(),
        };
        if empty || right <= left || top <= bottom {
            return Ok(());
        }
        // whether the GPU can shade it comes first, the CPU does it otherwise
        let vertices = match draw.geometry {
            Geometry::Shaded(shading) => {
                let made = self.shaders.vertices(&mut self.gpu, shading, draw.depth_map);
                if made.is_err() {
                    self.counts.refused += 1;
                }
                Some(made?)
            }
            Geometry::Triangles(_) => None,
        };
        let rows = ((draw.height as i32 - top) as u32, (draw.height as i32 - bottom) as u32);
        let height = self.taller(draw.target, Kind::Color(draw.format), draw.width, draw.height);
        let height = match draw.depth {
            Some((addr, bytes)) if self.taller(addr, Kind::Depth(bytes), draw.width, draw.height) != height => draw.height,
            _ => height,
        };
        let raise = (height - draw.height) as i32;
        let (color, depth) = loop {
            let size = (draw.width, height);
            let color = self.surface(memory, draw.target, size, Kind::Color(draw.format), true, Some(rows))?;
            let depth = match draw.depth {
                Some((addr, bytes)) => Some(self.surface(memory, addr, size, Kind::Depth(bytes), true, Some(rows))?),
                None => None,
            };
            if self.surfaces[color].checked && depth.is_none_or(|d| self.surfaces[d].checked) {
                break (color, depth);
            }
        };

        let mut textures: [Option<(TextureId, vk::Sampler)>; UNITS] = [None; UNITS];
        let mut units = Units::default();
        for (unit, texture) in draw.textures.iter().enumerate() {
            let Some(texture) = texture else { continue };
            let mode = |wrap: Wrap| match wrap {
                Wrap::Repeat => vk::SamplerAddressMode::REPEAT,
                Wrap::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
                _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            };
            let filter = if texture.linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
            let sampler = self.gpu.sampler(filter, mode(texture.wrap_s), mode(texture.wrap_t))?;
            let image = match &texture.drawn {
                Some(drawn) => match self.whole_surface(drawn).filter(|&index| index != color && self.surfaces[index].dirty.is_some()) {
                    Some(index) => {
                        units.in_place[unit] = true;
                        self.surfaces[index].texture
                    }
                    None => self.copy_texture(memory, drawn)?,
                },
                None => {
                    let (image, alpha) = self.texture(texture)?;
                    if let Some(alpha) = alpha {
                        // its alpha goes in the unit's second slot
                        textures[unit + 3] = Some((alpha, sampler));
                        units.split |= 1 << unit;
                    }
                    image
                }
            };
            textures[unit] = Some((image, sampler));
            units.enabled |= 1 << unit;
        }
        if draw.lighting.is_some() || draw.proctex || draw.fog {
            self.upload_tables(draw);
        }

        self.counts.draws += 1;
        let r = draw.registers;
        let depth_map = draw.depth_map;
        let shaded = vertices.is_some();
        let (writes_depth, depth_range) = pica::depth_range(&depth_map, shaded);
        pica::uniforms(r, units, &depth_map, shaded, draw.lighting, &mut self.words);
        let constants = pica::constants(r, units, &depth_map, shaded, writes_depth, &self.words, draw.lighting.is_some(), false);
        let vertex = vertices.as_ref().map_or(self.vertex, |v| v.module);
        let program = match self.programs.get(&(vertex, constants)) {
            Some(&program) => program,
            None => {
                let program = self.gpu.program(vertex, self.fragment[writes_depth as usize], constants);
                self.programs.insert((vertex, constants), program);
                program
            }
        };
        // where clip space goes: what the CPU placed covers the target, what
        // the GPU shades the console's viewport, turned over by a negative
        // height for a buffer upside down
        let flip = shaded && crate::raster::upside_down(r);
        let (viewport, cull) = match draw.geometry {
            Geometry::Triangles(_) => ([0.0, raise as f32, draw.width as f32, draw.height as f32], vk::CullModeFlags::NONE),
            Geometry::Shaded(shading) => {
                let (x, y, width, height) = shading.viewport;
                let (y, height) = if flip { (draw.height as f32 - y, -height) } else { (y, height) };
                let cull = match (shading.cull, flip) {
                    (0, _) => vk::CullModeFlags::NONE,
                    (1, false) | (2.., true) => vk::CullModeFlags::FRONT,
                    _ => vk::CullModeFlags::BACK,
                };
                ([x, y + raise as f32, width, height], cull)
            }
        };
        let stencil = draw.depth.is_some_and(|(_, bytes)| bytes == 4);
        let output = pica::output(r, depth.is_some(), stencil, self.logic_ops);
        let state = State {
            blend: output.blend,
            logic_op: output.logic_op,
            color_mask: output.color_mask,
            blend_constants: output.blend_constants,
            depth: output.depth,
            stencil: output.stencil,
            cull,
            front_ccw: true,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            viewport,
            scissor: [left, bottom + raise, right - left, top - bottom],
            depth_range,
        };
        if output.depth.is_some() {
            self.counts.tested += 1;
            self.counts.deep += writes_depth as u32;
            self.counts.holed += r[crate::registers::REG_ALPHA_TEST] & 1;
        }
        if output.color_mask != 0 {
            self.surfaces[color].drew(rows);
        }
        if let Some(depth) = depth {
            if output.depth.is_some_and(|(_, write)| write) || output.stencil.is_some_and(|stencil| stencil.write_mask != 0) {
                self.surfaces[depth].drew(rows);
            }
        }

        let uniforms = as_bytes(&self.words);
        self.gpu.set_target(Some(self.surfaces[color].texture), depth.map(|depth| self.surfaces[depth].texture));
        match (draw.geometry, &vertices) {
            (Geometry::Shaded(shading), Some(made)) => {
                let (indices, kind) = shade::indices(shading.indices, &mut self.short);
                self.gpu.draw(&Call {
                    program,
                    state: &state,
                    blobs: &made.blobs(),
                    arrays: &made.arrays,
                    indices: Some((indices, kind)),
                    count: shading.indices.len() as u32,
                    textures,
                    uniforms,
                    tables: &self.tables,
                    tables_id: self.tables_id,
                    shading: as_bytes(&made.block),
                })
            }
            (Geometry::Triangles(triangles), _) => {
                let placed = Gles::triangles(triangles, (draw.width as f32, draw.height as f32), depth_map);
                let layout = Array { stride: 96, attributes: (0..6).map(|i| (i, vk::Format::R32G32B32A32_SFLOAT, i * 16)).collect() };
                self.counts.placed += 1;
                self.gpu.draw(&Call {
                    program,
                    state: &state,
                    blobs: &[Blob::Bytes(&placed)],
                    arrays: &[(layout, 0, 0)],
                    indices: None,
                    count: (triangles.len() * 3) as u32,
                    textures,
                    uniforms,
                    tables: &self.tables,
                    tables_id: self.tables_id,
                    shading: &[],
                })
            }
            _ => Err("a draw without its vertices".to_owned()),
        }
    }

    /// a picture one transfer or a draw left, as the rows of another surface:
    /// the GLES renderer's display_transfer_on_gpu at the console's size.
    pub(crate) fn display_transfer<M: GpuMemory>(&mut self, memory: &mut M, t: &Transfer) -> Result<bool, String> {
        let done = self.transfer_on_gpu(memory, t)?;
        if done {
            self.counts.transfers += 1;
        } else {
            self.counts.left += 1;
            self.counts.last_left = format!(
                "transfer {:08X} {}x{} {:?} to {:08X} {}x{} {:?}, copying {:?} scaled {:?}",
                t.input, t.input_width, t.input_height, t.input_format, t.output, t.output_width, t.output_height, t.output_format, t.copy, t.scale
            );
        }
        Ok(done)
    }

    fn transfer_on_gpu<M: GpuMemory>(&mut self, memory: &mut M, t: &Transfer) -> Result<bool, String> {
        let input_kind = Kind::Color(t.input_format);
        let output_kind = Kind::Color(t.output_format);
        // flipped, an input shorter than the output fills the output's last
        // rows, which the CPU puts where they go
        if t.copy.0 == 0 || t.copy.1 == 0 || t.flip && t.copy.1 < t.output_height {
            return Ok(false);
        }
        let rows = t.copy.1 * t.scale.1;
        let tiled = !t.input_linear;
        let step = if tiled { 8 } else { 1 };
        let tile_rows = step * t.input_width * input_kind.bytes();
        let row_in = |s: &Surface| {
            let offset = t.input.checked_sub(s.addr).filter(|offset| offset % tile_rows == 0)? / tile_rows * step;
            (offset + rows <= s.height).then_some(offset)
        };
        let output_len = t.output_width * t.output_height * output_kind.bytes();
        let Some((addr, input_size, row, drawn_under)) = self
            .surfaces
            .iter()
            .filter(|s| s.kind == input_kind && s.tiled == tiled && s.width == t.input_width)
            .filter_map(|s| Some((s, row_in(s)?)))
            .max_by_key(|(s, _)| (s.dirty.is_some(), s.height))
            .map(|(s, row)| (s.addr, (s.width, s.height), row, s.dirty_overlaps(t.output, output_len)))
        else {
            return self.transfer_below_memory(memory, t);
        };
        let input_end = addr as u64 + (input_size.0 * input_size.1 * input_kind.bytes()) as u64;
        let output_end = t.output as u64 + output_len as u64;
        // what the GLES renderer allows of an output beside its input
        let gap = if t.output_tiled && t.copy.0 < t.output_width && t.copy.1 == t.output_height { ((t.output_width - t.copy.0) * 8 * output_kind.bytes()) as u64 } else { 0 };
        let read = (addr as u64 + (row / step * tile_rows) as u64, addr as u64 + ((row + rows).div_ceil(step) * tile_rows) as u64);
        let beside = !drawn_under && (read.1 <= t.output as u64 || output_end <= read.0);
        if !beside && (addr as u64) < output_end - gap && (t.output as u64) < input_end {
            return Ok(false);
        }
        let tail = (!beside && (addr as u64) < output_end && (t.output as u64) < input_end).then_some(gap as u32);
        let (source, target) = loop {
            let source = self.surface(memory, addr, input_size, input_kind, tiled, None)?;
            let rows = tail.map(|_| (0, t.output_height - 8));
            let target = self.surface(memory, t.output, (t.output_width, t.output_height), output_kind, t.output_tiled, rows)?;
            if let Some(gap) = tail {
                self.surfaces[target].tail_gap = gap;
            }
            if self.surfaces[source].checked && self.surfaces[target].checked {
                break (source, target);
            }
        };
        if source == target {
            return Ok(false);
        }
        let push = [
            t.copy.0,
            t.copy.1,
            t.scale.0,
            t.scale.1,
            // a flip turns the rows read over, not the whole input
            rows,
            t.output_height,
            t.flip as u32,
            format_index(t.input_format) as u32,
            format_index(t.output_format) as u32,
            row,
            t.column,
            0,
            input_size.1,
        ];
        let rect = [0, t.output_height - t.copy.1, t.copy.0, t.copy.1];
        let (from, to) = (self.surfaces[source].texture, self.surfaces[target].texture);
        self.gpu.pass(self.transfer, to, rect, from, &push)?;
        let target = &mut self.surfaces[target];
        target.drew((0, target.height));
        target.screen_batch += 1;
        self.end_batch();
        Ok(true)
    }

    /// a transfer whose input starts or ends with rows nothing drew.
    fn transfer_below_memory<M: GpuMemory>(&mut self, memory: &mut M, t: &Transfer) -> Result<bool, String> {
        if t.flip || t.input_linear || t.column != 0 {
            return Ok(false);
        }
        let (input_kind, output_kind) = (Kind::Color(t.input_format), Kind::Color(t.output_format));
        let tile_rows = 8 * t.input_width * input_kind.bytes();
        let rows = t.copy.1 * t.scale.1;
        let Some((addr, size, lead, before)) = self.surfaces.iter().find_map(|s| {
            if s.kind != input_kind || !s.tiled || s.width != t.input_width || s.dirty.is_none() {
                return None;
            }
            match s.addr.checked_sub(t.input).filter(|&offset| offset % tile_rows == 0) {
                Some(0) => (s.height < rows && s.height % 8 == 0 && s.height.is_multiple_of(t.scale.1)).then_some((s.addr, (s.width, s.height), rows - s.height, false)),
                Some(offset) => {
                    let lead = offset / tile_rows * 8;
                    (lead < rows && lead.is_multiple_of(t.scale.1) && rows <= lead + s.height).then_some((s.addr, (s.width, s.height), lead, true))
                }
                None => None,
            }
        }) else {
            return Ok(false);
        };
        let rest = if before { t.input } else { addr + size.1 / 8 * tile_rows };
        if self.surfaces.iter().any(|s| s.dirty_overlaps(rest, lead / 8 * tile_rows)) {
            return Ok(false);
        }
        let input_end = (t.input as u64 + (rows.div_ceil(8) * tile_rows) as u64).max(addr as u64 + (size.0 * size.1 * input_kind.bytes()) as u64);
        let output_end = t.output as u64 + (t.output_width * t.output_height * output_kind.bytes()) as u64;
        if (t.input as u64) < output_end && (t.output as u64) < input_end {
            return Ok(false);
        }
        let (memory_rows, drawing, target) = loop {
            let memory_rows = self.surface(memory, rest, (t.input_width, lead), input_kind, true, None)?;
            let drawing = self.surface(memory, addr, size, input_kind, true, None)?;
            let target = self.surface(memory, t.output, (t.output_width, t.output_height), output_kind, t.output_tiled, None)?;
            if [memory_rows, drawing, target].iter().all(|&i| self.surfaces[i].checked) {
                break (memory_rows, drawing, target);
            }
        };
        let (memory_rows, drawing) = ((self.surfaces[memory_rows].texture, lead), (self.surfaces[drawing].texture, size.1));
        let [(a, a_height), (b, b_height)] = if before { [memory_rows, drawing] } else { [drawing, memory_rows] };
        let split = a_height / t.scale.1;
        let to = self.surfaces[target].texture;
        for (source, height, first, count) in [(a, a_height, 0, split), (b, b_height, split, t.copy.1 - split)] {
            if count == 0 {
                continue;
            }
            let push = [t.copy.0, count, t.scale.0, t.scale.1, t.input_height, t.output_height, 0, format_index(t.input_format) as u32, format_index(t.output_format) as u32, 0, 0, first, height];
            self.gpu.pass(self.transfer, to, [0, t.output_height - first - count, t.copy.0, count], source, &push)?;
        }
        let target = &mut self.surfaces[target];
        target.drew((0, target.height));
        target.screen_batch += 1;
        self.end_batch();
        Ok(true)
    }

    /// a texture copy of whole rows of tiles of a drawing, done as a transfer
    /// that keeps layout and format.
    pub(crate) fn texture_copy<M: GpuMemory>(&mut self, memory: &mut M, input: u32, output: u32, size: u32, input_lines: (u32, u32), output_lines: (u32, u32)) -> Result<bool, String> {
        let found = self.surfaces.iter().find_map(|s| {
            let Kind::Color(format) = s.kind else { return None };
            if size == 0 || !s.tiled || s.dirty.is_none() {
                return None;
            }
            let bpp = s.kind.bytes();
            let (tile, tile_row) = (64 * bpp, 8 * s.row_bytes());
            let offset = input.checked_sub(s.addr)?;
            if offset >= s.size() || !offset.is_multiple_of(tile) {
                return None;
            }
            let line = match input_lines {
                (0, _) | (_, 0) => tile_row,
                (bytes, skip) if bytes + skip == tile_row => bytes,
                _ => return None,
            };
            if offset + size > s.size() && line != tile_row {
                return None;
            }
            let start = offset % tile_row;
            if !line.is_multiple_of(tile) || !size.is_multiple_of(line) || start + line > tile_row || (line == tile_row && start != 0) {
                return None;
            }
            let (row, column) = (offset / tile_row * 8, start / tile * 8);
            let output_width = match output_lines {
                (0, _) | (_, 0) => line / bpp / 8,
                (bytes, skip) if bytes == line && skip.is_multiple_of(tile) => (bytes + skip) / bpp / 8,
                _ => return None,
            };
            Some((s.addr + row / 8 * tile_row, s.width, column, (line / bpp / 8, size / line * 8), output_width, format))
        });
        let done = match found {
            Some((addr, width, column, copy, output_width, format)) => {
                let transfer = Transfer {
                    input: addr,
                    output,
                    input_width: width,
                    input_height: copy.1,
                    output_width,
                    output_height: copy.1,
                    copy,
                    scale: (1, 1),
                    flip: false,
                    input_linear: false,
                    output_tiled: true,
                    input_format: format,
                    output_format: format,
                    column,
                };
                self.transfer_on_gpu(memory, &transfer)?
            }
            None => false,
        };
        if done {
            self.counts.copies += 1;
        } else {
            self.counts.left += 1;
            self.counts.last_left = format!("copy {input:08X} to {output:08X}, {size} bytes, lines {input_lines:?} into {output_lines:?}");
        }
        Ok(done)
    }

    /// the drawing a texture reads, and the row of it the texture starts at.
    fn texture_source(&self, texture: &DrawnTexture) -> Option<(usize, u32)> {
        let kind = Kind::Color(texture.format);
        let tile_rows = 8 * texture.width * kind.bytes();
        let end = texture.addr as u64 + (texture.height / 8 * tile_rows) as u64;
        (0..self.surfaces.len())
            .filter(|&i| {
                let s = &self.surfaces[i];
                s.kind == kind && s.tiled && !s.stale && s.width == texture.width && {
                    let offset = texture.addr.checked_sub(s.addr).filter(|offset| offset % tile_rows == 0);
                    offset.is_some_and(|offset| {
                        let row = offset / tile_rows * 8;
                        let below = s.addr as u64 + s.size() as u64;
                        row + texture.height <= s.height || (row < s.height && !self.surfaces.iter().any(|o| o.dirty.is_some() && below < o.addr as u64 + o.size() as u64 && (o.addr as u64) < end))
                    })
                }
            })
            .max_by_key(|&i| (self.surfaces[i].dirty.is_some(), self.surfaces[i].height))
            .map(|index| (index, (texture.addr - self.surfaces[index].addr) / tile_rows * 8))
    }

    /// a texture that starts with rows nothing drew and goes on into a drawing.
    fn texture_over_drawing(&self, texture: &DrawnTexture) -> Option<(usize, u32)> {
        let kind = Kind::Color(texture.format);
        let tile_rows = 8 * texture.width * kind.bytes();
        let (index, lead) = self.surfaces.iter().enumerate().find_map(|(index, s)| {
            let offset = s.addr.checked_sub(texture.addr).filter(|&offset| offset > 0 && offset % tile_rows == 0)?;
            let lead = offset / tile_rows * 8;
            let fits = s.kind == kind && s.tiled && !s.stale && s.dirty.is_some() && s.width == texture.width && lead < texture.height && texture.height <= lead + s.height;
            fits.then_some((index, lead))
        })?;
        let lead_bytes = lead / 8 * tile_rows;
        (!self.surfaces.iter().any(|s| s.dirty_overlaps(texture.addr, lead_bytes))).then_some((index, lead))
    }

    /// a texture inside rows drawings of other widths drew: each drawing and
    /// the tiles of the texture it holds, or none for rows from memory, and
    /// the drawings to write back first.
    fn retiled_sources(&self, texture: &DrawnTexture) -> Option<(Vec<(Option<usize>, i64, i64, i64)>, Vec<usize>)> {
        let kind = Kind::Color(ColorFormat::Rgba8);
        if texture.format != ColorFormat::Rgba8 || !texture.width.is_multiple_of(8) || !texture.height.is_multiple_of(8) || !crate::fast_with(crate::speedup::TILES) {
            return None;
        }
        let (tile, len) = ((64 * kind.bytes()) as i64, texture.width * texture.height * kind.bytes());
        let (across, tiles) = ((texture.width / 8) as i64, (texture.width / 8 * texture.height / 8) as i64);
        let (mut pieces, mut apart) = (Vec::new(), Vec::new());
        for (index, s) in self.surfaces.iter().enumerate().filter(|(_, s)| s.dirty_overlaps(texture.addr, len)) {
            let (first, last) = s.dirty?;
            let offset = s.addr as i64 - texture.addr as i64;
            let other_across = (s.width / 8) as i64;
            let run = across.min(other_across);
            let (from, to) = ((offset / tile + first as i64 / 8 * other_across).max(0), (offset / tile + last as i64 / 8 * other_across).min(tiles));
            let fits = s.kind == kind
                && s.tiled
                && s.width % 8 == 0
                && first % 8 == 0
                && last % 8 == 0
                && offset % tile == 0
                && (other_across % across == 0 || across % other_across == 0)
                && from % run == 0
                && to % run == 0
                && (from - offset / tile) % run == 0;
            if !fits {
                apart.push(index);
                continue;
            }
            pieces.push((Some(index), offset / tile, from, to));
        }
        if pieces.is_empty() {
            return None;
        }
        pieces.sort_by_key(|piece| piece.2);
        let mut whole = Vec::with_capacity(pieces.len() + 1);
        let mut at = 0;
        for piece in pieces.into_iter().chain([(None, 0, tiles, tiles)]) {
            if piece.2 < at {
                return None;
            }
            if piece.2 > at {
                if at % across != 0 || piece.2 % across != 0 {
                    return None;
                }
                whole.push((None, 0, at, piece.2));
            }
            if piece.0.is_some() {
                at = piece.3;
                whole.push(piece);
            }
        }
        let start = texture.addr as i64;
        let inside_memory = |s: &Surface| {
            let (from, to) = ((s.addr as i64 - start).max(0) / tile, ((s.addr as i64 + s.size() as i64 - start).min(len as i64) + tile - 1) / tile);
            whole.iter().any(|piece| piece.0.is_none() && piece.2 <= from && to <= piece.3)
        };
        apart.iter().all(|&index| inside_memory(&self.surfaces[index])).then_some((whole, apart))
    }

    /// the surface a drawn texture is the whole of, sampled where it is.
    fn whole_surface(&self, texture: &DrawnTexture) -> Option<usize> {
        let (index, row) = self.texture_source(texture)?;
        let s = &self.surfaces[index];
        (texture.format == ColorFormat::Rgba8 && s.kind == Kind::Color(ColorFormat::Rgba8) && row == 0 && s.height == texture.height).then_some(index)
    }

    pub(crate) fn holds(&self, texture: &DrawnTexture) -> bool {
        self.texture_source(texture).is_some_and(|(index, _)| self.surfaces[index].dirty.is_some()) || self.texture_over_drawing(texture).is_some() || self.retiled_sources(texture).is_some()
    }

    fn copy_of(&mut self, texture: &DrawnTexture) -> Result<TextureId, String> {
        if let Some(&copy) = self.copies.get(texture) {
            return Ok(copy);
        }
        let copy = self.gpu.create_texture(texture.width, texture.height, super::COLOR_FORMAT)?;
        self.copies.insert(*texture, copy);
        Ok(copy)
    }

    /// the copy a draw samples a drawn texture through, made again only when
    /// what it is made from changed.
    fn copy_texture<M: GpuMemory>(&mut self, memory: &mut M, texture: &DrawnTexture) -> Result<TextureId, String> {
        if !self.texture_source(texture).is_some_and(|(index, _)| self.surfaces[index].dirty.is_some()) {
            if let Some((pieces, apart)) = self.retiled_sources(texture) {
                self.write_back(memory, apart)?;
                return self.copy_retiled(memory, texture, pieces);
            }
        }
        if self.texture_source(texture).is_none() {
            if let Some((source, lead)) = self.texture_over_drawing(texture) {
                return self.copy_over_drawing(memory, texture, source, lead);
            }
        }
        let (source, row) = self.texture_source(texture).ok_or("the buffer a texture was drawn into is gone")?;
        let copy = self.copy_of(texture)?;
        let surface = &self.surfaces[source];
        let stamp = (surface.texture, surface.version, row);
        if self.copied.insert(*texture, stamp) == Some(stamp) {
            return Ok(copy);
        }
        let image = surface.texture;
        let base = surface.height as i32 - 1 - row as i32;
        self.gpu.pass(self.copier, copy, [0, 0, texture.width, texture.height], image, &copy_push(texture.format, base))?;
        Ok(copy)
    }

    fn copy_retiled<M: GpuMemory>(&mut self, memory: &mut M, texture: &DrawnTexture, pieces: Vec<(Option<usize>, i64, i64, i64)>) -> Result<TextureId, String> {
        let copy = self.copy_of(texture)?;
        let (width, across) = (texture.width, (texture.width / 8) as i64);
        let row_bytes = (width * 4) as usize;
        let (mut runs, mut rows, mut bytes) = (Vec::with_capacity(pieces.len()), Vec::new(), Vec::new());
        for (index, offset, from, to) in pieces {
            let Some(index) = index else {
                let (first, last) = ((from / across * 8) as u32, (to / across * 8) as u32);
                let start = bytes.len();
                bytes.resize(start + (last - first) as usize * row_bytes, 0);
                memory.read(texture.addr + first * row_bytes as u32, &mut bytes[start..]);
                rows.push((first, last, start));
                continue;
            };
            let s = &self.surfaces[index];
            runs.push((s.texture, s.version, (s.width / 8) as i64, s.height as i64, offset, from, to));
        }
        let version = runs.iter().fold(0, |hash: u64, run| hash.rotate_left(17) ^ run.1);
        let stamp = (runs[0].0, version, 0x8000_0000 | runs.len() as u32);
        let drawn_again = self.copied.insert(*texture, stamp) != Some(stamp);
        if !drawn_again && self.over_drawing.get(texture).is_some_and(|before| *before == bytes) {
            return Ok(copy);
        }
        for &(source, _, other_across, height, offset, from, to) in &runs {
            let run = across.min(other_across);
            // the drawing upside down, the copy the right way up
            for at in (from..to).step_by(run as usize) {
                let (x, y) = ((at - offset) % other_across * 8, (at - offset) / other_across * 8);
                let (to_x, to_y) = (at % across * 8, at / across * 8);
                let corner = |x: i64, y: i64| [x as u32, y as u32];
                self.gpu.blit(source, [corner(x, height - y - 8), corner(x + run * 8, height - y)], copy, [corner(to_x, to_y + 8), corner(to_x + run * 8, to_y)])?;
            }
        }
        for &(first, last, start) in &rows {
            let mut out = vec![0u8; (last - first) as usize * row_bytes];
            for y in first..last {
                for x in 0..width {
                    let at = start + pixel_offset(true, x, y - first, width, 4);
                    let o = ((y - first) * width + x) as usize * 4;
                    out[o..o + 4].copy_from_slice(&ColorFormat::Rgba8.decode(&bytes[at..at + 4]));
                }
            }
            self.gpu.upload(copy, [0, first, width, last - first], &out)?;
        }
        self.over_drawing.insert(*texture, bytes);
        Ok(copy)
    }

    fn copy_over_drawing<M: GpuMemory>(&mut self, memory: &mut M, texture: &DrawnTexture, source: usize, lead: u32) -> Result<TextureId, String> {
        let copy = self.copy_of(texture)?;
        let (width, height) = (texture.width, texture.height);
        let bpp = texture.format.bytes_per_pixel();
        let mut bytes = vec![0u8; (lead * width) as usize * bpp];
        memory.read(texture.addr, &mut bytes);
        let unchanged = self.over_drawing.get(texture).is_some_and(|before| *before == bytes);
        let surface = &self.surfaces[source];
        let stamp = (surface.texture, surface.version, u32::MAX - lead);
        let drawn_again = self.copied.insert(*texture, stamp) != Some(stamp);
        if unchanged && !drawn_again {
            return Ok(copy);
        }
        let (image, base) = (surface.texture, surface.height as i32 - 1 + lead as i32);
        self.gpu.pass(self.copier, copy, [0, lead, width, height - lead], image, &copy_push(texture.format, base))?;
        let mut rows = vec![0u8; (lead * width * 4) as usize];
        for y in 0..lead {
            for x in 0..width {
                let at = pixel_offset(true, x, y, width, bpp as u32);
                let out = ((y * width + x) * 4) as usize;
                rows[out..out + 4].copy_from_slice(&texture.format.decode(&bytes[at..at + bpp]));
            }
        }
        self.gpu.upload(copy, [0, 0, width, lead], &rows)?;
        self.over_drawing.insert(*texture, bytes);
        Ok(copy)
    }

    /// the drawing a screen shows, as the GLES renderer finds it.
    pub(crate) fn screen(&mut self, addr: u32, (width, height): (u32, u32), stride: u32, format: ColorFormat, guest: &[u8]) -> Option<ScreenRef> {
        let row_bytes = stride * Kind::Color(format).bytes();
        let s = self.surfaces.iter().find(|s| {
            s.kind == Kind::Color(format)
                && !s.tiled
                && s.width == stride
                && stride >= width
                && addr >= s.addr
                && (addr - s.addr).is_multiple_of(row_bytes)
                && (addr - s.addr) / row_bytes + height <= s.height
                && s.screen_batch > 0
        })?;
        let first = (addr - s.addr) / row_bytes;
        let shown = s.shadow.get((first * row_bytes) as usize..((first + height) * row_bytes) as usize);
        if s.dirty.is_none() && !shown.is_some_and(|shown| same(guest, shown)) {
            return None;
        }
        Some(ScreenRef { addr: s.addr, size: (s.width, s.height), format, batch: s.screen_batch, rows: (first, height), columns: width })
    }

    /// has the GPU turn a screen's picture upright into a readback buffer.
    fn take(&mut self, screen: ScreenRef, readback: usize) -> Result<bool, String> {
        let (width, height) = screen.size;
        let Some(index) = self.surfaces.iter().position(|s| s.addr == screen.addr && s.width == width && s.height == height && s.kind == Kind::Color(screen.format) && !s.tiled) else {
            return Ok(false);
        };
        let upright = match self.surfaces[index].upright {
            Some(texture) => texture,
            None => {
                let texture = self.gpu.create_texture(height, width, super::COLOR_FORMAT)?;
                self.surfaces[index].upright = Some(texture);
                texture
            }
        };
        let source = self.surfaces[index].texture;
        self.gpu.pass(self.turner, upright, [0, 0, height, width], source, &[height, width])?;
        self.gpu.fill_readback(readback, upright)?;
        Ok(true)
    }

    fn pixels(&mut self, slot: Slot) -> Result<Option<(Arc<Vec<u8>>, ScreenRef)>, String> {
        let Some(screen) = slot.screen else { return Ok(None) };
        let Some(mut pixels) = self.gpu.read_readback(slot.readback)? else { return Ok(None) };
        pixels.truncate((screen.size.0 * screen.size.1 * 4) as usize);
        Ok(Some((crop(Arc::new(pixels), screen), screen)))
    }

    /// the picture for a screen's panel: the one taken a presentation ago,
    /// which the GPU is done with, while this one is being taken.
    pub(crate) fn show(&mut self, index: usize, screen: ScreenRef) -> Result<Option<(Arc<Vec<u8>>, ScreenRef)>, String> {
        self.counts.screens += 1;
        let turn = self.turn[index];
        self.turn[index] ^= 1;
        let now = self.screens[index][turn];
        let taken = self.take(screen, now.readback)?;
        self.screens[index][turn].screen = taken.then_some(screen);
        match self.pixels(self.screens[index][turn ^ 1])? {
            Some(before) => Ok(Some(before)),
            None => self.pixels(self.screens[index][turn]),
        }
    }

    pub(crate) fn picture(&mut self, screen: ScreenRef) -> Result<Option<Picture>, String> {
        if !self.take(screen, self.at_once.readback)? {
            return Ok(None);
        }
        let slot = Slot { screen: Some(screen), ..self.at_once };
        Ok(self.pixels(slot)?.map(|(pixels, _)| (pixels, 1)))
    }

    /// hands what is recorded to the GPU and says now and then where the
    /// time went.
    pub(crate) fn submit(&mut self) -> Result<(), String> {
        self.gpu.flush()?;
        let since = *self.counts.since.get_or_insert_with(Instant::now);
        let seconds = since.elapsed().as_secs_f64();
        if seconds < 5.0 {
            return Ok(());
        }
        self.gpu.save_cache();
        let (made, took, longest) = std::mem::take(&mut self.gpu.compiled);
        if made > 0 {
            log::info!("vk2: {made} pipelines compiled, {:.1} s of compiling, the longest {:.1} s", took.as_secs_f32(), longest.as_secs_f32());
        }
        let (passes, pixels) = std::mem::take(&mut self.gpu.passes_begun);
        let mut ended: Vec<_> = self.gpu.passes_ended.drain().collect();
        ended.sort_by_key(|&(_, times)| std::cmp::Reverse(times));
        let ended: Vec<String> = ended.iter().map(|(why, times)| format!("{why} x{times}")).collect();
        log::info!(
            "vk2: {passes} passes over {:.1} Mpixel, {} screens shown, ended by {}; of {} draws testing depth {} write it in the shader and {} discard",
            pixels as f64 / 1e6,
            self.counts.screens,
            ended.join(", "),
            self.counts.tested,
            self.counts.deep,
            self.counts.holed,
        );
        let (compiling, oldest) = self.gpu.compiling();
        if compiling > 0 {
            log::info!("vk2: {compiling} pipelines compiling, the oldest for {oldest:.0} s");
        }
        let (waited, waits) = std::mem::take(&mut self.gpu.waited);
        let mut written: Vec<_> = self.counts.written.drain().collect();
        written.sort_by_key(|&(_, (_, time))| std::cmp::Reverse(time));
        let written: Vec<String> = written.iter().map(|(why, (times, time))| format!("{why} {:.0}% x{times}", time.as_secs_f64() / seconds * 100.0)).collect();
        log::info!(
            "vk2 in {seconds:.1} s: {} draws ({} placed by the CPU, {} refused), {} transfers and {} copies on the GPU, {} left to the CPU; waited for the GPU {:.0}% x{waits}; written back: {}; {} surfaces {}",
            self.counts.draws,
            self.counts.placed,
            self.counts.refused,
            self.counts.transfers,
            self.counts.copies,
            self.counts.left,
            waited.as_secs_f64() / seconds * 100.0,
            written.join(", "),
            self.surfaces.len(),
            self.counts.last_left,
        );
        self.counts = Counts { since: Some(Instant::now()), ..Default::default() };
        Ok(())
    }

    /// a fill of exactly a surface with one value, in fast mode, clears it on
    /// the GPU alone and leaves the memory to its next write back.
    pub(crate) fn fill_only(&mut self, addr: u32, len: u32, pattern: &[u8]) -> Result<bool, String> {
        if !crate::fast_with(crate::speedup::CLEARS) {
            return Ok(false);
        }
        let Some(index) = self.surfaces.iter().position(|s| s.addr == addr && s.size() == len) else { return Ok(false) };
        let bpp = self.surfaces[index].kind.bytes() as usize;
        if !bpp.is_multiple_of(pattern.len()) {
            return Ok(false);
        }
        let pixel: Vec<u8> = pattern.iter().copied().cycle().take(bpp).collect();
        self.clear(index, &pixel)?;
        let surface = &mut self.surfaces[index];
        surface.drew((0, surface.height));
        surface.checked = false;
        // what the surfaces inside the fill drew before it is gone
        let end = addr as u64 + len as u64;
        for (other, s) in self.surfaces.iter_mut().enumerate() {
            if other != index && s.addr >= addr && s.addr as u64 + s.size() as u64 <= end {
                s.dirty = None;
            }
        }
        Ok(true)
    }

    pub(crate) fn before_overwrite<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        let end = addr as u64 + len as u64;
        for s in &mut self.surfaces {
            let Some((start, stop)) = s.dirty else { continue };
            let (from, to) = (s.addr as u64 + (start * s.row_bytes()) as u64, s.addr as u64 + (stop * s.row_bytes()) as u64);
            if addr as u64 <= from && to <= end {
                s.dirty = None;
                s.shadow = Vec::new();
            }
        }
        self.sync(memory, addr, len)
    }

    fn clear(&mut self, index: usize, pixel: &[u8]) -> Result<(), String> {
        self.surfaces[index].version += 1;
        let s = &self.surfaces[index];
        match s.kind {
            Kind::Color(format) => {
                let color = format.decode(pixel).map(|c| c as f32 / 255.0);
                self.gpu.set_target(Some(s.texture), None);
                self.gpu.clear(Some(color), None)
            }
            Kind::Depth(bytes) => {
                let (depth, stencil) = depth_of(pixel);
                self.gpu.set_target(None, Some(s.texture));
                self.gpu.clear(None, Some((depth as f32 / 0xFF_FFFF as f32, (bytes == 4).then_some(stencil as u32))))
            }
        }
    }

    /// a fill of memory: surfaces wholly inside it are cleared to it.
    pub(crate) fn filled(&mut self, addr: u32, bytes: &[u8]) -> Result<(), String> {
        let end = addr as u64 + bytes.len() as u64;
        for index in 0..self.surfaces.len() {
            let surface = &self.surfaces[index];
            if !surface.overlaps(addr, bytes.len() as u32) {
                continue;
            }
            let size = surface.size() as usize;
            if surface.addr < addr || surface.addr as u64 + size as u64 > end {
                self.surfaces[index].checked = false;
                continue;
            }
            let filled = &bytes[(surface.addr - addr) as usize..][..size];
            let bpp = surface.kind.bytes() as usize;
            if filled.iter().take(12).enumerate().any(|(i, &b)| b != filled[i % bpp]) {
                (self.surfaces[index].dirty, self.surfaces[index].checked) = (None, false);
                continue;
            }
            self.clear(index, &filled[..bpp])?;
            let surface = &mut self.surfaces[index];
            surface.shadow = filled.to_vec();
            (surface.dirty, surface.checked) = (None, false);
        }
        Ok(())
    }

    pub(crate) fn before_fill<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32, _width: u32) -> Result<(), String> {
        let end = addr as u64 + len as u64;
        let partial = (0..self.surfaces.len())
            .filter(|&i| {
                let s = &self.surfaces[i];
                s.dirty_overlaps(addr, len) && (s.addr < addr || s.addr as u64 + s.size() as u64 > end)
            })
            .collect();
        self.write_back(memory, partial)
    }

    pub(crate) fn flush<M: GpuMemory>(&mut self, memory: &mut M) -> Result<(), String> {
        let dirty = (0..self.surfaces.len()).filter(|&i| self.surfaces[i].dirty.is_some()).collect();
        self.write_back(memory, dirty)?;
        self.end_batch();
        self.gpu.flush()
    }

    pub(crate) fn sync<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        let dirty = (0..self.surfaces.len()).filter(|&i| self.surfaces[i].dirty_overlaps(addr, len)).collect();
        self.write_back(memory, dirty)?;
        self.surfaces.iter_mut().filter(|s| s.overlaps(addr, len)).for_each(|s| s.checked = false);
        Ok(())
    }
}

/// a depth and stencil sample of memory as 24 bits of depth and the stencil.
fn depth_of(bytes: &[u8]) -> (u32, u8) {
    match *bytes {
        [low, high] => (((u16::from_le_bytes([low, high]) as u64 * 0xFF_FFFF + 0x7FFF) / 0xFFFF) as u32, 0),
        [a, b, c] => (u32::from_le_bytes([a, b, c, 0]), 0),
        [a, b, c, stencil] => (u32::from_le_bytes([a, b, c, 0]), stencil),
        _ => (0, 0),
    }
}

/// the copy pass's constants: the levels a format keeps, the source row the
/// copy's first reads, and whether the alpha is left out.
fn copy_push(format: ColorFormat, base: i32) -> [u32; 6] {
    let levels: [f32; 4] = match format {
        ColorFormat::Rgba8 | ColorFormat::Rgb8 => [255.0; 4],
        ColorFormat::Rgb565 => [31.0, 63.0, 31.0, 255.0],
        ColorFormat::Rgb5A1 => [31.0, 31.0, 31.0, 1.0],
        ColorFormat::Rgba4 => [15.0; 4],
    };
    let [a, b, c, d] = levels.map(f32::to_bits);
    [a, b, c, d, base as u32, matches!(format, ColorFormat::Rgb8 | ColorFormat::Rgb565) as u32]
}
