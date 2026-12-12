//! the renderer behind the rasterizer, after the GLES one: the console's
//! buffers as surfaces kept against guest memory, its textures, and draws.
//! so far it draws what the CPU shaded and placed, and leaves transfers,
//! texture copies and the screens to the CPU.

use super::pica::{self, Units};
use super::{Array, Draw as Call, Gpu, ProgramId, State, TextureId, CONSTANTS, UNITS};
use crate::device::SharedDevice;
use crate::format::{morton_offset, ColorFormat};
use crate::raster::gles::{store_rows, Gles};
use crate::raster::host::{Draw, Geometry};
use crate::raster::{BoundTexture, Wrap};
use crate::{GpuMemory, Picture, ScreenRef};
use ash::vk;
use std::collections::HashMap;
use std::sync::Arc;

const VERTEX: &[u8] = include_bytes!("../../../shaders/vk/raster.vert.spv");
const FRAGMENT: &[u8] = include_bytes!("../../../shaders/vk2/raster.frag.spv");
const FRAGMENT_DEPTH: &[u8] = include_bytes!("../../../shaders/vk2/raster_depth.frag.spv");
const TABLES_SIZE: usize = (24 * 256 + 3 * crate::proctex::MAP_ENTRIES + 4 * crate::proctex::COLOR_ENTRIES + crate::fog::ENTRIES) * 8;
/// batches a texture nothing drew with is kept for
const TEXTURE_KEEP_FLUSHES: u64 = 600;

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
    /// what guest memory held when the two were last alike
    shadow: Vec<u8>,
    checked: bool,
    /// rows of memory drawn and not yet written back
    dirty: Option<(u32, u32)>,
}

impl Surface {
    fn size(&self) -> u32 {
        self.width * self.height * self.kind.bytes()
    }

    fn row_bytes(&self) -> u32 {
        self.width * self.kind.bytes()
    }

    fn overlaps(&self, addr: u32, len: u32) -> bool {
        addr < self.addr + self.size() && self.addr < addr + len
    }

    fn dirty_overlaps(&self, addr: u32, len: u32) -> bool {
        self.dirty.is_some_and(|(start, end)| addr < self.addr + end * self.row_bytes() && self.addr + start * self.row_bytes() < addr + len)
    }

    fn drew(&mut self, (start, end): (u32, u32)) {
        let rows = ((start / 8 * 8).min(self.height), end.div_ceil(8).saturating_mul(8).min(self.height));
        self.dirty = Some(self.dirty.map_or(rows, |(from, to)| (from.min(rows.0), to.max(rows.1))));
    }
}

struct Cached {
    texture: TextureId,
    /// held so no other texels take their address
    texels: Arc<[[u8; 4]]>,
    used: u64,
}

pub(crate) struct Renderer {
    gpu: Gpu,
    logic_ops: bool,
    vertex: vk::ShaderModule,
    fragment: [vk::ShaderModule; 2],
    programs: HashMap<[u32; CONSTANTS], ProgramId>,
    surfaces: Vec<Surface>,
    textures: HashMap<usize, Cached>,
    flushes: u64,
    words: Vec<u32>,
    tables: Vec<u8>,
    tables_id: u64,
    tables_of: Option<(u64, u64, u64)>,
}

impl Renderer {
    pub(crate) fn new(shared: Arc<SharedDevice>) -> Result<Renderer, String> {
        let logic_ops = shared.logic_ops;
        let mut gpu = Gpu::new(shared)?;
        let vertex = gpu.module(VERTEX)?;
        let fragment = [gpu.module(FRAGMENT)?, gpu.module(FRAGMENT_DEPTH)?];
        Ok(Renderer {
            gpu,
            logic_ops,
            vertex,
            fragment,
            programs: HashMap::new(),
            surfaces: Vec::new(),
            textures: HashMap::new(),
            flushes: 0,
            words: Vec::new(),
            tables: vec![0; TABLES_SIZE],
            tables_id: 0,
            tables_of: None,
        })
    }

    fn taller(&self, addr: u32, kind: Kind, width: u32, height: u32) -> u32 {
        self.surfaces.iter().filter(|s| s.addr == addr && s.kind == kind && s.width == width).map(|s| s.height).fold(height, u32::max)
    }

    /// the surface of a buffer, holding what memory or its own draws left.
    fn surface<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, (width, height): (u32, u32), kind: Kind) -> Result<usize, String> {
        let found = self.surfaces.iter().position(|s| s.addr == addr && s.width == width && s.height == height && s.kind == kind);
        let index = match found {
            Some(index) => index,
            None => {
                let format = match kind {
                    Kind::Color(_) => super::COLOR_FORMAT,
                    Kind::Depth(_) => self.gpu.depth_format,
                };
                let texture = self.gpu.create_texture(width, height, format)?;
                self.surfaces.push(Surface { texture, addr, width, height, kind, shadow: Vec::new(), checked: false, dirty: None });
                self.surfaces.len() - 1
            }
        };
        if self.surfaces[index].checked {
            return Ok(index);
        }
        let size = self.surfaces[index].size();
        // what others drew there goes to memory first
        let others: Vec<usize> = (0..self.surfaces.len()).filter(|&i| i != index && self.surfaces[i].dirty_overlaps(addr, size)).collect();
        if !others.is_empty() {
            self.write_back(memory, others)?;
        }
        let mut bytes = vec![0; size as usize];
        memory.read(addr, &mut bytes);
        if bytes != self.surfaces[index].shadow {
            self.upload(index, &bytes)?;
            self.surfaces[index].shadow = bytes;
        }
        self.surfaces[index].checked = true;
        Ok(index)
    }

    /// puts memory's rows into a surface, all but those drawn since.
    fn upload(&mut self, index: usize, bytes: &[u8]) -> Result<(), String> {
        let s = &self.surfaces[index];
        let (width, height, kind, texture) = (s.width, s.height, s.kind, s.texture);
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
                    let staging: Vec<u8> = places.flat_map(|(x, y)| format.decode(&bytes[morton_offset(x, y, width, bpp as u32) as usize..][..bpp])).collect();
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
        for index in dirty {
            let s = &self.surfaces[index];
            let (width, height, kind, addr, texture) = (s.width, s.height, s.kind, s.addr, s.texture);
            let Some((first, last)) = s.dirty else { continue };
            let row = s.row_bytes() as usize;
            let (from, to) = (first as usize * row, last as usize * row);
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
                        ColorFormat::Rgba8 => store_rows::<4>(&data, &mut bytes, width, height, true, rows, |p| [p[3], p[2], p[1], p[0]]),
                        ColorFormat::Rgb8 => store_rows::<3>(&data, &mut bytes, width, height, true, rows, |p| [p[2], p[1], p[0]]),
                        _ => store_rows::<2>(&data, &mut bytes, width, height, true, rows, |p| {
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
            let keep = flushes - cached.used < TEXTURE_KEEP_FLUSHES && Arc::strong_count(&cached.texels) > 1;
            if !keep {
                gpu.delete_texture(cached.texture);
            }
            keep
        });
    }

    fn texture(&mut self, bound: &BoundTexture) -> Result<TextureId, String> {
        let key = Arc::as_ptr(&bound.texels) as *const u8 as usize;
        if let Some(cached) = self.textures.get_mut(&key) {
            cached.used = self.flushes;
            return Ok(cached.texture);
        }
        let texture = self.gpu.create_texture(bound.width, bound.height, super::COLOR_FORMAT)?;
        let texels = &bound.texels[..(bound.width * bound.height) as usize];
        self.gpu.upload(texture, [0, 0, bound.width, bound.height], texels.as_flattened())?;
        self.textures.insert(key, Cached { texture, texels: bound.texels.clone(), used: self.flushes });
        Ok(texture)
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
        self.tables.extend(parts.into_iter().flatten().flat_map(|value| value.to_le_bytes()));
        self.tables.resize(TABLES_SIZE, 0);
        self.tables_id += 1;
    }

    pub(crate) fn draw<M: GpuMemory>(&mut self, memory: &mut M, draw: &Draw) -> Result<(), String> {
        let Geometry::Triangles(triangles) = draw.geometry else { return Err("only triangles the CPU placed so far".to_owned()) };
        let [left, bottom, right, top] = draw.scissor;
        let (left, bottom) = (left.max(0), bottom.max(0));
        let (right, top) = (right.min(draw.width as i32), top.min(draw.height as i32));
        if triangles.is_empty() || right <= left || top <= bottom {
            return Ok(());
        }
        let rows = ((draw.height as i32 - top) as u32, (draw.height as i32 - bottom) as u32);
        let height = self.taller(draw.target, Kind::Color(draw.format), draw.width, draw.height);
        let height = match draw.depth {
            Some((addr, bytes)) if self.taller(addr, Kind::Depth(bytes), draw.width, draw.height) != height => draw.height,
            _ => height,
        };
        let raise = (height - draw.height) as i32;
        let (color, depth) = loop {
            let size = (draw.width, height);
            let color = self.surface(memory, draw.target, size, Kind::Color(draw.format))?;
            let depth = match draw.depth {
                Some((addr, bytes)) => Some(self.surface(memory, addr, size, Kind::Depth(bytes))?),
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
            textures[unit] = Some((self.texture(texture)?, sampler));
            units.enabled |= 1 << unit;
        }
        if draw.lighting.is_some() || draw.proctex || draw.fog {
            self.upload_tables(draw);
        }

        let r = draw.registers;
        let depth_map = draw.depth_map;
        let (writes_depth, depth_range) = pica::depth_range(&depth_map, false);
        pica::uniforms(r, units, &depth_map, false, draw.lighting, &mut self.words);
        let constants = pica::constants(r, units, &depth_map, false, writes_depth, &self.words, draw.lighting.is_some(), false);
        let program = match self.programs.get(&constants) {
            Some(&program) => program,
            None => {
                let program = self.gpu.program(self.vertex, self.fragment[writes_depth as usize], constants);
                self.programs.insert(constants, program);
                program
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
            cull: vk::CullModeFlags::NONE,
            front_ccw: true,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            viewport: [0.0, raise as f32, draw.width as f32, draw.height as f32],
            scissor: [left, bottom + raise, right - left, top - bottom],
            depth_range,
        };
        if output.color_mask != 0 {
            self.surfaces[color].drew(rows);
        }
        if let Some(depth) = depth {
            if output.depth.is_some_and(|(_, write)| write) || output.stencil.is_some_and(|stencil| stencil.write_mask != 0) {
                self.surfaces[depth].drew(rows);
            }
        }

        let vertices = Gles::triangles(triangles, (draw.width as f32, draw.height as f32), depth_map);
        let layout = Array { stride: 96, attributes: (0..6).map(|i| (i, vk::Format::R32G32B32A32_SFLOAT, i * 16)).collect() };
        let uniforms: Vec<u8> = self.words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.gpu.set_target(Some(self.surfaces[color].texture), depth.map(|depth| self.surfaces[depth].texture));
        self.gpu.draw(&Call {
            program,
            state: &state,
            arrays: &[(layout, &vertices)],
            indices: None,
            count: (triangles.len() * 3) as u32,
            textures,
            uniforms: &uniforms,
            tables: &self.tables,
            tables_id: self.tables_id,
        })
    }

    /// the CPU reads the screens from memory, where its transfers put them.
    pub(crate) fn screen(&mut self, _addr: u32, _size: (u32, u32), _stride: u32, _format: ColorFormat, _guest: &[u8]) -> Option<ScreenRef> {
        None
    }

    pub(crate) fn picture(&mut self, _screen: ScreenRef) -> Result<Option<Picture>, String> {
        Ok(None)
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
            let (texture, kind) = (surface.texture, surface.kind);
            if filled.iter().take(12).enumerate().any(|(i, &b)| b != filled[i % bpp]) {
                (self.surfaces[index].dirty, self.surfaces[index].checked) = (None, false);
                continue;
            }
            match kind {
                Kind::Color(format) => {
                    let color = format.decode(&filled[..bpp]).map(|c| c as f32 / 255.0);
                    self.gpu.set_target(Some(texture), None);
                    self.gpu.clear(Some(color), None)?;
                }
                Kind::Depth(_) => {
                    let (depth, stencil) = depth_of(&filled[..bpp]);
                    self.gpu.set_target(None, Some(texture));
                    self.gpu.clear(None, Some((depth as f32 / 0xFF_FFFF as f32, (bpp == 4).then_some(stencil as u32))))?;
                }
            }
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
