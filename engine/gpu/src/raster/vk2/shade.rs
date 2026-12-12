//! vertices the GPU shades: the game's vertex programs translated on a thread
//! of their own, their block, and the fetched arrays bound as vertex buffers.

use super::{Array, Blob, Gpu, SHADING_WORDS};
use crate::device::SharedDevice;
use crate::raster::host::{Input, Shading};
use crate::raster::vulkan::{fetch_code, find_fetch_formats, plain_multiplies, FETCH_FORMATS};
use crate::raster::DepthMap;
use crate::shader::glsl_vk::{self, SEMANTICS};
use crate::shader::{Program, INPUT_REGISTERS};
use ash::vk;
use std::collections::HashMap;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

type Key = (u64, u32, [u32; SEMANTICS]);

enum Made {
    Pending,
    Failed,
    Module(vk::ShaderModule),
}

pub(super) struct Shaders {
    translated: HashMap<Key, Made>,
    jobs: Sender<(Key, Arc<Program>)>,
    done: Receiver<(Key, Result<Vec<u32>, String>)>,
}

/// what a draw's vertices are fed to the GPU as.
pub(super) struct Vertices {
    pub(super) module: vk::ShaderModule,
    pub(super) block: Vec<u8>,
    pub(super) arrays: Vec<(Array, usize, u64)>,
    /// each array's bytes, and whether they stay the same
    bytes: Vec<(Arc<[u8]>, bool)>,
}

/// read by the registers no array feeds
static NOTHING: [u8; 16] = [0; 16];

impl Vertices {
    pub(super) fn blobs(&self) -> Vec<Blob<'_>> {
        self.bytes.iter().map(|(bytes, kept)| if *kept { Blob::Kept(bytes) } else { Blob::Bytes(bytes) }).chain([Blob::Bytes(&NOTHING)]).collect()
    }
}

/// indices as the GPU reads them, two bytes each where they fit.
pub(super) fn indices(indices: &[u32]) -> (Vec<u8>, vk::IndexType) {
    if indices.iter().fold(0, |all, &index| all | index) <= 0xFFFF {
        (indices.iter().flat_map(|&i| (i as u16).to_le_bytes()).collect(), vk::IndexType::UINT16)
    } else {
        (indices.iter().flat_map(|&i| i.to_le_bytes()).collect(), vk::IndexType::UINT32)
    }
}

impl Shaders {
    pub(super) fn new(shared: &SharedDevice) -> Result<Shaders, String> {
        find_fetch_formats(&shared.instance, shared.physical);
        let (jobs, queued) = channel::<(Key, Arc<Program>)>();
        let (made, done) = channel();
        std::thread::Builder::new()
            .name("vk2-shaders".into())
            .spawn(move || {
                for (key, program) in queued {
                    // a panic is a bug in the translation, the CPU covers for it
                    let words = std::panic::catch_unwind(|| glsl_vk::translate(&program, key.1, &key.2, true))
                        .unwrap_or_else(|_| Err("the translation panicked".to_owned()))
                        .map(|source| if crate::fast_with(crate::speedup::PLAIN_MATH) { plain_multiplies(&source) } else { source })
                        .and_then(|source| glsl_vk::compile(&source.replace("binding = 6) readonly buffer Shading", "binding = 8) readonly buffer Shading")));
                    if made.send((key, words)).is_err() {
                        break;
                    }
                }
            })
            .map_err(|error| error.to_string())?;
        Ok(Shaders { translated: HashMap::new(), jobs, done })
    }

    /// the module of a program, once the thread has made it.
    fn module(&mut self, gpu: &mut Gpu, shading: &Shading) -> Result<vk::ShaderModule, String> {
        while let Ok((key, words)) = self.done.try_recv() {
            let made = match words.and_then(|words| gpu.module_words(&words)) {
                Ok(module) => Made::Module(module),
                Err(error) => {
                    log::warn!("a vertex program stays on the CPU, {error}");
                    Made::Failed
                }
            };
            self.translated.insert(key, made);
        }
        let key = (shading.unit.fingerprint(), shading.unit.entry_point, shading.semantics);
        let made = self.translated.entry(key).or_insert_with(|| match shading.unit.prepared() {
            Some(program) if self.jobs.send((key, program.clone())).is_ok() => Made::Pending,
            _ => Made::Failed,
        });
        match made {
            Made::Module(module) => Ok(*module),
            Made::Pending => Err("a vertex program is being translated".to_owned()),
            Made::Failed => Err("a vertex program stays on the CPU".to_owned()),
        }
    }

    pub(super) fn vertices(&mut self, gpu: &mut Gpu, shading: &Shading, depth_map: DepthMap) -> Result<Vertices, String> {
        let fetched = shading.fetched.ok_or("only fetched arrays go to the GPU")?;
        let formats = FETCH_FORMATS.get().ok_or("the GPU can't fetch the vertex formats")?;
        let module = self.module(gpu, shading)?;
        let unit = shading.unit;
        let read = unit.inputs_read();
        let mut attributes = [[0u32; 4]; INPUT_REGISTERS];
        let mut defaults = [crate::shader::ZERO; INPUT_REGISTERS];
        let mut arrays = Vec::new();
        for register in (0..INPUT_REGISTERS).filter(|r| read & (1 << r) != 0) {
            let location = register as u32;
            match fetched.inputs[register] {
                Input::Constant(value) => {
                    defaults[register] = value;
                    let layout = Array { stride: 0, attributes: vec![(location, vk::Format::R32G32B32A32_SFLOAT, 0)] };
                    arrays.push((layout, fetched.arrays.len(), 0));
                }
                Input::Array { array, offset, ty, count } => {
                    let stride = fetched.arrays[array].stride;
                    let size = match ty {
                        3 => 4,
                        2 => 2,
                        _ => 1,
                    };
                    if ty > 3 || count == 0 || count > 4 || offset % size != 0 || stride % size != 0 || stride > 2048 {
                        return Err("an attribute sits where the GPU can't read it".to_owned());
                    }
                    defaults[register] = [0.0, 0.0, 0.0, 1.0];
                    attributes[register] = [0, stride, offset | ty << 8 | count << 16, 0];
                    let format = formats[fetch_code(ty, count) as usize];
                    let layout = Array { stride, attributes: vec![(location, format, 0)] };
                    arrays.push((layout, array, offset as u64));
                }
            }
        }
        let mut words = Vec::with_capacity(SHADING_WORDS);
        words.extend(unit.float_uniforms.as_flattened().iter().map(|value| value.to_bits()));
        for [count, start, step, _] in unit.int_uniforms {
            words.extend([count as u32, start as u32, step as i8 as u32, 0]);
        }
        words.extend([unit.bool_uniforms as u32, unit.entry_point, 0, 0]);
        words.extend(shading.semantics);
        words.extend([depth_map.scale.to_bits(), depth_map.offset.to_bits(), 0, 0]);
        let (x, y, width, height) = shading.viewport;
        words.extend([x, y, width, height].map(f32::to_bits));
        words.extend_from_slice(attributes.as_flattened());
        words.extend(defaults.as_flattened().iter().map(|value| value.to_bits()));
        Ok(Vertices {
            module,
            block: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            arrays,
            bytes: fetched.arrays.iter().map(|array| (array.bytes.clone(), !array.changed)).collect(),
        })
    }
}
