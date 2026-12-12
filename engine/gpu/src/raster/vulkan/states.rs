//! the translated vertex shaders and pipelines a game drew with, kept in its
//! data folder and made again as it starts, so what was seen once doesn't
//! build while it is being drawn.

use super::{generic, Hardware, Job, LogicOp, PipelineKey, ProgramKey, Translation, VertexStage, FRAGMENT_CONSTANTS, SEMANTICS};
use crate::shader::INPUT_REGISTERS;
use ash::vk;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const MAGIC: &[u8; 4] = b"ZKVS";
/// to be raised when the translation of vertex shaders changes, what an older one made being wrong
const VERSION: u32 = 1;
/// how long after the last write what's new goes to disk
const WRITE_EVERY: Duration = Duration::from_secs(10);

pub(super) struct States {
    path: PathBuf,
    /// the file as it is to be
    bytes: Vec<u8>,
    programs: HashSet<ProgramKey>,
    /// each module's number, that of the first program recorded w/ it
    modules: HashMap<vk::ShaderModule, u32>,
    pipelines: HashSet<PipelineKey>,
    count: u32,
    changed: bool,
    written: Instant,
}

/// what the translation in use depends on
fn flags() -> u32 {
    super::FETCH_FORMATS.get().is_some() as u32 | (crate::fast_with(crate::speedup::PLAIN_MATH) as u32) << 1
}

impl States {
    /// the game's, none w/o a data folder, w/ ZAKURO_PRECOMPILE=0 or on a path that draws wait on
    fn open() -> Option<(States, Vec<u8>)> {
        if std::env::var("ZAKURO_PRECOMPILE").is_ok_and(|v| v == "0") {
            return None;
        }
        let path = PathBuf::from(std::env::var_os("ZAKURO_DATA")?).join("vulkan-states.bin");
        let old = std::fs::read(&path).unwrap_or_default();
        let mut bytes = MAGIC.to_vec();
        bytes.extend(VERSION.to_le_bytes());
        bytes.extend(flags().to_le_bytes());
        // what another translation left is of no use
        let old = old.strip_prefix(bytes.as_slice()).map(<[u8]>::to_vec).unwrap_or_default();
        let states = States {
            path,
            bytes,
            programs: HashSet::new(),
            modules: HashMap::new(),
            pipelines: HashSet::new(),
            count: 0,
            changed: false,
            written: Instant::now(),
        };
        Some((states, old))
    }

    fn append(&mut self, tag: u8, payload: &[u8]) {
        self.bytes.push(tag);
        self.bytes.extend((payload.len() as u32).to_le_bytes());
        self.bytes.extend_from_slice(payload);
        self.changed = true;
    }

    pub(super) fn program(&mut self, key: ProgramKey, words: &[u32], module: vk::ShaderModule) {
        if !self.programs.insert(key) {
            return;
        }
        let mut payload = key.0.to_le_bytes().to_vec();
        payload.extend(key.1.to_le_bytes());
        payload.extend(key.2.iter().chain(words).flat_map(|word| word.to_le_bytes()));
        self.append(b'M', &payload);
        self.modules.entry(module).or_insert(self.count);
        self.count += 1;
    }

    pub(super) fn pipeline(&mut self, key: &PipelineKey) {
        // the generic ones are made at every start as it is
        if key.fragment == generic(&key.fragment) {
            return;
        }
        let vertex = match key.vertex {
            VertexStage::Placed => 0,
            VertexStage::Interpreted => 1,
            VertexStage::Translated(module) => match self.modules.get(&module) {
                Some(&number) => number + 2,
                None => return,
            },
        };
        if !self.pipelines.insert(*key) {
            return;
        }
        let logic_op = key.logic_op.map_or(u32::MAX, |op| op as u32);
        let head = [vertex, key.blend.is_some() as u32, key.blend.unwrap_or(0), logic_op, key.mask, key.depth as u32];
        let mut payload: Vec<u8> = head.iter().flat_map(|word| word.to_le_bytes()).collect();
        payload.extend(key.fetch);
        payload.extend(key.fragment.iter().flat_map(|word| word.to_le_bytes()));
        self.append(b'P', &payload);
    }

    /// writes what's new once it's been a while, on a thread of its own, or now if asked to
    pub(super) fn keep(&mut self, now: bool) {
        if !self.changed || (!now && self.written.elapsed() < WRITE_EVERY) {
            return;
        }
        (self.changed, self.written) = (false, Instant::now());
        let (path, bytes) = (self.path.clone(), self.bytes.clone());
        let write = move || {
            let new = path.with_extension("new");
            if let Err(error) = std::fs::write(&new, bytes).and_then(|()| std::fs::rename(&new, &path)) {
                log::warn!("could not keep the Vulkan shader list, {error}");
            }
        };
        match now {
            true => write(),
            false => drop(std::thread::Builder::new().name("shader list".into()).spawn(write)),
        }
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|&word| u32::from_le_bytes(word)).collect()
}

impl Hardware {
    /// makes what the game drew with before: its modules here, the pipelines the disk cache has
    /// here too, the rest on the compiler threads when they have nothing a draw waits for
    pub(super) fn prepare_states(&mut self) {
        if self.waits {
            return;
        }
        let Some((states, old)) = States::open() else { return };
        self.states = Some(states);
        let started = Instant::now();
        let mut modules: Vec<Option<vk::ShaderModule>> = Vec::new();
        let (mut made, mut queued) = (0, 0);
        let mut rest = old.as_slice();
        while let Some((&tag, after)) = rest.split_first() {
            let Some((len, after)) = after.split_first_chunk::<4>() else { break };
            let Some((payload, after)) = after.split_at_checked(u32::from_le_bytes(*len) as usize) else { break };
            rest = after;
            match tag {
                b'M' if payload.len() > 12 + SEMANTICS * 4 + 20 => {
                    let fingerprint = u64::from_le_bytes(payload[..8].try_into().unwrap_or_default());
                    let entry = u32::from_le_bytes(payload[8..12].try_into().unwrap_or_default());
                    let tail = words(&payload[12..]);
                    let mut semantics = [0; SEMANTICS];
                    semantics.copy_from_slice(&tail[..SEMANTICS]);
                    let code = &tail[SEMANTICS..];
                    // SPIR-V begins w/ its magic number
                    let info = vk::ShaderModuleCreateInfo::default().code(code);
                    // safe bc the words are SPIR-V this renderer made and kept
                    let module = (code.first() == Some(&0x0723_0203))
                        .then(|| unsafe { self.device.create_shader_module(&info, None) }.ok())
                        .flatten();
                    modules.push(module);
                    if let Some(module) = module {
                        let key = (fingerprint, entry, semantics);
                        self.modules.insert(format!("kept {}", modules.len()), module);
                        self.translated.insert(key, Translation::Done(module));
                        if let Some(states) = &mut self.states {
                            states.program(key, code, module);
                        }
                    } else if let Some(states) = &mut self.states {
                        // the numbers stay in step w/ the file's
                        states.count += 1;
                    }
                }
                b'P' if payload.len() == 24 + INPUT_REGISTERS + FRAGMENT_CONSTANTS * 4 => {
                    let head = words(&payload[..24]);
                    let vertex = match head[0] {
                        0 => VertexStage::Placed,
                        1 => VertexStage::Interpreted,
                        number => match modules.get(number as usize - 2).copied().flatten() {
                            Some(module) => VertexStage::Translated(module),
                            None => continue,
                        },
                    };
                    let mut fetch = [0; INPUT_REGISTERS];
                    fetch.copy_from_slice(&payload[24..24 + INPUT_REGISTERS]);
                    let mut fragment = [0; FRAGMENT_CONSTANTS];
                    fragment.copy_from_slice(&words(&payload[24 + INPUT_REGISTERS..]));
                    let key = PipelineKey {
                        blend: (head[1] != 0).then_some(head[2]),
                        logic_op: LogicOp::ALL.get(head[3] as usize).copied(),
                        mask: head[4],
                        depth: head[5] != 0,
                        vertex,
                        fetch,
                        fragment,
                    };
                    if !self.compiler.asked.insert(key) {
                        continue;
                    }
                    if self.cached(key).is_some() {
                        made += 1;
                    } else if self.compiler.send_later(Job::Compile(key, self.vertex_module(key.vertex))) {
                        if let Some(states) = &mut self.states {
                            states.pipeline(&key);
                        }
                        queued += 1;
                    } else {
                        self.compiler.asked.remove(&key);
                    }
                }
                _ => {}
            }
        }
        if let Some(states) = &mut self.states {
            states.changed = false;
        }
        log::info!(
            "vulkan made {} vertex shaders and {made} pipelines kept from before in {:.1} s, {queued} more to compile",
            modules.iter().flatten().count(),
            started.elapsed().as_secs_f64()
        );
    }
}
