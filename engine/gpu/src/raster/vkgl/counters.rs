//! For ZAKURO_PASS_COUNTERS: Mali's hardware counters read around each pass,
//! by way of whichever kernel driver is there: Arm's (mali_kbase, its
//! kinstr_prfcnt reader) or panfrost, which only offers them while
//! /sys/module/panfrost/parameters/unstable_ioctls is on. The layout is a
//! Mali-G31's. The counters are the whole GPU's, so readings are kept apart
//! by how many fragment jobs they took in: Arm's driver makes two of some
//! passes, and another's work run alongside shows as one more.

use std::collections::HashMap;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

// panfrost: DRM_IOW(DRM_COMMAND_BASE + 6 and 7, eight bytes)
const ENABLE: u64 = (1 << 30) | (8 << 16) | (0x64 << 8) | 0x46;
const DUMP: u64 = (1 << 30) | (8 << 16) | (0x64 << 8) | 0x47;
// mali_kbase: version check, set flags and kinstr_prfcnt setup, then on the
// reader's own descriptor a command, get sample and put sample
const VERSION_CHECK: u64 = 0xC004_8000;
const SET_FLAGS: u64 = 0x4004_8001;
const SETUP: u64 = 0xC010_8039;
const COMMAND: u64 = 0x4010_BF00;
const GET_SAMPLE: u64 = 0x8010_BF01;
const PUT_SAMPLE: u64 = 0x4010_BF10;
const COMMAND_START: u64 = 1;
const COMMAND_SAMPLE: u64 = 3;
/// a sample's metadata item describing a block of counters.
const BLOCK_ITEM: u16 = 0x2002;

/// blocks of 64 counters each: the job manager, the tiler, the L2 and the one
/// shader core.
const WORDS: usize = 4 * 64;
const CORE: usize = 3 * 64;

/// name and where it is, those of the job manager and the shader core.
const KEPT: [(&str, usize); 22] = [
    ("gpu_cycles", 6),
    ("fragment_jobs", 8),
    ("frag_active", CORE + 4),
    ("warps", CORE + 9),
    ("partial_warps", CORE + 10),
    ("quads_rast", CORE + 11),
    ("ezs_test", CORE + 12),
    ("ezs_update", CORE + 13),
    ("ezs_kill", CORE + 14),
    ("lzs_test", CORE + 15),
    ("lzs_kill", CORE + 16),
    ("fpk_killer", CORE + 20),
    ("exec_active", CORE + 26),
    ("instr", CORE + 28),
    ("instr_diverged", CORE + 29),
    ("instr_starving", CORE + 30),
    ("tex_ops", CORE + 43),
    ("ls_read_full", CORE + 44),
    ("ls_read_short", CORE + 45),
    ("ls_write_full", CORE + 46),
    ("bytes16_read_ext", CORE + 57),
    ("tile_writes", CORE + 62),
];

enum Reader {
    Panfrost { node: std::fs::File, raw: Box<[u32; 4096]> },
    Kbase { _node: std::fs::File, reader: OwnedFd, map: *const u8, length: usize, item: usize },
}

// SAFETY: the mapping is the reader's own, read only by the thread holding it
unsafe impl Send for Reader {}

pub(super) struct Counters {
    from: Reader,
    values: [u64; WORDS],
    /// readings and their sums, by the pass's shape and fragment jobs.
    by_shape: HashMap<([u32; 4], u64), (u64, [u64; KEPT.len()])>,
}

/// an ioctl whose argument is the bytes of `argument`.
///
/// # Safety
///
/// `request` must take a `T`, and what `T` points to must be live.
unsafe fn ioctl<T>(fd: i32, request: u64, argument: &mut T) -> std::io::Result<i32> {
    // SAFETY: the caller's
    let result = unsafe { libc::ioctl(fd, request as _, std::ptr::from_mut(argument)) };
    if result < 0 { Err(std::io::Error::last_os_error()) } else { Ok(result) }
}

fn open_panfrost() -> std::io::Result<Reader> {
    let node = std::fs::OpenOptions::new().read(true).write(true).open("/dev/dri/renderD128")?;
    // enable, then the counter set
    // SAFETY: the ioctl reads the eight bytes it is given
    unsafe { ioctl(node.as_raw_fd(), ENABLE, &mut [1u32, 0])? };
    Ok(Reader::Panfrost { node, raw: Box::new([0; 4096]) })
}

fn open_kbase(node: std::fs::File) -> std::io::Result<Reader> {
    let fd = node.as_raw_fd();
    // SAFETY: each argument is what its ioctl takes, the requests live
    // through the setup which reads them
    unsafe {
        ioctl(fd, VERSION_CHECK, &mut [11u16, 49])?;
        ioctl(fd, SET_FLAGS, &mut 0u32)?;
        // 32 bytes each: the type, padding, then what it asks. manual
        // sampling, every counter of the four kinds of block, the whole
        // GPU, and an empty one to end
        let mut requests = [[0u64; 4]; 7];
        requests[0][0] = 0x1000;
        for block in 0..4u64 {
            requests[1 + block as usize] = [0x1001, block, u64::MAX, u64::MAX];
        }
        requests[5][0] = 0x1002;
        let mut setup = [requests.len() as u64 | 32 << 32, requests.as_ptr() as u64];
        let reader = OwnedFd::from_raw_fd(ioctl(fd, SETUP, &mut setup)?);
        // what comes back: a metadata item's size and the mapping's
        let (item, length) = (setup[0] as u32 as usize, (setup[0] >> 32) as usize);
        let map = libc::mmap(std::ptr::null_mut(), length, libc::PROT_READ, libc::MAP_SHARED, reader.as_raw_fd(), 0);
        if map == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        ioctl(reader.as_raw_fd(), COMMAND, &mut [COMMAND_START, 0])?;
        Ok(Reader::Kbase { _node: node, reader, map: map.cast(), length, item })
    }
}

impl Counters {
    pub fn open() -> Option<Counters> {
        // Arm's node is only there with its driver
        let from = match std::fs::OpenOptions::new().read(true).write(true).open("/dev/mali0") {
            Ok(node) => open_kbase(node),
            Err(_) => open_panfrost(),
        };
        let from = from.map_err(|error| log::warn!("pass counters: the driver would not, {error}")).ok()?;
        log::info!("pass counters: reading from {}", if matches!(from, Reader::Kbase { .. }) { "mali_kbase" } else { "panfrost" });
        Some(Counters { from, values: [0; WORDS], by_shape: HashMap::new() })
    }

    /// reads what has been counted since the last reading, which clears it.
    pub fn read(&mut self) -> bool {
        match &mut self.from {
            Reader::Panfrost { node, raw } => {
                let mut address = [raw.as_mut_ptr() as u64];
                // SAFETY: the kernel writes its counter blocks, far short of
                // the buffer's 16 KiB, to the address given
                if unsafe { ioctl(node.as_raw_fd(), DUMP, &mut address) }.is_err() {
                    return false;
                }
                for (value, &word) in self.values.iter_mut().zip(raw.iter()) {
                    *value = u64::from(word);
                }
                true
            }
            Reader::Kbase { reader, map, length, item, .. } => {
                let fd = reader.as_raw_fd();
                // a sequence number and where the sample starts
                let mut access = [0u64; 2];
                // SAFETY: the arguments are what the ioctls take; the sample
                // and its values are inside the mapping, checked, until put
                unsafe {
                    if ioctl(fd, COMMAND, &mut [COMMAND_SAMPLE, 0]).is_err() || ioctl(fd, GET_SAMPLE, &mut access).is_err() {
                        return false;
                    }
                    self.values = [0; WORDS];
                    let mut at = access[1] as usize;
                    while at + *item <= *length {
                        let entry = map.add(at);
                        let kind = entry.cast::<u16>().read_unaligned();
                        if kind == 0 {
                            break;
                        }
                        if kind == BLOCK_ITEM {
                            let block = usize::from(entry.add(8).read());
                            let values = entry.add(16).cast::<u32>().read_unaligned() as usize;
                            if block < 4 && values + 64 * 8 <= *length {
                                for n in 0..64 {
                                    self.values[block * 64 + n] += map.add(values + n * 8).cast::<u64>().read_unaligned();
                                }
                            }
                        }
                        at += *item;
                    }
                    ioctl(fd, PUT_SAMPLE, &mut access).is_ok()
                }
            }
        }
    }

    /// reads a pass's counts in under its shape.
    pub fn pass(&mut self, shape: [u32; 4]) {
        if !self.read() {
            return;
        }
        let (count, sums) = self.by_shape.entry((shape, self.values[8])).or_insert((0, [0; KEPT.len()]));
        *count += 1;
        for (sum, (_, at)) in sums.iter_mut().zip(KEPT) {
            *sum += self.values[at];
        }
    }

    /// logs the passes with a depth buffer, a reading's average, and starts
    /// over.
    pub fn report(&mut self) {
        for (([w, h, dw, dh], _), (count, sums)) in self.by_shape.drain() {
            if dw == 0 {
                continue;
            }
            let each: Vec<_> = KEPT.iter().zip(sums).map(|((name, _), sum)| format!("{name}={}", sum / count)).collect();
            log::info!("pass counters: colour {w}x{h} depth {dw}x{dh}, {count} passes: {}", each.join(" "));
        }
    }
}
