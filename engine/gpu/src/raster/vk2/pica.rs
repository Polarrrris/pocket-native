//! a draw's registers as the state and shader inputs the layer takes, mapped
//! as the GLES renderer maps them.

use crate::blend::LogicOp;
use crate::lighting::Lighting;
use crate::raster::gles::{fragment_constants, generic_constants};
use crate::raster::{color_words, DepthMap, Stencil, TEXTURE_UNIT_BASES};
use crate::registers::*;
use ash::vk;

use super::{Blend, CONSTANTS};

const STAGE_REGISTERS: [usize; 6] = [0x0C0, 0x0C8, 0x0D0, 0x0D8, 0x0F0, 0x0F8];
const REG_UPDATE_BUFFER: usize = 0x0E0;
const REG_BUFFER_COLOR: usize = 0x0FD;
const REG_BLEND_COLOR: usize = 0x103;
const PROCTEX_WORDS: usize = 8;
const COLOR_WORDS: usize = 32;
const FOG_WORDS: usize = 4;
/// the Draw block of raster.frag.
pub(crate) const UNIFORM_WORDS: usize = 12 * 4 + 4 + 3 * 4 + 4 + 328 + PROCTEX_WORDS + COLOR_WORDS + FOG_WORDS;
const LIGHTING_BASE: usize = 12 * 4 + 4 + 3 * 4 + 4;

const COMPARES: [vk::CompareOp; 8] = [
    vk::CompareOp::NEVER,
    vk::CompareOp::ALWAYS,
    vk::CompareOp::EQUAL,
    vk::CompareOp::NOT_EQUAL,
    vk::CompareOp::LESS,
    vk::CompareOp::LESS_OR_EQUAL,
    vk::CompareOp::GREATER,
    vk::CompareOp::GREATER_OR_EQUAL,
];
const STENCIL_OPS: [vk::StencilOp; 8] = [
    vk::StencilOp::KEEP,
    vk::StencilOp::ZERO,
    vk::StencilOp::REPLACE,
    vk::StencilOp::INCREMENT_AND_CLAMP,
    vk::StencilOp::DECREMENT_AND_CLAMP,
    vk::StencilOp::INVERT,
    vk::StencilOp::INCREMENT_AND_WRAP,
    vk::StencilOp::DECREMENT_AND_WRAP,
];
const FACTORS: [vk::BlendFactor; 15] = [
    vk::BlendFactor::ZERO,
    vk::BlendFactor::ONE,
    vk::BlendFactor::SRC_COLOR,
    vk::BlendFactor::ONE_MINUS_SRC_COLOR,
    vk::BlendFactor::DST_COLOR,
    vk::BlendFactor::ONE_MINUS_DST_COLOR,
    vk::BlendFactor::SRC_ALPHA,
    vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
    vk::BlendFactor::DST_ALPHA,
    vk::BlendFactor::ONE_MINUS_DST_ALPHA,
    vk::BlendFactor::CONSTANT_COLOR,
    vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
    vk::BlendFactor::CONSTANT_ALPHA,
    vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
    vk::BlendFactor::SRC_ALPHA_SATURATE,
];
const EQUATIONS: [vk::BlendOp; 5] = [vk::BlendOp::ADD, vk::BlendOp::SUBTRACT, vk::BlendOp::REVERSE_SUBTRACT, vk::BlendOp::MIN, vk::BlendOp::MAX];

/// what the output merger does with a draw's fragments.
pub(crate) struct Output {
    pub(crate) blend: Option<Blend>,
    pub(crate) blend_constants: [f32; 4],
    pub(crate) logic_op: Option<vk::LogicOp>,
    pub(crate) color_mask: u8,
    pub(crate) depth: Option<(vk::CompareOp, bool)>,
    pub(crate) stencil: Option<super::Stencil>,
}

fn logic_op(op: LogicOp) -> vk::LogicOp {
    use vk::LogicOp as V;
    match op {
        LogicOp::Clear => V::CLEAR,
        LogicOp::And => V::AND,
        LogicOp::AndReverse => V::AND_REVERSE,
        LogicOp::Copy => V::COPY,
        LogicOp::Set => V::SET,
        LogicOp::CopyInverted => V::COPY_INVERTED,
        LogicOp::Noop => V::NO_OP,
        LogicOp::Invert => V::INVERT,
        LogicOp::Nand => V::NAND,
        LogicOp::Or => V::OR,
        LogicOp::Nor => V::NOR,
        LogicOp::Xor => V::XOR,
        LogicOp::Equivalent => V::EQUIVALENT,
        LogicOp::AndInverted => V::AND_INVERTED,
        LogicOp::OrReverse => V::OR_REVERSE,
        LogicOp::OrInverted => V::OR_INVERTED,
    }
}

/// `depth` and `stencil` tell what the draw's buffer has, `logic_ops` whether
/// the device does them.
pub(crate) fn output(r: &[u32], depth: bool, stencil: bool, logic_ops: bool) -> Output {
    let mut color_mask = if r[REG_COLOR_BUFFER_WRITE] != 0 { ((r[REG_DEPTH_COLOR_MASK] >> 8) & 0xF) as u8 } else { 0 };
    let mask = r[REG_DEPTH_COLOR_MASK];
    let writable = r[REG_DEPTH_STENCIL_WRITE] != 0;
    let depth_test = mask & 1 != 0;
    let depth_write = writable && mask & (1 << 12) != 0;

    // the stencil's operations apply with its test's bit clear too, the test
    // then passing always, see Stencil::read
    let stencil = (stencil && Stencil::read(r, writable).is_some()).then(|| {
        let test = match r[REG_STENCIL_TEST] & 1 {
            0 => r[REG_STENCIL_TEST] & !0x70 | 0x10,
            _ => r[REG_STENCIL_TEST],
        };
        let op = r[REG_STENCIL_OP];
        let of = |shift: u32| STENCIL_OPS[((op >> shift) & 7) as usize];
        super::Stencil {
            compare: COMPARES[((test >> 4) & 7) as usize],
            fail: of(0),
            depth_fail: of(4),
            pass: of(8),
            compare_mask: (test >> 24) & 0xFF,
            write_mask: if writable { (test >> 8) & 0xFF } else { 0 },
            reference: (test >> 16) & 0xFF,
        }
    });

    let config = r[REG_BLEND_FUNC];
    let factor = |shift: u32| FACTORS.get(((config >> shift) & 0xF) as usize).copied().unwrap_or(vk::BlendFactor::ONE);
    let equation = |shift: u32| EQUATIONS.get(((config >> shift) & 7) as usize).copied().unwrap_or(vk::BlendOp::ADD);
    let blend = (r[REG_COLOR_OPERATION] & 0x100 != 0).then(|| Blend { color: (equation(0), factor(16), factor(20)), alpha: (equation(8), factor(24), factor(28)) });

    let mut op = LogicOp::read(r).filter(|op| *op != LogicOp::Copy);
    if !logic_ops {
        // without them a draw that keeps the colours can still not write them
        if op == Some(LogicOp::Noop) {
            color_mask = 0;
        }
        op = None;
    }

    Output {
        blend,
        blend_constants: r[REG_BLEND_COLOR].to_le_bytes().map(|c| c as f32 / 255.0),
        logic_op: op.map(logic_op),
        color_mask,
        depth: (depth && (depth_test || depth_write)).then(|| (if depth_test { COMPARES[((mask >> 4) & 7) as usize] } else { vk::CompareOp::ALWAYS }, depth_write)),
        stencil,
    }
}

/// which units a draw samples, which have their alpha apart, and which read
/// a drawn buffer in place.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Units {
    pub(crate) enabled: u32,
    pub(crate) split: u32,
    pub(crate) in_place: [bool; 3],
}

/// the Draw block's words.
pub(crate) fn uniforms(r: &[u32], units: Units, depth_map: &DepthMap, shaded: bool, lighting: Option<&Lighting>, words: &mut Vec<u32>) {
    words.clear();
    for base in STAGE_REGISTERS {
        words.extend([r[base], r[base + 1], r[base + 2], r[base + 3], r[base + 4], 0, 0, 0]);
    }
    let texture_config = (r[REG_TEXTURE_CONFIG] & !7) | units.enabled;
    words.extend([r[REG_UPDATE_BUFFER], r[REG_BUFFER_COLOR], r[REG_ALPHA_TEST], texture_config]);
    for (unit, base) in TEXTURE_UNIT_BASES.into_iter().enumerate() {
        // the bias in the top half of the in place flag's word
        let bias = ((r[base + 3] << 19) as i32 >> 19) as u16 as u32;
        words.extend([r[base + 2], r[base], units.in_place[unit] as u32 | bias << 16, units.split >> unit & 1]);
    }
    let depth_flags = depth_map.w_buffer as u32 | (shaded as u32) << 1;
    words.extend([depth_flags, lighting.is_some() as u32, depth_map.scale.to_bits(), depth_map.offset.to_bits()]);
    match lighting {
        Some(lighting) => lighting.pack(words),
        None => words.resize(UNIFORM_WORDS - PROCTEX_WORDS - COLOR_WORDS - FOG_WORDS, 0),
    }
    let base = crate::proctex::REG_CONFIG;
    words.extend([r[base], r[base + 1], r[base + 2], r[base + 3], r[base + 4], r[base + 5], 0, 0]);
    words.extend(color_words(r));
    words.extend([r[crate::fog::REG_COLOR], 0, 0, 0]);
}

/// the pipeline's constants, or the generic program's to stand in with.
/// lighting is read from the block either way.
pub(crate) fn constants(r: &[u32], units: Units, depth_map: &DepthMap, shaded: bool, writes_depth: bool, words: &[u32], lit: bool, generic: bool) -> [u32; CONSTANTS] {
    let depth_flags = depth_map.w_buffer as u32 | (shaded as u32) << 1;
    let (constants, _) = fragment_constants(r, units.enabled, units.split, units.in_place, depth_flags, writes_depth, lit.then(|| &words[LIGHTING_BASE..]));
    if generic {
        generic_constants(&constants)
    } else {
        constants
    }
}

/// whether the fragment shader has to write depth itself, and the viewport's
/// depth range where it does not.
pub(crate) fn depth_range(depth_map: &DepthMap, shaded: bool) -> (bool, (f32, f32)) {
    let mapped = (depth_map.offset, depth_map.offset - depth_map.scale);
    if depth_map.w_buffer {
        (true, (0.0, 1.0))
    } else if !shaded {
        (false, (0.0, 1.0))
    } else if [mapped.0, mapped.1].iter().all(|d| (0.0..=1.0).contains(d)) {
        (false, mapped)
    } else {
        (true, (0.0, 1.0))
    }
}
