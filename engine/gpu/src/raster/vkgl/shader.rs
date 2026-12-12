//! the GLES renderer's GLSL, as it writes it, to SPIR-V: what Vulkan asks of
//! it added (sets, a push constant block for loose uniforms, its depth range)
//! and glslang for the rest.

use glslang::{Compiler, CompilerOptions, Shader, ShaderInput, ShaderMessage, ShaderSource, ShaderStage, SourceLanguage, SpirvVersion, Target, VulkanVersion};

pub(crate) const PUSH_BYTES: usize = 128;

/// descriptor sets, by what they hold.
pub(crate) const SAMPLER_SET: u32 = 0;
pub(crate) const UNIFORM_SET: u32 = 1;
pub(crate) const STORAGE_SET: u32 = 2;

#[derive(Debug, Clone)]
pub(crate) struct Uniform {
    pub name: String,
    pub offset: u32,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Meta {
    pub uniforms: Vec<Uniform>,
    /// vertex inputs the vertex shader declares, a bit each.
    pub inputs: u16,
    /// sampler units either stage reads.
    pub units: u8,
    /// whether the vertex stage is a game's program translated, which the
    /// driver may take long over.
    pub translated: bool,
}

fn words(line: &str) -> impl Iterator<Item = &str> {
    line.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|word| !word.is_empty())
}

fn bytes_of(ty: &str) -> Option<(u32, u32)> {
    Some(match ty {
        "int" | "uint" | "float" | "bool" => (4, 4),
        "ivec2" | "uvec2" | "vec2" | "bvec2" => (8, 8),
        "ivec3" | "uvec3" | "vec3" => (12, 16),
        "ivec4" | "uvec4" | "vec4" => (16, 16),
        _ => return None,
    })
}

/// the number a `binding = N` in a line says.
fn binding_of(line: &str) -> Option<u32> {
    let rest = &line[line.find("binding")? + "binding".len()..];
    let digits: String = rest.trim_start().strip_prefix('=')?.trim_start().chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// rewrites one stage for Vulkan, adding what it declares to `meta`. loose
/// uniforms go on from `offset` in the push constant block.
pub(crate) fn adapt(source: &str, vertex: bool, meta: &mut Meta, offset: &mut u32) -> Result<String, String> {
    let mut out = Vec::new();
    let mut block = Vec::new();
    let mut block_at = None;
    for line in source.lines() {
        let trimmed = line.trim_start();
        if vertex && trimmed.starts_with("layout(location") {
            let declared = words(trimmed).skip_while(|&word| word != "location").nth(1).and_then(|n| n.parse::<u16>().ok());
            if let (Some(at), true) = (declared, words(trimmed).any(|word| word == "in")) {
                meta.inputs |= 1 << at;
            }
        }
        let declares = words(trimmed).any(|word| word == "uniform" || word == "buffer");
        if !declares || trimmed.starts_with("//") {
            out.push(line.to_owned());
            continue;
        }
        if let Some(sampler) = words(trimmed).position(|word| word.ends_with("sampler2D")) {
            let name = words(trimmed).nth(sampler + 1).unwrap_or_default();
            // where the GL code left a sampler's unit to set by name
            let unit = binding_of(trimmed).unwrap_or_else(|| name.chars().last().and_then(|c| c.to_digit(10)).unwrap_or(0));
            meta.units |= 1 << unit;
            let rest = &trimmed[trimmed.find("uniform").unwrap_or(0)..];
            out.push(format!("layout(set = {SAMPLER_SET}, binding = {unit}) {rest}"));
        } else if trimmed.starts_with("layout(") && binding_of(trimmed).is_some() {
            meta.translated |= vertex && words(trimmed).any(|word| word == "Shading");
            let set = if words(trimmed).any(|word| word == "buffer") { STORAGE_SET } else { UNIFORM_SET };
            out.push(line.replacen("layout(", &format!("layout(set = {set}, "), 1));
        } else if trimmed.starts_with("uniform ") && trimmed.trim_end().ends_with(';') {
            let mut parts = words(trimmed).skip(1).skip_while(|&word| matches!(word, "highp" | "mediump" | "lowp"));
            let (ty, name) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
            let (size, align) = bytes_of(ty).ok_or_else(|| format!("a uniform of type {ty}"))?;
            *offset = offset.next_multiple_of(align);
            block.push(format!("    layout(offset = {}) {}", *offset, &trimmed["uniform ".len()..]));
            meta.uniforms.push(Uniform { name: name.to_owned(), offset: *offset });
            *offset += size;
            block_at.get_or_insert(out.len());
        } else {
            out.push(line.to_owned());
        }
    }
    if *offset as usize > PUSH_BYTES {
        return Err(format!("{offset} bytes of uniforms"));
    }
    if let Some(at) = block_at {
        block.insert(0, "layout(push_constant) uniform Loose {".to_owned());
        block.push("};".to_owned());
        out.splice(at..at, block);
    }
    let mut out = out.join("\n");
    out.push('\n');
    if vertex {
        out = out.replace("gl_VertexID", "gl_VertexIndex").replacen("void main()", "void main_gl()", 1);
        // GL's clip space has depth from -w, Vulkan's from 0
        out.push_str("void main() {\n    main_gl();\n    gl_Position.z = (gl_Position.z + gl_Position.w) * 0.5;\n}\n");
    }
    Ok(out)
}

pub(crate) fn compile(source: &str, vertex: bool) -> Result<Vec<u32>, String> {
    let compiler = Compiler::acquire().ok_or("no GLSL compiler")?;
    let options = CompilerOptions {
        source_language: SourceLanguage::GLSL,
        target: Target::Vulkan { version: VulkanVersion::Vulkan1_1, spirv_version: SpirvVersion::SPIRV1_3 },
        version_profile: None,
        messages: ShaderMessage::VULKAN_RULES | ShaderMessage::SPV_RULES,
    };
    let source = ShaderSource::from(source);
    let stage = if vertex { ShaderStage::Vertex } else { ShaderStage::Fragment };
    let input = ShaderInput::new(&source, stage, &options, None, None).map_err(|error| error.to_string())?;
    let shader = Shader::new(compiler, input).map_err(|error| error.to_string())?;
    shader.compile().map_err(|error| error.to_string())
}
