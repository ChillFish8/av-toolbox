use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, bail};
use spirv_builder::{Capability, SpirvBuilder, SpirvMetadata};
use spirv_cross2::handle::{Handle, VariableId};
use spirv_cross2::reflect::{AllResources, DecorationValue, ExecutionModeArguments};
use spirv_cross2::spirv::{Decoration, ExecutionMode};
use spirv_cross2::targets::None as Reflection;
use spirv_cross2::{Compiler, Module};

use crate::groups::GroupConfig;

/// Capabilities every shader module may use.
const CAPABILITIES: &[Capability] = &[
    Capability::GroupNonUniform,
    Capability::GroupNonUniformShuffle,
    Capability::GroupNonUniformShuffleRelative,
    Capability::GroupNonUniformVote,
    Capability::GroupNonUniformBallot,
    Capability::GroupNonUniformArithmetic,
    Capability::VulkanMemoryModelDeviceScope,
    Capability::Float16,
    Capability::StorageBuffer16BitAccess,
];

/// SPIR-V header length in 32-bit words.
const HEADER_WORDS: usize = 5;

const OP_EXTENSION: u32 = 10;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_COOPERATIVE_MATRIX_KHR: u32 = 4456;

const CAPABILITY_COOPERATIVE_MATRIX_KHR: u32 = Capability::CooperativeMatrixKHR as u32;

const F16_CAPABILITIES: [u32; 2] = [
    Capability::Float16 as u32,
    Capability::StorageBuffer16BitAccess as u32,
];

const F16_EXTENSION: &[u8] = b"SPV_KHR_16bit_storage";
const COOP_MATRIX_EXTENSION: &[u8] = b"SPV_KHR_cooperative_matrix";

const MAX_BINDINGS: usize = 16;
const MAX_BINDING_INDEX: u32 = 15;
const MAX_PUSH_BYTES: u32 = 128;

/// Reflected dispatch layout of one entry point.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    pub spec_ids: Vec<u32>,
    pub bindings: Vec<u32>,
    pub writable_bindings: u32,
    pub push_bytes: u32,
    pub workgroup: [u32; 3],
}

/// One compiled, stripped, and reflected SPIR-V entry point.
#[derive(Debug, Clone)]
pub(crate) struct CompiledModule {
    /// Short function name used for file and constant names.
    pub name: String,
    /// Full SPIR-V entry point name.
    pub entry: String,
    pub words: Vec<u32>,
    pub spirv_bytes: Vec<u8>,
    pub spec_ids: Vec<u32>,
    pub bindings: Vec<u32>,
    pub writable_bindings: u32,
    pub push_bytes: u32,
    pub workgroup: [u32; 3],
    pub subgroup_size: Option<u32>,
    pub needs_f16: bool,
    pub uses_cooperative_matrix: bool,
    pub source_hash: u64,
}

/// Compiles one shader group crate into stripped, reflected SPIR-V modules.
pub(crate) fn compile_group(
    crate_dir: &Path,
    config: &GroupConfig,
    cooperative_matrix: bool,
) -> anyhow::Result<Vec<CompiledModule>> {
    let modules = if config.slices.is_empty() {
        let built = build_pass(crate_dir, None, cooperative_matrix)?;
        merge_batches([("default", built)])?
    } else {
        let mut batches = Vec::with_capacity(config.slices.len());
        for slice in &config.slices {
            let built = build_pass(crate_dir, Some(slice.as_str()), cooperative_matrix)?;
            batches.push((slice.as_str(), built));
        }
        merge_batches(batches)?
    };

    let entry_names: Vec<&str> = modules.keys().map(String::as_str).collect();
    let names = short_names(&entry_names)?;
    let short_name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let subgroup_sizes = resolve_subgroup_sizes(&short_name_refs, &config.subgroup_sizes)?;

    let mut compiled = Vec::with_capacity(modules.len());
    for (((entry, bytes), name), subgroup_size) in modules.into_iter().zip(names).zip(subgroup_sizes) {
        let mut words = words_from_bytes(&bytes)?;
        let (needs_f16, uses_cooperative_matrix) =
            strip_unused_capabilities(&mut words).with_context(|| format!("stripping {entry}"))?;
        let layout = reflect(&words).with_context(|| format!("reflecting {entry}"))?;
        let spirv_bytes = words_to_bytes(&words);
        let source_hash = hash_module(&spirv_bytes, subgroup_size, needs_f16, uses_cooperative_matrix);

        compiled.push(CompiledModule {
            name,
            entry,
            words,
            spirv_bytes,
            spec_ids: layout.spec_ids,
            bindings: layout.bindings,
            writable_bindings: layout.writable_bindings,
            push_bytes: layout.push_bytes,
            workgroup: layout.workgroup,
            subgroup_size,
            needs_f16,
            uses_cooperative_matrix,
            source_hash,
        });
    }

    compiled.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(compiled)
}

fn build_pass(
    crate_dir: &Path,
    slice: Option<&str>,
    cooperative_matrix: bool,
) -> anyhow::Result<Vec<(String, Vec<u8>)>> {
    let mut builder = SpirvBuilder::new(crate_dir, "spirv-unknown-vulkan1.3")
        .release(true)
        .multimodule(true)
        .spirv_metadata(SpirvMetadata::None);

    if let Some(slice_name) = slice {
        builder = builder
            .shader_crate_default_features(false)
            .shader_crate_features([slice_name.to_string()]);
    }

    for capability in CAPABILITIES {
        builder = builder.capability(*capability);
    }

    if cooperative_matrix {
        builder = builder
            .capability(Capability::CooperativeMatrixKHR)
            .extension("SPV_KHR_cooperative_matrix");
    }

    let label = slice.unwrap_or("default");
    let result = builder.build().with_context(|| {
        format!(
            "rust-gpu failed to build {} (slice `{label}`)",
            crate_dir.display()
        )
    })?;
    let modules = result.module.unwrap_multi();

    let mut outputs = Vec::with_capacity(modules.len());
    for (entry, path) in modules {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        outputs.push((entry.clone(), bytes));
    }

    Ok(outputs)
}

/// Merges per-slice entry points in deterministic entry-name order, rejecting empty or overlapping slices.
pub(crate) fn merge_batches<'a, T>(
    batches: impl IntoIterator<Item = (&'a str, Vec<(String, T)>)>,
) -> anyhow::Result<BTreeMap<String, T>> {
    let mut seen_slice: BTreeMap<String, &'a str> = BTreeMap::new();
    let mut merged: BTreeMap<String, T> = BTreeMap::new();

    for (slice, items) in batches {
        if items.is_empty() {
            bail!("shader slice `{slice}` produced no entry points");
        }

        for (entry, value) in items {
            if let Some(previous) = seen_slice.insert(entry.clone(), slice) {
                bail!("entry point `{entry}` was emitted by both `{previous}` and `{slice}`");
            }
            merged.insert(entry, value);
        }
    }

    Ok(merged)
}

/// Gives each entry point the last segment of its module path, rejecting duplicate short names.
pub(crate) fn short_names(entries: &[&str]) -> anyhow::Result<Vec<String>> {
    let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
    let mut names = Vec::with_capacity(entries.len());

    for entry in entries {
        let name = entry.rsplit("::").next().unwrap_or(entry);
        if let Some(previous) = seen.insert(name, entry) {
            bail!("entry points `{previous}` and `{entry}` share the name `{name}`");
        }
        names.push(name.to_string());
    }

    Ok(names)
}

/// Resolves per-entry subgroup sizes from `table`, rejecting any key that matches no compiled entry.
pub(crate) fn resolve_subgroup_sizes(
    names: &[&str],
    table: &BTreeMap<String, u32>,
) -> anyhow::Result<Vec<Option<u32>>> {
    for listed in table.keys() {
        if !names.contains(&listed.as_str()) {
            bail!("group.toml subgroup_sizes names `{listed}`, which matches no compiled entry point");
        }
    }

    let sizes = names.iter().map(|name| table.get(*name).copied()).collect();
    Ok(sizes)
}

/// Drops unused f16 and cooperative-matrix capabilities and extensions from `words`.
///
/// Returns `(needs_f16, uses_cooperative_matrix)`.
pub(crate) fn strip_unused_capabilities(words: &mut Vec<u32>) -> anyhow::Result<(bool, bool)> {
    let parsed = instructions(words)?;
    let needs_f16 = parsed.iter().any(|instruction| is_f16_type(instruction));
    let uses_cooperative_matrix = parsed
        .iter()
        .any(|instruction| opcode(instruction) == OP_TYPE_COOPERATIVE_MATRIX_KHR);

    if needs_f16 && uses_cooperative_matrix {
        return Ok((needs_f16, uses_cooperative_matrix));
    }

    let mut stripped = words[..HEADER_WORDS].to_vec();
    for instruction in parsed {
        let drop_f16 = !needs_f16 && declares_f16_support(instruction);
        let drop_coop = !uses_cooperative_matrix && declares_coop_matrix_support(instruction);
        if !drop_f16 && !drop_coop {
            stripped.extend_from_slice(instruction);
        }
    }

    *words = stripped;
    Ok((needs_f16, uses_cooperative_matrix))
}

fn instructions(words: &[u32]) -> anyhow::Result<Vec<&[u32]>> {
    if words.len() < HEADER_WORDS {
        bail!("the module is {} words, shorter than its header", words.len());
    }

    let mut result = Vec::new();
    let mut rest = &words[HEADER_WORDS..];
    while let Some(first) = rest.first() {
        let word_count = (first >> 16) as usize;
        if word_count == 0 {
            bail!("an instruction has a word count of zero");
        }

        if word_count > rest.len() {
            bail!("an instruction of {word_count} words runs past the end of the module");
        }

        let (instruction, next) = rest.split_at(word_count);
        result.push(instruction);
        rest = next;
    }

    Ok(result)
}

fn opcode(instruction: &[u32]) -> u32 {
    instruction[0] & 0xffff
}

fn is_f16_type(instruction: &[u32]) -> bool {
    let width = instruction.get(2);
    opcode(instruction) == OP_TYPE_FLOAT && width == Some(&16)
}

fn declares_f16_support(instruction: &[u32]) -> bool {
    match opcode(instruction) {
        OP_CAPABILITY => {
            let capability = instruction.get(1);
            capability.is_some_and(|capability| F16_CAPABILITIES.contains(capability))
        },
        OP_EXTENSION => {
            let name = extension_name(instruction);
            name == F16_EXTENSION
        },
        _ => false,
    }
}

fn declares_coop_matrix_support(instruction: &[u32]) -> bool {
    match opcode(instruction) {
        OP_CAPABILITY => instruction.get(1) == Some(&CAPABILITY_COOPERATIVE_MATRIX_KHR),
        OP_EXTENSION => {
            let name = extension_name(instruction);
            name == COOP_MATRIX_EXTENSION
        },
        _ => false,
    }
}

fn extension_name(instruction: &[u32]) -> Vec<u8> {
    let mut bytes = words_to_bytes(&instruction[1..]);
    if let Some(end) = bytes.iter().position(|byte| *byte == 0) {
        bytes.truncate(end);
    }
    bytes
}

/// Reflects the dispatch layout of one SPIR-V compute entry point.
pub(crate) fn reflect(words: &[u32]) -> anyhow::Result<Layout> {
    let module = Module::from_words(words);
    let compiler = Compiler::<Reflection>::new(module)?;
    let resources = compiler.shader_resources()?;
    let all = resources.all_resources()?;

    reject_unbound_resources(&all)?;

    let mut buffer_bindings = Vec::new();
    let mut writable_bindings = 0_u32;
    for buffer in &all.storage_buffers {
        let set = compiler.decoration(buffer.id, Decoration::DescriptorSet)?;
        if set != Some(DecorationValue::Literal(0)) {
            bail!("storage buffer `{}` is not in descriptor set 0", buffer.name);
        }

        let binding = compiler.decoration(buffer.id, Decoration::Binding)?;
        let Some(DecorationValue::Literal(binding)) = binding else {
            bail!("storage buffer `{}` has no binding", buffer.name);
        };
        if binding > MAX_BINDING_INDEX {
            bail!(
                "storage buffer `{}` binding {binding} must be below {}",
                buffer.name,
                MAX_BINDINGS
            );
        }

        buffer_bindings.push(binding);

        let non_writable = is_non_writable(&compiler, buffer.id)?;
        if !non_writable {
            writable_bindings |= 1_u32 << binding;
        }
    }

    if buffer_bindings.len() > MAX_BINDINGS {
        bail!(
            "entry point declares {} storage buffers, maximum is {MAX_BINDINGS}",
            buffer_bindings.len()
        );
    }

    buffer_bindings.sort_unstable();
    let has_duplicate = buffer_bindings.windows(2).any(|pair| pair[0] == pair[1]);
    if has_duplicate {
        bail!("storage buffer bindings {buffer_bindings:?} share a binding number");
    }

    let push_bytes = match all.push_constant_buffers.as_slice() {
        [] => 0,
        [block] => {
            let block_type = compiler.type_description(block.base_type_id)?;
            block_type.size_hint.declared() as u32
        },
        _ => bail!("more than one push constant block"),
    };
    if push_bytes > MAX_PUSH_BYTES {
        bail!("push constant block is {push_bytes} bytes, maximum is {MAX_PUSH_BYTES}");
    }

    let workgroup = workgroup_size(&compiler)?;

    let mut spec_ids: Vec<u32> = compiler
        .specialization_constants()?
        .map(|constant| constant.constant_id)
        .collect();
    spec_ids.sort_unstable();
    spec_ids.dedup();

    Ok(Layout {
        spec_ids,
        bindings: buffer_bindings,
        writable_bindings,
        push_bytes,
        workgroup,
    })
}

fn is_non_writable(compiler: &Compiler<Reflection>, id: Handle<VariableId>) -> anyhow::Result<bool> {
    let direct = compiler.decoration(id, Decoration::NonWritable)?;
    if direct.is_some() {
        return Ok(true);
    }

    let block = compiler.buffer_block_decorations(id)?;
    let block_non_writable = block.is_some_and(|decorations| decorations.contains(&Decoration::NonWritable));
    Ok(block_non_writable)
}

fn reject_unbound_resources(all: &AllResources) -> anyhow::Result<()> {
    let other_resources = [
        ("uniform buffers", all.uniform_buffers.len()),
        ("stage inputs", all.stage_inputs.len()),
        ("stage outputs", all.stage_outputs.len()),
        ("subpass inputs", all.subpass_inputs.len()),
        ("storage images", all.storage_images.len()),
        ("sampled images", all.sampled_images.len()),
        ("atomic counters", all.atomic_counters.len()),
        ("acceleration structures", all.acceleration_structures.len()),
        ("plain uniforms", all.gl_plain_uniforms.len()),
        ("shader record buffers", all.shader_record_buffers.len()),
        ("separate images", all.separate_images.len()),
        ("separate samplers", all.separate_samplers.len()),
    ];

    for (kind, count) in other_resources {
        if count > 0 {
            bail!("entry point uses {count} {kind}, only storage buffers and push constants are bound");
        }
    }

    Ok(())
}

fn workgroup_size(compiler: &Compiler<Reflection>) -> anyhow::Result<[u32; 3]> {
    let arguments = compiler.execution_mode_arguments(ExecutionMode::LocalSize)?;
    let Some(ExecutionModeArguments::LocalSize { x, y, z }) = arguments else {
        bail!("entry point has no fixed workgroup size");
    };

    Ok([x, y, z])
}

fn words_from_bytes(bytes: &[u8]) -> anyhow::Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        bail!("SPIR-V length {} is not a whole number of words", bytes.len());
    }

    let (chunks, _) = bytes.as_chunks::<4>();
    let words = chunks.iter().map(|chunk| u32::from_le_bytes(*chunk)).collect();
    Ok(words)
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Computes a deterministic 64-bit FNV-1a hash over stripped SPIR-V bytes and module metadata.
pub(crate) fn hash_module(
    spirv_bytes: &[u8],
    subgroup_size: Option<u32>,
    needs_f16: bool,
    uses_cooperative_matrix: bool,
) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = OFFSET_BASIS;
    for byte in spirv_bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }

    let subgroup_tag = subgroup_size.unwrap_or(0).to_le_bytes();
    for byte in subgroup_tag {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }

    let flags = u8::from(needs_f16) | (u8::from(uses_cooperative_matrix) << 1);
    hash ^= u64::from(flags);
    hash.wrapping_mul(PRIME)
}
