use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, bail};
use spirv_cross2::compile::CompilableTarget;
use spirv_cross2::compile::msl::{BindTarget, MslVersion, ResourceBinding};
use spirv_cross2::reflect::{DecorationValue, ResourceType};
use spirv_cross2::spirv::{Decoration, ExecutionModel};
use spirv_cross2::targets::Msl;
use spirv_cross2::{Compiler, Module};

use crate::spirv::CompiledModule;

/// Prefix of the macro carrying each specialization constant value.
pub(crate) const SPEC_MACRO_PREFIX: &str = "AVD_SPEC_";

/// Prefix SPIRV-Cross uses for spec constants emitted as fallback macros.
const FALLBACK_MACRO: &str = "#define SPIRV_CROSS_CONSTANT_ID_";

/// Markers that must never appear in rewritten MSL output.
const FORBIDDEN_MARKERS: &[&str] = &[
    "function_constant",
    "is_function_constant_defined",
    "spvBufferSizeConstants",
];

/// One entry point translated to MSL 3.0.
pub(crate) struct MslOutput {
    pub source: String,
    /// Kernel function name in `source`.
    pub entry: String,
}

/// Translates `module` to MSL 3.0 source with `AVD_SPEC_` specialization macros.
pub(crate) fn translate(module: &CompiledModule) -> anyhow::Result<MslOutput> {
    translate_words(&module.words, &module.entry)
}

/// Translates raw SPIR-V words for `entry` into MSL 3.0 source.
///
/// Storage buffer `N` in set 0 maps to `[[buffer(N)]]` and push constants map to the slot after
/// the highest binding number.
pub(crate) fn translate_words(spirv: &[u32], entry: &str) -> anyhow::Result<MslOutput> {
    let module = Module::from_words(spirv);
    let mut compiler = Compiler::<Msl>::new(module)?;

    let resources = compiler.shader_resources()?;
    let storage_buffers: Vec<_> = resources
        .resources_for_type(ResourceType::StorageBuffer)?
        .map(|resource| resource.id)
        .collect();

    let mut push_slot = 0_u32;
    for buffer in storage_buffers {
        let binding = compiler.decoration(buffer, Decoration::Binding)?;
        let Some(DecorationValue::Literal(binding)) = binding else {
            bail!("storage buffer without a binding");
        };

        let resource = ResourceBinding::from_qualified(0, binding);
        let target = BindTarget {
            buffer: binding,
            texture: 0,
            sampler: 0,
            count: None,
        };
        compiler.add_resource_binding(ExecutionModel::GLCompute, resource, &target)?;
        push_slot = push_slot.max(binding + 1);
    }

    let push_target = BindTarget {
        buffer: push_slot,
        texture: 0,
        sampler: 0,
        count: None,
    };
    compiler.add_resource_binding(
        ExecutionModel::GLCompute,
        ResourceBinding::PushConstantBuffer,
        &push_target,
    )?;

    let mut options = Msl::options();
    options.version = MslVersion::new(3, 0, 0);

    let artifact = compiler
        .compile(&options)
        .context("SPIRV-Cross failed to translate to MSL")?;
    let cleansed = artifact.cleansed_entry_point_name(entry, ExecutionModel::GLCompute)?;
    let Some(msl_entry) = cleansed else {
        bail!("SPIRV-Cross has no entry point named `{entry}`");
    };

    let compiled = artifact.to_string();
    let source = rewrite_spec_constants(&compiled);
    validate_msl(&source, entry)?;

    Ok(MslOutput {
        source,
        entry: msl_entry.to_string(),
    })
}

/// Rejects MSL source containing forbidden function-constant or buffer-size markers.
pub(crate) fn validate_msl(source: &str, entry: &str) -> anyhow::Result<()> {
    for marker in FORBIDDEN_MARKERS {
        if source.contains(marker) {
            bail!("MSL for `{entry}` still contains `{marker}`");
        }
    }

    Ok(())
}

/// Replaces function constant declarations and fallback defines with `AVD_SPEC_<id>` macros.
pub(crate) fn rewrite_spec_constants(msl: &str) -> String {
    let mut temporaries = BTreeMap::new();
    let mut rewritten = String::with_capacity(msl.len());

    for line in msl.lines() {
        if let Some((name, spec_id)) = parse_function_constant(line) {
            temporaries.insert(name, spec_id);
            continue;
        }

        let selection = parse_selection(line, &temporaries);
        if let Some((declaration, spec_id)) = selection {
            let constant = format!("{declaration} = {SPEC_MACRO_PREFIX}{spec_id};\n");
            rewritten.push_str(&constant);
            continue;
        }

        if let Some(spec_id) = parse_fallback_define(line) {
            let define = format!("{FALLBACK_MACRO}{spec_id} {SPEC_MACRO_PREFIX}{spec_id}\n");
            rewritten.push_str(&define);
            continue;
        }

        rewritten.push_str(line);
        rewritten.push('\n');
    }

    rewritten
}

/// Returns every `AVD_SPEC_<id>` numeric id referenced in `msl`, sorted ascending.
pub(crate) fn spec_ids(msl: &str) -> Vec<u32> {
    let mut found = BTreeSet::new();

    for (start, _) in msl.match_indices(SPEC_MACRO_PREFIX) {
        let rest = &msl[start + SPEC_MACRO_PREFIX.len()..];
        let digits = rest
            .find(|character: char| !character.is_ascii_digit())
            .unwrap_or(rest.len());
        if let Ok(spec_id) = rest[..digits].parse() {
            found.insert(spec_id);
        }
    }

    found.into_iter().collect()
}

fn parse_function_constant(line: &str) -> Option<(String, u32)> {
    let declaration = line.trim().strip_prefix("constant ")?;
    let (head, attribute) = declaration.split_once(" [[function_constant(")?;
    let spec_id = attribute.strip_suffix(")]];")?.parse().ok()?;
    let (_, name) = head.rsplit_once(' ')?;

    Some((name.to_string(), spec_id))
}

fn parse_selection<'line>(
    line: &'line str,
    temporaries: &BTreeMap<String, u32>,
) -> Option<(&'line str, u32)> {
    let trimmed = line.trim();
    if !trimmed.starts_with("constant ") {
        return None;
    }

    let (declaration, value) = trimmed.split_once(" = is_function_constant_defined(")?;
    let (temporary, _) = value.split_once(')')?;
    let spec_id = temporaries.get(temporary)?;

    Some((declaration, *spec_id))
}

fn parse_fallback_define(line: &str) -> Option<u32> {
    let rest = line.trim().strip_prefix(FALLBACK_MACRO)?;
    let (spec_id, _) = rest.split_once(' ')?;

    spec_id.parse().ok()
}
