mod groups;
mod index;
mod msl;
mod pack;
mod spirv;
#[cfg(test)]
mod tests;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, bail};

use crate::groups::GroupSpec;
use crate::index::IndexEntry;

const USAGE: &str = "usage: av-toolbox-shader-builder [--dump-msl <group> <dir> | <group>...]";

fn main() -> anyhow::Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let repo_root = repository_root()?;
    let shaders_root = shaders_root()?;

    match arguments.as_slice() {
        [flag, group_name, out_dir] if flag == "--dump-msl" => {
            let group = groups::find_group(group_name)?;
            let packed_dir = repo_root.join(group.packed_dir);
            pack::dump_msl(&packed_dir, Path::new(out_dir))
        },
        [flag, ..] if flag.starts_with('-') => bail!(USAGE),
        requested => build_groups(&repo_root, &shaders_root, requested),
    }
}

fn build_groups(repo_root: &Path, shaders_root: &Path, requested: &[String]) -> anyhow::Result<()> {
    let selected = groups::select_groups(shaders_root, requested)?;
    if selected.is_empty() {
        println!("no shader group crates found under shaders/groups; nothing to build");
        return Ok(());
    }

    for group in selected {
        build_group(repo_root, shaders_root, group)?;
    }

    Ok(())
}

fn build_group(repo_root: &Path, shaders_root: &Path, group: &GroupSpec) -> anyhow::Result<()> {
    let crate_dir = shaders_root.join(group.crate_dir);
    let config = groups::load_group_config(&crate_dir)?;
    let modules = spirv::compile_group(&crate_dir, &config, group.cooperative_matrix)?;

    let mut msl_sources: Vec<(String, Vec<u8>)> = Vec::new();
    let mut index_entries: Vec<IndexEntry> = Vec::with_capacity(modules.len());

    for module in &modules {
        let msl_entry = if module.uses_cooperative_matrix {
            None
        } else {
            let translated = msl::translate(module)?;
            msl_sources.push((module.name.clone(), translated.source.into_bytes()));
            Some(translated.entry)
        };

        index_entries.push(IndexEntry {
            name: module.name.clone(),
            entry: module.entry.clone(),
            msl_entry,
            spec_ids: module.spec_ids.clone(),
            bindings: module.bindings.clone(),
            writable_bindings: module.writable_bindings,
            push_bytes: module.push_bytes,
            workgroup: module.workgroup,
            subgroup_size: module.subgroup_size,
            needs_f16: module.needs_f16,
            uses_cooperative_matrix: module.uses_cooperative_matrix,
            source_hash: module.source_hash,
        });
    }

    let spirv_samples: Vec<(&str, &[u8])> = modules
        .iter()
        .map(|module| (module.name.as_str(), module.spirv_bytes.as_slice()))
        .collect();
    let msl_samples: Vec<(&str, &[u8])> = msl_sources
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();

    let packed_dir = repo_root.join(group.packed_dir);
    pack::write_group(&packed_dir, &spirv_samples, &msl_samples)?;

    let index_source = index::render(group.include_prefix, &index_entries);
    let index_path = repo_root.join(group.index_file);
    if let Some(parent) = index_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&index_path, index_source).with_context(|| format!("writing {}", index_path.display()))?;

    format_index(shaders_root, &index_path)?;

    println!(
        "packed {} entry points for `{}` into {}",
        index_entries.len(),
        group.name,
        packed_dir.display()
    );
    Ok(())
}

fn format_index(shaders_root: &Path, index_path: &Path) -> anyhow::Result<()> {
    let status = Command::new("rustfmt")
        .current_dir(shaders_root)
        .args(["--edition", "2024"])
        .arg(index_path)
        .status()
        .with_context(|| format!("running rustfmt on {}", index_path.display()))?;
    if !status.success() {
        bail!("rustfmt failed on {} with status {status}", index_path.display());
    }

    Ok(())
}

fn shaders_root() -> anyhow::Result<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.join("..");
    Ok(fs::canonicalize(root)?)
}

fn repository_root() -> anyhow::Result<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.join("../..");
    Ok(fs::canonicalize(root)?)
}
