use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};

use crate::msl;

/// Target size of each zstd dictionary.
const DICTIONARY_BYTES: usize = 112 * 1024;

/// zstd compression level for every packed output.
const COMPRESSION_LEVEL: i32 = 19;

/// Minimum sample count required by zstd dictionary training.
const MIN_DICTIONARY_SAMPLES: usize = 7;

/// Dictionary file shared by packed SPIR-V modules in one group.
pub(crate) const SPIRV_DICTIONARY_FILE: &str = "spirv.dict";

/// Dictionary file shared by packed MSL sources in one group.
pub(crate) const MSL_DICTIONARY_FILE: &str = "msl.dict";

/// Compresses one group's SPIR-V and optional MSL outputs into `packed_dir` and removes stale files.
pub(crate) fn write_group(
    packed_dir: &Path,
    spirv: &[(&str, &[u8])],
    msl: &[(&str, &[u8])],
) -> anyhow::Result<()> {
    if spirv.is_empty() {
        bail!("no SPIR-V outputs to pack into {}", packed_dir.display());
    }

    fs::create_dir_all(packed_dir)?;

    let mut written = BTreeSet::new();
    write_format(packed_dir, SPIRV_DICTIONARY_FILE, "spv", spirv, &mut written)?;

    if !msl.is_empty() {
        write_format(packed_dir, MSL_DICTIONARY_FILE, "msl", msl, &mut written)?;
    }

    remove_stale_files(packed_dir, &written)?;
    Ok(())
}

fn write_format(
    packed_dir: &Path,
    dictionary_file: &str,
    extension: &str,
    entries: &[(&str, &[u8])],
    written: &mut BTreeSet<String>,
) -> anyhow::Result<()> {
    let mut sorted: Vec<(&str, &[u8])> = entries.to_vec();
    sorted.sort_by(|left, right| left.0.cmp(right.0));

    let samples: Vec<&[u8]> = sorted.iter().map(|(_, bytes)| *bytes).collect();
    let dictionary = train_dictionary(&samples)?;
    let dictionary_path = packed_dir.join(dictionary_file);
    fs::write(&dictionary_path, &dictionary)
        .with_context(|| format!("writing {}", dictionary_path.display()))?;
    written.insert(dictionary_file.to_string());

    let mut compressor = zstd::bulk::Compressor::with_dictionary(COMPRESSION_LEVEL, &dictionary)?;
    for (name, bytes) in sorted {
        let packed_name = format!("{name}.{extension}.zst");
        let compressed = compressor.compress(bytes)?;
        let packed_path = packed_dir.join(&packed_name);
        fs::write(&packed_path, compressed).with_context(|| format!("writing {}", packed_path.display()))?;
        written.insert(packed_name);
    }

    Ok(())
}

fn train_dictionary(samples: &[&[u8]]) -> anyhow::Result<Vec<u8>> {
    if samples.is_empty() {
        bail!("no shader outputs to build a dictionary from");
    }

    if samples.len() >= MIN_DICTIONARY_SAMPLES {
        let dictionary = zstd::dict::from_samples(samples, DICTIONARY_BYTES)
            .context("zstd failed to train the shader dictionary")?;
        return Ok(dictionary);
    }

    let mut raw: Vec<u8> = samples.concat();
    raw.truncate(DICTIONARY_BYTES);
    Ok(raw)
}

fn remove_stale_files(packed_dir: &Path, written: &BTreeSet<String>) -> anyhow::Result<()> {
    for existing in fs::read_dir(packed_dir)? {
        let existing = existing?;
        if !existing.file_type()?.is_file() {
            continue;
        }

        let file_name = existing.file_name();
        let file_name = file_name.to_string_lossy();
        if !written.contains(file_name.as_ref()) {
            let stale_path = packed_dir.join(file_name.as_ref());
            fs::remove_file(&stale_path)
                .with_context(|| format!("removing stale file {}", stale_path.display()))?;
        }
    }

    Ok(())
}

/// Decompresses every `*.msl.zst` file in `packed_dir` to `out_dir/<entry>.metal` with spec defines.
pub(crate) fn dump_msl(packed_dir: &Path, out_dir: &Path) -> anyhow::Result<()> {
    fs::create_dir_all(out_dir)?;

    let mut unpacker = MslUnpacker::open(packed_dir)?;

    let mut names = BTreeSet::new();
    for existing in fs::read_dir(packed_dir)? {
        let file_name = existing?.file_name();
        let file_name = file_name.to_string_lossy();
        if let Some(entry) = file_name.strip_suffix(".msl.zst") {
            names.insert(entry.to_string());
        }
    }

    for name in names {
        let source = unpacker.source(&name)?;
        let mut metal = String::new();
        for spec_id in msl::spec_ids(&source) {
            let define = format!("#define {}{spec_id} 1\n", msl::SPEC_MACRO_PREFIX);
            metal.push_str(&define);
        }
        metal.push_str(&source);

        let metal_path = out_dir.join(format!("{name}.metal"));
        fs::write(&metal_path, metal).with_context(|| format!("writing {}", metal_path.display()))?;
    }

    Ok(())
}

struct MslUnpacker {
    packed_dir: PathBuf,
    decompressor: zstd::bulk::Decompressor<'static>,
}

impl MslUnpacker {
    fn open(packed_dir: &Path) -> anyhow::Result<Self> {
        let dictionary_path = packed_dir.join(MSL_DICTIONARY_FILE);
        let dictionary =
            fs::read(&dictionary_path).with_context(|| format!("reading {}", dictionary_path.display()))?;
        let decompressor = zstd::bulk::Decompressor::with_dictionary(&dictionary)?;

        Ok(Self {
            packed_dir: packed_dir.to_path_buf(),
            decompressor,
        })
    }

    fn source(&mut self, name: &str) -> anyhow::Result<String> {
        let packed_path = self.packed_dir.join(format!("{name}.msl.zst"));
        let compressed =
            fs::read(&packed_path).with_context(|| format!("reading {}", packed_path.display()))?;
        let capacity =
            zstd::bulk::Decompressor::upper_bound(&compressed).context("packed MSL has no content size")?;
        let bytes = self.decompressor.decompress(&compressed, capacity)?;
        let source = String::from_utf8(bytes)?;

        Ok(source)
    }
}
