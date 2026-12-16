use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, bail};
use serde::Deserialize;

/// Metadata describing one shader group and its generated outputs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GroupSpec {
    pub name: &'static str,
    /// Relative to `shaders/`.
    pub crate_dir: &'static str,
    /// Relative to repo root.
    pub packed_dir: &'static str,
    /// Relative to repo root.
    pub index_file: &'static str,
    /// Relative path from `index_file` to `packed_dir` for `include_bytes!`.
    pub include_prefix: &'static str,
    /// Enables `Capability::CooperativeMatrixKHR` during SPIR-V compilation.
    pub cooperative_matrix: bool,
}

/// Optional per-group metadata loaded from `group.toml`.
#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GroupConfig {
    #[serde(default)]
    pub slices: Vec<String>,
    #[serde(default)]
    pub subgroup_sizes: BTreeMap<String, u32>,
}

/// Every shader group recognized by the builder.
pub(crate) const GROUPS: &[GroupSpec] = &[
    GroupSpec {
        name: "core-ops",
        crate_dir: "groups/core-ops",
        packed_dir: "av-toolbox-cubek/shaders/core_ops",
        index_file: "av-toolbox-cubek/src/shaders/core_ops.rs",
        include_prefix: "../../shaders/core_ops",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "analysis",
        crate_dir: "groups/analysis",
        packed_dir: "av-toolbox-cubek/shaders/analysis",
        index_file: "av-toolbox-cubek/src/shaders/analysis.rs",
        include_prefix: "../../shaders/analysis",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "blur",
        crate_dir: "groups/blur",
        packed_dir: "av-toolbox-cubek/shaders/blur",
        index_file: "av-toolbox-cubek/src/shaders/blur.rs",
        include_prefix: "../../shaders/blur",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "neighbourhood",
        crate_dir: "groups/neighbourhood",
        packed_dir: "av-toolbox-cubek/shaders/neighbourhood",
        index_file: "av-toolbox-cubek/src/shaders/neighbourhood.rs",
        include_prefix: "../../shaders/neighbourhood",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "resize",
        crate_dir: "groups/resize",
        packed_dir: "av-toolbox-cubek/shaders/resize",
        index_file: "av-toolbox-cubek/src/shaders/resize.rs",
        include_prefix: "../../shaders/resize",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "retinex",
        crate_dir: "groups/retinex",
        packed_dir: "av-toolbox-cubek/shaders/retinex",
        index_file: "av-toolbox-cubek/src/shaders/retinex.rs",
        include_prefix: "../../shaders/retinex",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "warp",
        crate_dir: "groups/warp",
        packed_dir: "av-toolbox-cubek/shaders/warp",
        index_file: "av-toolbox-cubek/src/shaders/warp.rs",
        include_prefix: "../../shaders/warp",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "deband",
        crate_dir: "groups/deband",
        packed_dir: "av-toolbox-cubek/shaders/deband",
        index_file: "av-toolbox-cubek/src/shaders/deband.rs",
        include_prefix: "../../shaders/deband",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "deblock",
        crate_dir: "groups/deblock",
        packed_dir: "av-toolbox-cubek/shaders/deblock",
        index_file: "av-toolbox-cubek/src/shaders/deblock.rs",
        include_prefix: "../../shaders/deblock",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "dehalo",
        crate_dir: "groups/dehalo",
        packed_dir: "av-toolbox-cubek/shaders/dehalo",
        index_file: "av-toolbox-cubek/src/shaders/dehalo.rs",
        include_prefix: "../../shaders/dehalo",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "degrain",
        crate_dir: "groups/degrain",
        packed_dir: "av-toolbox-cubek/shaders/degrain",
        index_file: "av-toolbox-cubek/src/shaders/degrain.rs",
        include_prefix: "../../shaders/degrain",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "deinterlace",
        crate_dir: "groups/deinterlace",
        packed_dir: "av-toolbox-cubek/shaders/deinterlace",
        index_file: "av-toolbox-cubek/src/shaders/deinterlace.rs",
        include_prefix: "../../shaders/deinterlace",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "ivtc",
        crate_dir: "groups/ivtc",
        packed_dir: "av-toolbox-cubek/shaders/ivtc",
        index_file: "av-toolbox-cubek/src/shaders/ivtc.rs",
        include_prefix: "../../shaders/ivtc",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "motion",
        crate_dir: "groups/motion",
        packed_dir: "av-toolbox-cubek/shaders/motion",
        index_file: "av-toolbox-cubek/src/shaders/motion.rs",
        include_prefix: "../../shaders/motion",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "aa",
        crate_dir: "groups/aa",
        packed_dir: "av-toolbox-cubek/shaders/aa",
        index_file: "av-toolbox-cubek/src/shaders/aa.rs",
        include_prefix: "../../shaders/aa",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "cnn",
        crate_dir: "groups/cnn",
        packed_dir: "av-toolbox-cubek/shaders/cnn",
        index_file: "av-toolbox-cubek/src/shaders/cnn.rs",
        include_prefix: "../../shaders/cnn",
        cooperative_matrix: true,
    },
    GroupSpec {
        name: "masks-lines",
        crate_dir: "groups/masks-lines",
        packed_dir: "av-toolbox-masks/shaders/lines",
        index_file: "av-toolbox-masks/src/shaders/lines.rs",
        include_prefix: "../../shaders/lines",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "masks-detail",
        crate_dir: "groups/masks-detail",
        packed_dir: "av-toolbox-masks/shaders/detail",
        index_file: "av-toolbox-masks/src/shaders/detail.rs",
        include_prefix: "../../shaders/detail",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "masks-combine",
        crate_dir: "groups/masks-combine",
        packed_dir: "av-toolbox-masks/shaders/combine",
        index_file: "av-toolbox-masks/src/shaders/combine.rs",
        include_prefix: "../../shaders/combine",
        cooperative_matrix: false,
    },
    GroupSpec {
        name: "filters-basic",
        crate_dir: "groups/filters-basic",
        packed_dir: "av-toolbox-filters/shaders/basic",
        index_file: "av-toolbox-filters/src/shaders/basic.rs",
        include_prefix: "../../shaders/basic",
        cooperative_matrix: false,
    },
];

/// Looks up one group by name, listing every valid group name on mismatch.
pub(crate) fn find_group(name: &str) -> anyhow::Result<&'static GroupSpec> {
    if let Some(group) = GROUPS.iter().find(|group| group.name == name) {
        return Ok(group);
    }

    let valid_names: Vec<&str> = GROUPS.iter().map(|group| group.name).collect();
    let valid_list = valid_names.join(", ");
    bail!("unknown shader group `{name}`; valid groups: {valid_list}");
}

/// Loads `group.toml` from `crate_dir`, returning an empty config if the file is absent.
pub(crate) fn load_group_config(crate_dir: &Path) -> anyhow::Result<GroupConfig> {
    let config_path = crate_dir.join("group.toml");
    if !config_path.exists() {
        return Ok(GroupConfig::default());
    }

    let contents =
        fs::read_to_string(&config_path).with_context(|| format!("reading {}", config_path.display()))?;
    let config: GroupConfig =
        toml::from_str(&contents).with_context(|| format!("parsing {}", config_path.display()))?;
    Ok(config)
}

/// Resolves which shader groups to build.
///
/// With an empty `requested` slice, every registered group whose `Cargo.toml` exists is returned.
/// With explicit group names, every name must be registered and its `Cargo.toml` must exist.
pub(crate) fn select_groups(
    shaders_root: &Path,
    requested: &[String],
) -> anyhow::Result<Vec<&'static GroupSpec>> {
    if requested.is_empty() {
        let mut available = Vec::new();
        for group in GROUPS {
            let manifest = shaders_root.join(group.crate_dir).join("Cargo.toml");
            if manifest.is_file() {
                available.push(group);
            }
        }
        return Ok(available);
    }

    let mut seen = BTreeSet::new();
    let mut selected = Vec::with_capacity(requested.len());
    for name in requested {
        let group = find_group(name)?;
        let manifest = shaders_root.join(group.crate_dir).join("Cargo.toml");
        if !manifest.is_file() {
            bail!(
                "shader group `{}` crate manifest does not exist at {}",
                group.name,
                manifest.display()
            );
        }

        if seen.insert(group.name) {
            selected.push(group);
        }
    }

    Ok(selected)
}
