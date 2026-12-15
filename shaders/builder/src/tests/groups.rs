use std::collections::BTreeSet;
use std::fs;

use tempfile::tempdir;

use crate::groups::{GROUPS, GroupConfig, load_group_config, select_groups};

#[test]
fn all_twenty_groups_have_unique_names_dirs_and_indices() {
    assert_eq!(GROUPS.len(), 20);

    let mut names = BTreeSet::new();
    let mut crate_dirs = BTreeSet::new();
    let mut packed_dirs = BTreeSet::new();
    let mut index_files = BTreeSet::new();

    for group in GROUPS {
        assert!(names.insert(group.name), "duplicate name {}", group.name);
        assert!(
            crate_dirs.insert(group.crate_dir),
            "duplicate crate_dir {}",
            group.crate_dir
        );
        assert!(
            packed_dirs.insert(group.packed_dir),
            "duplicate packed_dir {}",
            group.packed_dir
        );
        assert!(
            index_files.insert(group.index_file),
            "duplicate index_file {}",
            group.index_file
        );
        assert!(
            group.include_prefix.starts_with("../../shaders/"),
            "unexpected include_prefix {}",
            group.include_prefix
        );
    }
}

#[test]
fn only_cnn_enables_cooperative_matrix() {
    let coop_groups: Vec<&str> = GROUPS
        .iter()
        .filter(|group| group.cooperative_matrix)
        .map(|group| group.name)
        .collect();

    assert_eq!(coop_groups, vec!["cnn"]);
}

#[test]
fn resolving_unknown_group_lists_known_groups() {
    let shaders_root = tempdir().unwrap();
    let requested = vec!["does-not-exist".to_string()];

    let error = select_groups(shaders_root.path(), &requested)
        .unwrap_err()
        .to_string();

    assert!(error.contains("does-not-exist"), "{error}");
    assert!(error.contains("core-ops"), "{error}");
    assert!(error.contains("filters-basic"), "{error}");
}

#[test]
fn resolving_no_args_skips_missing_group_crates() {
    let shaders_root = tempdir().unwrap();

    let empty = select_groups(shaders_root.path(), &[]).unwrap();
    assert!(empty.is_empty());

    let core_ops_dir = shaders_root.path().join("groups/core-ops");
    fs::create_dir_all(&core_ops_dir).unwrap();
    fs::write(
        core_ops_dir.join("Cargo.toml"),
        "[package]\nname = \"core-ops\"\n",
    )
    .unwrap();

    let found = select_groups(shaders_root.path(), &[]).unwrap();
    let found_names: Vec<&str> = found.iter().map(|group| group.name).collect();
    assert_eq!(found_names, vec!["core-ops"]);
}

#[test]
fn resolving_named_missing_group_fails_with_path() {
    let shaders_root = tempdir().unwrap();
    let requested = vec!["core-ops".to_string()];

    let error = select_groups(shaders_root.path(), &requested)
        .unwrap_err()
        .to_string();

    assert!(error.contains("core-ops"), "{error}");
    assert!(error.contains("Cargo.toml"), "{error}");
}

#[test]
fn loading_absent_group_toml_returns_empty_config() {
    let crate_dir = tempdir().unwrap();

    let config = load_group_config(crate_dir.path()).unwrap();

    assert_eq!(config, GroupConfig::default());
}

#[test]
fn loading_group_toml_parses_slices_and_subgroup_sizes() {
    let crate_dir = tempdir().unwrap();
    let toml_text = r#"
slices = ["slice-a", "slice-b"]

[subgroup_sizes]
my_kernel = 32
other_kernel = 64
"#;
    fs::write(crate_dir.path().join("group.toml"), toml_text).unwrap();

    let config = load_group_config(crate_dir.path()).unwrap();

    assert_eq!(config.slices, vec!["slice-a", "slice-b"]);
    assert_eq!(config.subgroup_sizes.get("my_kernel"), Some(&32));
    assert_eq!(config.subgroup_sizes.get("other_kernel"), Some(&64));
}
