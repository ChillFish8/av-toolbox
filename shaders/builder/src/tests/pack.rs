use std::fs;

use tempfile::tempdir;

use crate::pack::{MSL_DICTIONARY_FILE, SPIRV_DICTIONARY_FILE, dump_msl, write_group};

fn decompress_with_dict(dict_bytes: &[u8], compressed: &[u8]) -> Vec<u8> {
    let mut decompressor = zstd::bulk::Decompressor::with_dictionary(dict_bytes).unwrap();
    let capacity = zstd::bulk::Decompressor::upper_bound(compressed).unwrap();
    decompressor.decompress(compressed, capacity).unwrap()
}

#[test]
fn pack_trains_or_falls_back_below_seven_samples_and_roundtrips_with_zstd() {
    let dir = tempdir().unwrap();

    // Below 7 samples: raw fallback dictionary.
    let small_spirv = [
        ("alpha", b"spirv-alpha-payload-0001".as_slice()),
        ("beta", b"spirv-beta-payload-0002".as_slice()),
    ];
    let small_msl = [
        (
            "alpha",
            b"constant uint w = AVD_SPEC_2;\nconstant uint h = AVD_SPEC_0;\nkernel void k() {}\n".as_slice(),
        ),
        ("beta", b"kernel void b() {}\n".as_slice()),
    ];
    write_group(dir.path(), &small_spirv, &small_msl).unwrap();

    let spirv_dict = fs::read(dir.path().join(SPIRV_DICTIONARY_FILE)).unwrap();
    let alpha_zst = fs::read(dir.path().join("alpha.spv.zst")).unwrap();
    assert_eq!(
        decompress_with_dict(&spirv_dict, &alpha_zst),
        b"spirv-alpha-payload-0001"
    );

    let dump_dir = tempdir().unwrap();
    dump_msl(dir.path(), dump_dir.path()).unwrap();
    let dumped = fs::read_to_string(dump_dir.path().join("alpha.metal")).unwrap();
    assert!(
        dumped.starts_with("#define AVD_SPEC_0 1\n#define AVD_SPEC_2 1\n"),
        "{dumped}"
    );
    assert!(dumped.contains("kernel void k() {}"), "{dumped}");

    // At least 7 samples: trained zstd dictionary.
    let large_dir = tempdir().unwrap();
    let payloads: Vec<(String, Vec<u8>)> = (0..8)
        .map(|index| {
            let name = format!("kernel_{index}");
            let body = format!("repeated-shader-header-content-for-training-{index}-")
                .repeat(32)
                .into_bytes();
            (name, body)
        })
        .collect();
    let samples: Vec<(&str, &[u8])> = payloads
        .iter()
        .map(|(name, body)| (name.as_str(), body.as_slice()))
        .collect();
    write_group(large_dir.path(), &samples, &samples).unwrap();

    let trained_dict = fs::read(large_dir.path().join(SPIRV_DICTIONARY_FILE)).unwrap();
    let packed_zero = fs::read(large_dir.path().join("kernel_0.spv.zst")).unwrap();
    assert_eq!(decompress_with_dict(&trained_dict, &packed_zero), payloads[0].1);
}

#[test]
fn pack_removes_stale_files_only_in_target_group_dir() {
    let parent = tempdir().unwrap();
    let target = parent.path().join("core_ops");
    let sibling = parent.path().join("blur");
    fs::create_dir_all(&target).unwrap();
    fs::create_dir_all(&sibling).unwrap();

    let stale_file = target.join("deleted_kernel.spv.zst");
    let sibling_file = sibling.join("keep_me.spv.zst");
    fs::write(&stale_file, b"stale").unwrap();
    fs::write(&sibling_file, b"sibling").unwrap();

    let spirv = [("fresh", b"spirv-bytes".as_slice())];
    let msl = [("fresh", b"kernel void fresh() {}\n".as_slice())];
    write_group(&target, &spirv, &msl).unwrap();

    assert!(!stale_file.exists());
    assert!(target.join("fresh.spv.zst").is_file());
    assert!(sibling_file.is_file());
}

#[test]
fn pack_skips_msl_dict_when_all_modules_are_vulkan_only() {
    let dir = tempdir().unwrap();
    let spirv = [("coop_matmul", b"spirv-coop-bytes".as_slice())];

    write_group(dir.path(), &spirv, &[]).unwrap();

    assert!(dir.path().join(SPIRV_DICTIONARY_FILE).is_file());
    assert!(dir.path().join("coop_matmul.spv.zst").is_file());
    assert!(!dir.path().join(MSL_DICTIONARY_FILE).exists());
}
