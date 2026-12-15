use std::collections::BTreeMap;

use spirv_tools::TargetEnv;
use spirv_tools::assembler::{Assembler, AssemblerOptions};
use spirv_tools::val::{Validator, ValidatorOptions};

use crate::spirv::{merge_batches, reflect, resolve_subgroup_sizes, short_names, strip_unused_capabilities};

pub(super) const GAP_PROBE: &str = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "gap_probe" %gid %inputs %outputs %params
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %runtime ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpMemberDecorate %push_block 0 Offset 0
OpDecorate %push_block Block
OpDecorate %inputs DescriptorSet 0
OpDecorate %inputs Binding 0
OpDecorate %inputs NonWritable
OpDecorate %outputs DescriptorSet 0
OpDecorate %outputs Binding 2
OpDecorate %width SpecId 0
OpDecorate %height SpecId 2
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%uint3 = OpTypeVector %uint 3
%input_uint3 = OpTypePointer Input %uint3
%gid = OpVariable %input_uint3 Input
%width = OpSpecConstant %uint 1920
%height = OpSpecConstant %uint 1080
%runtime = OpTypeRuntimeArray %uint
%block = OpTypeStruct %runtime
%storage_block = OpTypePointer StorageBuffer %block
%inputs = OpVariable %storage_block StorageBuffer
%outputs = OpVariable %storage_block StorageBuffer
%push_block = OpTypeStruct %uint
%push_pointer = OpTypePointer PushConstant %push_block
%params = OpVariable %push_pointer PushConstant
%push_uint = OpTypePointer PushConstant %uint
%storage_uint = OpTypePointer StorageBuffer %uint
%zero = OpConstant %uint 0
%main = OpFunction %void None %function
%label = OpLabel
%id = OpLoad %uint3 %gid
%x = OpCompositeExtract %uint %id 0
%count_pointer = OpAccessChain %push_uint %params %zero
%count = OpLoad %uint %count_pointer
%input_pointer = OpAccessChain %storage_uint %inputs %zero %x
%input = OpLoad %uint %input_pointer
%sum0 = OpIAdd %uint %input %count
%sum1 = OpIAdd %uint %sum0 %width
%sum2 = OpIAdd %uint %sum1 %height
%output_pointer = OpAccessChain %storage_uint %outputs %zero %x
OpStore %output_pointer %sum2
OpReturn
OpFunctionEnd
"#;

const F16_DECLARATIONS: &str = "OpCapability Shader
OpCapability Float16
OpCapability StorageBuffer16BitAccess
OpExtension \"SPV_KHR_16bit_storage\"";

const COOP_DECLARATIONS: &str = "OpCapability Shader
OpCapability CooperativeMatrixKHR
OpExtension \"SPV_KHR_cooperative_matrix\"";

pub(super) fn assemble(source: &str) -> Vec<u32> {
    let assembler = spirv_tools::assembler::create(Some(TargetEnv::Vulkan_1_3));
    let options = AssemblerOptions::default();
    let binary = assembler.assemble(source, options).unwrap();
    binary.as_words().to_vec()
}

fn validate(words: &[u32]) {
    let validator = spirv_tools::val::create(Some(TargetEnv::Vulkan_1_3));
    let options = ValidatorOptions::default();
    validator
        .validate(words, Some(options))
        .expect("SPIR-V validation failed");
}

#[test]
fn strips_unused_f16_capability_and_extension() {
    let declared = GAP_PROBE.replacen("OpCapability Shader", F16_DECLARATIONS, 1);
    let mut words = assemble(&declared);

    let (needs_f16, uses_coop) = strip_unused_capabilities(&mut words).unwrap();

    assert!(!needs_f16);
    assert!(!uses_coop);
    assert_eq!(words, assemble(GAP_PROBE));
    validate(&words);
}

#[test]
fn keeps_f16_when_op_type_float_16_is_present() {
    let declared = GAP_PROBE
        .replacen("OpCapability Shader", F16_DECLARATIONS, 1)
        .replacen(
            "%void = OpTypeVoid",
            "%void = OpTypeVoid\n%half = OpTypeFloat 16",
            1,
        );
    let original = assemble(&declared);
    let mut words = original.clone();

    let (needs_f16, uses_coop) = strip_unused_capabilities(&mut words).unwrap();

    assert!(needs_f16);
    assert!(!uses_coop);
    assert_eq!(words, original);
    validate(&words);
}

#[test]
fn strips_unused_cooperative_matrix_capability_and_extension() {
    let declared = GAP_PROBE.replacen("OpCapability Shader", COOP_DECLARATIONS, 1);
    let mut words = assemble(&declared);

    let (needs_f16, uses_coop) = strip_unused_capabilities(&mut words).unwrap();

    assert!(!needs_f16);
    assert!(!uses_coop);
    assert_eq!(words, assemble(GAP_PROBE));
    validate(&words);
}

#[test]
fn keeps_cooperative_matrix_when_op_type_cooperative_matrix_is_present() {
    // Minimal synthetic SPIR-V module header + OpCapability CooperativeMatrixKHR +
    // OpExtension "SPV_KHR_cooperative_matrix" + OpTypeCooperativeMatrixKHR (opcode 4456).
    let declared = GAP_PROBE.replacen("OpCapability Shader", COOP_DECLARATIONS, 1);
    let mut words = assemble(&declared);
    // Append a synthetic 7-word OpTypeCooperativeMatrixKHR instruction:
    // word_count = 7, opcode = 4456.
    words.push((7_u32 << 16) | 4456_u32);
    words.extend_from_slice(&[999, 1, 2, 3, 4, 5]);
    let original = words.clone();

    let (needs_f16, uses_coop) = strip_unused_capabilities(&mut words).unwrap();

    assert!(!needs_f16);
    assert!(uses_coop);
    assert_eq!(words, original);
}

#[test]
fn reflects_bindings_writable_mask_spec_ids_push_bytes_and_workgroup() {
    let words = assemble(GAP_PROBE);

    let layout = reflect(&words).unwrap();

    assert_eq!(layout.bindings, vec![0, 2]);
    assert_eq!(layout.writable_bindings, 1 << 2);
    assert_eq!(layout.spec_ids, vec![0, 2]);
    assert_eq!(layout.push_bytes, 4);
    assert_eq!(layout.workgroup, [64, 1, 1]);
}

#[test]
fn reflect_rejects_binding_at_or_above_16() {
    let high_binding = GAP_PROBE.replace("Binding 2", "Binding 16");
    let words = assemble(&high_binding);

    let error = reflect(&words).unwrap_err().to_string();
    assert!(error.contains("16"), "{error}");
}

#[test]
fn merge_batches_rejects_duplicate_and_empty_slices() {
    let duplicate = merge_batches([
        ("slice-a", vec![("group::kernel".to_string(), 1_u32)]),
        ("slice-b", vec![("group::kernel".to_string(), 2_u32)]),
    ]);
    assert!(duplicate.unwrap_err().to_string().contains("group::kernel"));

    let empty = merge_batches::<u32>([("empty-slice", vec![])]);
    assert!(empty.unwrap_err().to_string().contains("empty-slice"));
}

#[test]
fn resolve_subgroup_sizes_rejects_unknown_entry_name() {
    let names = ["kernel_a"];
    let mut table = BTreeMap::new();
    table.insert("missing_kernel".to_string(), 32);

    let error = resolve_subgroup_sizes(&names, &table).unwrap_err().to_string();
    assert!(error.contains("missing_kernel"), "{error}");
}

#[test]
fn short_names_rejects_duplicate_function_names() {
    let entries = ["a::copy", "b::copy"];

    let error = short_names(&entries).unwrap_err().to_string();
    assert!(error.contains("copy"), "{error}");
}
