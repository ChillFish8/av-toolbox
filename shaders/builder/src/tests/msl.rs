use super::spirv::{GAP_PROBE, assemble};
use crate::msl::{rewrite_spec_constants, spec_ids, translate_words, validate_msl};

const LENGTH_PROBE: &str = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "length_probe" %gid
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %runtime ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpDecorate %buffer DescriptorSet 0
OpDecorate %buffer Binding 0
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%uint3 = OpTypeVector %uint 3
%input_uint3 = OpTypePointer Input %uint3
%gid = OpVariable %input_uint3 Input
%runtime = OpTypeRuntimeArray %uint
%block = OpTypeStruct %runtime
%storage_block = OpTypePointer StorageBuffer %block
%buffer = OpVariable %storage_block StorageBuffer
%storage_uint = OpTypePointer StorageBuffer %uint
%zero = OpConstant %uint 0
%main = OpFunction %void None %function
%label = OpLabel
%id = OpLoad %uint3 %gid
%x = OpCompositeExtract %uint %id 0
%length = OpArrayLength %uint %buffer 0
%pointer = OpAccessChain %storage_uint %buffer %zero %x
OpStore %pointer %length
OpReturn
OpFunctionEnd
"#;

#[test]
fn rewrites_function_constants_to_avd_spec_macros() {
    let source = "\
constant uint width_tmp [[function_constant(0)]];
constant uint width = is_function_constant_defined(width_tmp) ? width_tmp : 1920u;
#ifndef SPIRV_CROSS_CONSTANT_ID_2
#define SPIRV_CROSS_CONSTANT_ID_2 64u
#endif
constant uint length = SPIRV_CROSS_CONSTANT_ID_2;

kernel void main0() {}
";

    let rewritten = rewrite_spec_constants(source);

    assert!(
        rewritten.contains("constant uint width = AVD_SPEC_0;"),
        "{rewritten}"
    );
    assert!(
        rewritten.contains("#define SPIRV_CROSS_CONSTANT_ID_2 AVD_SPEC_2\n"),
        "{rewritten}"
    );
    assert!(!rewritten.contains("function_constant"), "{rewritten}");
    assert!(!rewritten.contains("is_function_constant_defined"), "{rewritten}");
    assert_eq!(spec_ids(&rewritten), vec![0, 2]);
}

#[test]
fn rejects_forbidden_msl_markers() {
    let markers = [
        "constant uint x [[function_constant(0)]];",
        "constant uint y = is_function_constant_defined(x) ? x : 1u;",
        "constant uint* spvBufferSizeConstants [[buffer(30)]]",
    ];

    for snippet in markers {
        assert!(
            validate_msl(snippet, "test_entry").is_err(),
            "expected error for {snippet}"
        );
    }

    let length_words = assemble(LENGTH_PROBE);
    let error = translate_words(&length_words, "length_probe")
        .err()
        .expect("translation should fail")
        .to_string();
    assert!(error.contains("spvBufferSizeConstants"), "{error}");
}

#[test]
fn maps_storage_buffers_and_push_constants_after_highest_binding() {
    let words = assemble(GAP_PROBE);

    let output = translate_words(&words, "gap_probe").unwrap();

    let source = &output.source;
    assert!(source.contains("[[buffer(0)]]"), "{source}");
    assert!(source.contains("[[buffer(2)]]"), "{source}");
    assert!(source.contains("[[buffer(3)]]"), "{source}");
    assert!(!source.contains("[[buffer(1)]]"), "{source}");
    assert!(source.contains("= AVD_SPEC_0;"), "{source}");
    assert!(source.contains("= AVD_SPEC_2;"), "{source}");
    assert_eq!(spec_ids(source), vec![0, 2]);
}
