use std::sync::OnceLock;

use av_gpu_client::{BufferRange, GpuClient, GpuError, KernelEntry, Launch};
use bytemuck::{Pod, Zeroable};

const WORKGROUP_X: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct U32Push {
    count: u32,
    row_stride: u32,
    slice_stride: u32,
    param: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct F32Push {
    count: u32,
    row_stride: u32,
    slice_stride: u32,
    param: f32,
}

#[cfg(feature = "vulkan")]
#[derive(Copy, Clone)]
enum KernelOp {
    WriteIndex,
    CopyU32,
    BrightenInPlace,
    BrightenInto,
    FillF32,
}

#[cfg(feature = "vulkan")]
struct SpirvBuilder {
    next_id: u32,
    decorations: Vec<u32>,
    types_and_globals: Vec<u32>,
    body: Vec<u32>,
}

#[cfg(feature = "vulkan")]
impl SpirvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            decorations: Vec::new(),
            types_and_globals: Vec::new(),
            body: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(target: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        let word_count = (operands.len() + 1) as u32;
        target.push((word_count << 16) | u32::from(opcode));
        target.extend_from_slice(operands);
    }

    fn build(op: KernelOp) -> &'static [u8] {
        let mut builder = Self::new();
        let is_f32 = matches!(
            op,
            KernelOp::BrightenInPlace | KernelOp::BrightenInto | KernelOp::FillF32
        );
        let has_second_buffer = matches!(op, KernelOp::CopyU32 | KernelOp::BrightenInto);

        let void_ty = builder.id();
        let fn_ty = builder.id();
        let bool_ty = builder.id();
        let u32_ty = builder.id();
        let f32_ty = builder.id();
        let v3u32_ty = builder.id();
        let ptr_in_v3u32 = builder.id();
        let gl_gid = builder.id();
        let main_fn = builder.id();

        let elem_ty = if is_f32 { f32_ty } else { u32_ty };
        let rt_arr_ty = builder.id();
        let buf_struct_ty = builder.id();
        let ptr_sb_struct = builder.id();
        let ptr_sb_elem = builder.id();
        let buf0 = builder.id();
        let buf1 = if has_second_buffer {
            Some(builder.id())
        } else {
            None
        };

        let push_struct_ty = builder.id();
        let ptr_pc_struct = builder.id();
        let ptr_pc_u32 = builder.id();
        let ptr_pc_param = if is_f32 { builder.id() } else { ptr_pc_u32 };
        let push_var = builder.id();

        let c0 = builder.id();
        let c1 = builder.id();
        let c2 = builder.id();
        let c3 = builder.id();

        // Decorations
        Self::emit(&mut builder.decorations, 71, &[gl_gid, 11, 28]); // BuiltIn GlobalInvocationId
        Self::emit(&mut builder.decorations, 71, &[rt_arr_ty, 6, 4]); // ArrayStride 4
        Self::emit(&mut builder.decorations, 71, &[buf_struct_ty, 2]); // Block
        Self::emit(&mut builder.decorations, 72, &[buf_struct_ty, 0, 35, 0]); // Offset 0
        Self::emit(&mut builder.decorations, 71, &[buf0, 34, 0]); // DescriptorSet 0
        Self::emit(&mut builder.decorations, 71, &[buf0, 33, 0]); // Binding 0
        if has_second_buffer {
            Self::emit(&mut builder.decorations, 71, &[buf0, 24]); // NonWritable
            let second = buf1.expect("second buffer id");
            Self::emit(&mut builder.decorations, 71, &[second, 34, 0]); // DescriptorSet 0
            Self::emit(&mut builder.decorations, 71, &[second, 33, 1]); // Binding 1
        }
        Self::emit(&mut builder.decorations, 71, &[push_struct_ty, 2]); // Block
        Self::emit(&mut builder.decorations, 72, &[push_struct_ty, 0, 35, 0]);
        Self::emit(&mut builder.decorations, 72, &[push_struct_ty, 1, 35, 4]);
        Self::emit(&mut builder.decorations, 72, &[push_struct_ty, 2, 35, 8]);
        Self::emit(&mut builder.decorations, 72, &[push_struct_ty, 3, 35, 12]);

        // Types, constants, globals
        Self::emit(&mut builder.types_and_globals, 19, &[void_ty]);
        Self::emit(&mut builder.types_and_globals, 33, &[fn_ty, void_ty]);
        Self::emit(&mut builder.types_and_globals, 20, &[bool_ty]);
        Self::emit(&mut builder.types_and_globals, 21, &[u32_ty, 32, 0]);
        Self::emit(&mut builder.types_and_globals, 22, &[f32_ty, 32]);
        Self::emit(&mut builder.types_and_globals, 23, &[v3u32_ty, u32_ty, 3]);
        Self::emit(&mut builder.types_and_globals, 32, &[ptr_in_v3u32, 1, v3u32_ty]);
        Self::emit(&mut builder.types_and_globals, 59, &[ptr_in_v3u32, gl_gid, 1]);

        Self::emit(&mut builder.types_and_globals, 29, &[rt_arr_ty, elem_ty]);
        Self::emit(&mut builder.types_and_globals, 30, &[buf_struct_ty, rt_arr_ty]);
        Self::emit(
            &mut builder.types_and_globals,
            32,
            &[ptr_sb_struct, 12, buf_struct_ty],
        );
        Self::emit(&mut builder.types_and_globals, 32, &[ptr_sb_elem, 12, elem_ty]);
        Self::emit(&mut builder.types_and_globals, 59, &[ptr_sb_struct, buf0, 12]);
        if let Some(second) = buf1 {
            Self::emit(&mut builder.types_and_globals, 59, &[ptr_sb_struct, second, 12]);
        }

        Self::emit(
            &mut builder.types_and_globals,
            30,
            &[push_struct_ty, u32_ty, u32_ty, u32_ty, elem_ty],
        );
        Self::emit(
            &mut builder.types_and_globals,
            32,
            &[ptr_pc_struct, 9, push_struct_ty],
        );
        Self::emit(&mut builder.types_and_globals, 32, &[ptr_pc_u32, 9, u32_ty]);
        if is_f32 {
            Self::emit(&mut builder.types_and_globals, 32, &[ptr_pc_param, 9, f32_ty]);
        }
        Self::emit(&mut builder.types_and_globals, 59, &[ptr_pc_struct, push_var, 9]);

        Self::emit(&mut builder.types_and_globals, 43, &[u32_ty, c0, 0]);
        Self::emit(&mut builder.types_and_globals, 43, &[u32_ty, c1, 1]);
        Self::emit(&mut builder.types_and_globals, 43, &[u32_ty, c2, 2]);
        Self::emit(&mut builder.types_and_globals, 43, &[u32_ty, c3, 3]);

        // Function body
        let entry_label = builder.id();
        let body_label = builder.id();
        let merge_label = builder.id();

        let gid = builder.id();
        let gx = builder.id();
        let gy = builder.id();
        let gz = builder.id();

        let count_ptr = builder.id();
        let count = builder.id();
        let row_ptr = builder.id();
        let row_stride = builder.id();
        let slice_ptr = builder.id();
        let slice_stride = builder.id();

        let gy_row = builder.id();
        let gz_slice = builder.id();
        let xy = builder.id();
        let idx = builder.id();
        let in_bounds = builder.id();

        Self::emit(&mut builder.body, 54, &[void_ty, main_fn, 0, fn_ty]);
        Self::emit(&mut builder.body, 248, &[entry_label]);
        Self::emit(&mut builder.body, 61, &[v3u32_ty, gid, gl_gid]);
        Self::emit(&mut builder.body, 81, &[u32_ty, gx, gid, 0]);
        Self::emit(&mut builder.body, 81, &[u32_ty, gy, gid, 1]);
        Self::emit(&mut builder.body, 81, &[u32_ty, gz, gid, 2]);

        Self::emit(&mut builder.body, 65, &[ptr_pc_u32, count_ptr, push_var, c0]);
        Self::emit(&mut builder.body, 61, &[u32_ty, count, count_ptr]);
        Self::emit(&mut builder.body, 65, &[ptr_pc_u32, row_ptr, push_var, c1]);
        Self::emit(&mut builder.body, 61, &[u32_ty, row_stride, row_ptr]);
        Self::emit(&mut builder.body, 65, &[ptr_pc_u32, slice_ptr, push_var, c2]);
        Self::emit(&mut builder.body, 61, &[u32_ty, slice_stride, slice_ptr]);

        Self::emit(&mut builder.body, 132, &[u32_ty, gy_row, gy, row_stride]);
        Self::emit(&mut builder.body, 132, &[u32_ty, gz_slice, gz, slice_stride]);
        Self::emit(&mut builder.body, 128, &[u32_ty, xy, gx, gy_row]);
        Self::emit(&mut builder.body, 128, &[u32_ty, idx, xy, gz_slice]);
        Self::emit(&mut builder.body, 176, &[bool_ty, in_bounds, idx, count]);

        Self::emit(&mut builder.body, 247, &[merge_label, 0]);
        Self::emit(&mut builder.body, 250, &[in_bounds, body_label, merge_label]);
        Self::emit(&mut builder.body, 248, &[body_label]);

        match op {
            KernelOp::WriteIndex => {
                let param_ptr = builder.id();
                let base = builder.id();
                let val = builder.id();
                let dst_ptr = builder.id();
                Self::emit(&mut builder.body, 65, &[ptr_pc_u32, param_ptr, push_var, c3]);
                Self::emit(&mut builder.body, 61, &[u32_ty, base, param_ptr]);
                Self::emit(&mut builder.body, 128, &[u32_ty, val, base, idx]);
                Self::emit(&mut builder.body, 65, &[ptr_sb_elem, dst_ptr, buf0, c0, idx]);
                Self::emit(&mut builder.body, 62, &[dst_ptr, val]);
            },
            KernelOp::CopyU32 => {
                let second = buf1.expect("second buffer id");
                let src_ptr = builder.id();
                let val = builder.id();
                let dst_ptr = builder.id();
                Self::emit(&mut builder.body, 65, &[ptr_sb_elem, src_ptr, buf0, c0, idx]);
                Self::emit(&mut builder.body, 61, &[u32_ty, val, src_ptr]);
                Self::emit(&mut builder.body, 65, &[ptr_sb_elem, dst_ptr, second, c0, idx]);
                Self::emit(&mut builder.body, 62, &[dst_ptr, val]);
            },
            KernelOp::BrightenInPlace => {
                let param_ptr = builder.id();
                let amount = builder.id();
                let elem_ptr = builder.id();
                let val = builder.id();
                let res = builder.id();
                Self::emit(&mut builder.body, 65, &[ptr_pc_param, param_ptr, push_var, c3]);
                Self::emit(&mut builder.body, 61, &[f32_ty, amount, param_ptr]);
                Self::emit(&mut builder.body, 65, &[ptr_sb_elem, elem_ptr, buf0, c0, idx]);
                Self::emit(&mut builder.body, 61, &[f32_ty, val, elem_ptr]);
                Self::emit(&mut builder.body, 129, &[f32_ty, res, val, amount]);
                Self::emit(&mut builder.body, 62, &[elem_ptr, res]);
            },
            KernelOp::BrightenInto => {
                let second = buf1.expect("second buffer id");
                let param_ptr = builder.id();
                let amount = builder.id();
                let src_ptr = builder.id();
                let val = builder.id();
                let res = builder.id();
                let dst_ptr = builder.id();
                Self::emit(&mut builder.body, 65, &[ptr_pc_param, param_ptr, push_var, c3]);
                Self::emit(&mut builder.body, 61, &[f32_ty, amount, param_ptr]);
                Self::emit(&mut builder.body, 65, &[ptr_sb_elem, src_ptr, buf0, c0, idx]);
                Self::emit(&mut builder.body, 61, &[f32_ty, val, src_ptr]);
                Self::emit(&mut builder.body, 129, &[f32_ty, res, val, amount]);
                Self::emit(&mut builder.body, 65, &[ptr_sb_elem, dst_ptr, second, c0, idx]);
                Self::emit(&mut builder.body, 62, &[dst_ptr, res]);
            },
            KernelOp::FillF32 => {
                let param_ptr = builder.id();
                let value = builder.id();
                let dst_ptr = builder.id();
                Self::emit(&mut builder.body, 65, &[ptr_pc_param, param_ptr, push_var, c3]);
                Self::emit(&mut builder.body, 61, &[f32_ty, value, param_ptr]);
                Self::emit(&mut builder.body, 65, &[ptr_sb_elem, dst_ptr, buf0, c0, idx]);
                Self::emit(&mut builder.body, 62, &[dst_ptr, value]);
            },
        }

        Self::emit(&mut builder.body, 249, &[merge_label]);
        Self::emit(&mut builder.body, 248, &[merge_label]);
        Self::emit(&mut builder.body, 253, &[]);
        Self::emit(&mut builder.body, 56, &[]);

        let mut words = Vec::with_capacity(
            32 + builder.decorations.len() + builder.types_and_globals.len() + builder.body.len(),
        );
        words.extend_from_slice(&[0x0723_0203, 0x0001_0300, 0, builder.next_id, 0]);
        Self::emit(&mut words, 17, &[1]); // OpCapability Shader
        Self::emit(&mut words, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
        Self::emit(&mut words, 15, &[5, main_fn, 0x6E69_616D, 0, gl_gid]); // OpEntryPoint GLCompute "main"
        Self::emit(&mut words, 16, &[main_fn, 17, WORKGROUP_X, 1, 1]); // OpExecutionMode LocalSize 64 1 1
        words.extend_from_slice(&builder.decorations);
        words.extend_from_slice(&builder.types_and_globals);
        words.extend_from_slice(&builder.body);

        let bytes: Vec<u8> = bytemuck::cast_slice(&words).to_vec();
        Box::leak(bytes.into_boxed_slice())
    }
}

#[cfg(feature = "metal")]
const MSL_WRITE_INDEX: &[u8] = br#"#include <metal_stdlib>
using namespace metal;
struct Push { uint count; uint row_stride; uint slice_stride; uint param; };
kernel void main0(device uint* out [[buffer(0)]], constant Push& push [[buffer(1)]], uint3 gid [[thread_position_in_grid]]) {
    uint idx = gid.x + gid.y * push.row_stride + gid.z * push.slice_stride;
    if (idx < push.count) { out[idx] = push.param + idx; }
}
"#;

#[cfg(feature = "metal")]
const MSL_COPY_U32: &[u8] = br#"#include <metal_stdlib>
using namespace metal;
struct Push { uint count; uint row_stride; uint slice_stride; uint param; };
kernel void main0(const device uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant Push& push [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
    uint idx = gid.x + gid.y * push.row_stride + gid.z * push.slice_stride;
    if (idx < push.count) { dst[idx] = src[idx]; }
}
"#;

#[cfg(feature = "metal")]
const MSL_BRIGHTEN_IN_PLACE: &[u8] = br#"#include <metal_stdlib>
using namespace metal;
struct Push { uint count; uint row_stride; uint slice_stride; float param; };
kernel void main0(device float* plane [[buffer(0)]], constant Push& push [[buffer(1)]], uint3 gid [[thread_position_in_grid]]) {
    uint idx = gid.x + gid.y * push.row_stride + gid.z * push.slice_stride;
    if (idx < push.count) { plane[idx] = plane[idx] + push.param; }
}
"#;

#[cfg(feature = "metal")]
const MSL_BRIGHTEN_INTO: &[u8] = br#"#include <metal_stdlib>
using namespace metal;
struct Push { uint count; uint row_stride; uint slice_stride; float param; };
kernel void main0(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant Push& push [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
    uint idx = gid.x + gid.y * push.row_stride + gid.z * push.slice_stride;
    if (idx < push.count) { dst[idx] = src[idx] + push.param; }
}
"#;

#[cfg(feature = "metal")]
const MSL_FILL_F32: &[u8] = br#"#include <metal_stdlib>
using namespace metal;
struct Push { uint count; uint row_stride; uint slice_stride; float param; };
kernel void main0(device float* plane [[buffer(0)]], constant Push& push [[buffer(1)]], uint3 gid [[thread_position_in_grid]]) {
    uint idx = gid.x + gid.y * push.row_stride + gid.z * push.slice_stride;
    if (idx < push.count) { plane[idx] = push.param; }
}
"#;

fn write_index_kernel() -> &'static KernelEntry {
    static KERNEL: OnceLock<KernelEntry> = OnceLock::new();
    KERNEL.get_or_init(|| KernelEntry {
        name: "test_write_index",
        #[cfg(feature = "vulkan")]
        entry: "main",
        #[cfg(feature = "vulkan")]
        spirv: SpirvBuilder::build(KernelOp::WriteIndex),
        #[cfg(feature = "vulkan")]
        spirv_dict: None,
        #[cfg(feature = "metal")]
        msl_entry: "main0",
        #[cfg(feature = "metal")]
        msl: MSL_WRITE_INDEX,
        #[cfg(feature = "metal")]
        msl_dict: None,
        spec_ids: &[],
        bindings: &[0],
        writable_bindings: 0b01,
        push_bytes: 16,
        workgroup: [WORKGROUP_X, 1, 1],
        #[cfg(feature = "vulkan")]
        subgroup_size: None,
        needs_f16: false,
        source_hash: 0x0001_0000_0000_0001,
    })
}

fn copy_u32_kernel() -> &'static KernelEntry {
    static KERNEL: OnceLock<KernelEntry> = OnceLock::new();
    KERNEL.get_or_init(|| KernelEntry {
        name: "test_copy_u32",
        #[cfg(feature = "vulkan")]
        entry: "main",
        #[cfg(feature = "vulkan")]
        spirv: SpirvBuilder::build(KernelOp::CopyU32),
        #[cfg(feature = "vulkan")]
        spirv_dict: None,
        #[cfg(feature = "metal")]
        msl_entry: "main0",
        #[cfg(feature = "metal")]
        msl: MSL_COPY_U32,
        #[cfg(feature = "metal")]
        msl_dict: None,
        spec_ids: &[],
        bindings: &[0, 1],
        writable_bindings: 0b10,
        push_bytes: 16,
        workgroup: [WORKGROUP_X, 1, 1],
        #[cfg(feature = "vulkan")]
        subgroup_size: None,
        needs_f16: false,
        source_hash: 0x0001_0000_0000_0002,
    })
}

fn brighten_in_place_kernel() -> &'static KernelEntry {
    static KERNEL: OnceLock<KernelEntry> = OnceLock::new();
    KERNEL.get_or_init(|| KernelEntry {
        name: "test_brighten_in_place",
        #[cfg(feature = "vulkan")]
        entry: "main",
        #[cfg(feature = "vulkan")]
        spirv: SpirvBuilder::build(KernelOp::BrightenInPlace),
        #[cfg(feature = "vulkan")]
        spirv_dict: None,
        #[cfg(feature = "metal")]
        msl_entry: "main0",
        #[cfg(feature = "metal")]
        msl: MSL_BRIGHTEN_IN_PLACE,
        #[cfg(feature = "metal")]
        msl_dict: None,
        spec_ids: &[],
        bindings: &[0],
        writable_bindings: 0b01,
        push_bytes: 16,
        workgroup: [WORKGROUP_X, 1, 1],
        #[cfg(feature = "vulkan")]
        subgroup_size: None,
        needs_f16: false,
        source_hash: 0x0001_0000_0000_0003,
    })
}

fn brighten_into_kernel() -> &'static KernelEntry {
    static KERNEL: OnceLock<KernelEntry> = OnceLock::new();
    KERNEL.get_or_init(|| KernelEntry {
        name: "test_brighten_into",
        #[cfg(feature = "vulkan")]
        entry: "main",
        #[cfg(feature = "vulkan")]
        spirv: SpirvBuilder::build(KernelOp::BrightenInto),
        #[cfg(feature = "vulkan")]
        spirv_dict: None,
        #[cfg(feature = "metal")]
        msl_entry: "main0",
        #[cfg(feature = "metal")]
        msl: MSL_BRIGHTEN_INTO,
        #[cfg(feature = "metal")]
        msl_dict: None,
        spec_ids: &[],
        bindings: &[0, 1],
        writable_bindings: 0b10,
        push_bytes: 16,
        workgroup: [WORKGROUP_X, 1, 1],
        #[cfg(feature = "vulkan")]
        subgroup_size: None,
        needs_f16: false,
        source_hash: 0x0001_0000_0000_0004,
    })
}

fn fill_f32_kernel() -> &'static KernelEntry {
    static KERNEL: OnceLock<KernelEntry> = OnceLock::new();
    KERNEL.get_or_init(|| KernelEntry {
        name: "test_fill_f32",
        #[cfg(feature = "vulkan")]
        entry: "main",
        #[cfg(feature = "vulkan")]
        spirv: SpirvBuilder::build(KernelOp::FillF32),
        #[cfg(feature = "vulkan")]
        spirv_dict: None,
        #[cfg(feature = "metal")]
        msl_entry: "main0",
        #[cfg(feature = "metal")]
        msl: MSL_FILL_F32,
        #[cfg(feature = "metal")]
        msl_dict: None,
        spec_ids: &[],
        bindings: &[0],
        writable_bindings: 0b01,
        push_bytes: 16,
        workgroup: [WORKGROUP_X, 1, 1],
        #[cfg(feature = "vulkan")]
        subgroup_size: None,
        needs_f16: false,
        source_hash: 0x0001_0000_0000_0005,
    })
}

fn strides(groups: [u32; 3]) -> (u32, u32) {
    let row_stride = groups[0].saturating_mul(WORKGROUP_X);
    let slice_stride = row_stride.saturating_mul(groups[1]);
    (row_stride, slice_stride)
}

/// Writes `base + idx` to each `u32` element `0..count` of `output`.
pub fn dispatch_write_index(
    client: &GpuClient,
    output: BufferRange<'_>,
    base: u32,
    count: u32,
    groups: [u32; 3],
) -> Result<(), GpuError> {
    if count == 0 || groups.contains(&0) {
        return Ok(());
    }

    let (row_stride, slice_stride) = strides(groups);
    let push = U32Push {
        count,
        row_stride,
        slice_stride,
        param: base,
    };
    let launch = Launch {
        kernel: write_index_kernel(),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &[output],
        groups,
    };
    client.dispatch(&launch)
}

/// Copies `count` `u32` elements from `input` to `output`.
pub fn dispatch_copy_u32(
    client: &GpuClient,
    input: BufferRange<'_>,
    output: BufferRange<'_>,
    count: u32,
    groups: [u32; 3],
) -> Result<(), GpuError> {
    if count == 0 || groups.contains(&0) {
        return Ok(());
    }

    let (row_stride, slice_stride) = strides(groups);
    let push = U32Push {
        count,
        row_stride,
        slice_stride,
        param: 0,
    };
    let launch = Launch {
        kernel: copy_u32_kernel(),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &[input, output],
        groups,
    };
    client.dispatch(&launch)
}

/// Adds `amount` in place to `count` `f32` elements in `plane`.
pub fn dispatch_brighten_in_place(
    client: &GpuClient,
    plane: BufferRange<'_>,
    amount: f32,
    count: u32,
    groups: [u32; 3],
) -> Result<(), GpuError> {
    if count == 0 || groups.contains(&0) {
        return Ok(());
    }

    let (row_stride, slice_stride) = strides(groups);
    let push = F32Push {
        count,
        row_stride,
        slice_stride,
        param: amount,
    };
    let launch = Launch {
        kernel: brighten_in_place_kernel(),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &[plane],
        groups,
    };
    client.dispatch(&launch)
}

/// Writes `input[i] + amount` to `output[i]` for `count` `f32` elements.
pub fn dispatch_brighten_into(
    client: &GpuClient,
    input: BufferRange<'_>,
    output: BufferRange<'_>,
    amount: f32,
    count: u32,
    groups: [u32; 3],
) -> Result<(), GpuError> {
    if count == 0 || groups.contains(&0) {
        return Ok(());
    }

    let (row_stride, slice_stride) = strides(groups);
    let push = F32Push {
        count,
        row_stride,
        slice_stride,
        param: amount,
    };
    let launch = Launch {
        kernel: brighten_into_kernel(),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &[input, output],
        groups,
    };
    client.dispatch(&launch)
}

/// Fills `count` `f32` elements of `plane` with `value`.
pub fn dispatch_fill_f32(
    client: &GpuClient,
    plane: BufferRange<'_>,
    value: f32,
    count: u32,
    groups: [u32; 3],
) -> Result<(), GpuError> {
    if count == 0 || groups.contains(&0) {
        return Ok(());
    }

    let (row_stride, slice_stride) = strides(groups);
    let push = F32Push {
        count,
        row_stride,
        slice_stride,
        param: value,
    };
    let launch = Launch {
        kernel: fill_f32_kernel(),
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &[plane],
        groups,
    };
    client.dispatch(&launch)
}

#[cfg(all(test, feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
mod tests {
    use super::*;
    use crate::{Backend, test_device, workgroups_1d};

    #[test]
    fn f32_test_kernels_fill_and_brighten_cleanly() {
        let backend = Backend::open_default(test_device()).expect("a backend should open");
        let client = backend.client();
        let count = 128_u32;
        let groups = workgroups_1d(count as usize, WORKGROUP_X, client.properties().max_workgroups);

        let a = client.alloc(u64::from(count) * 4).expect("alloc a");
        let b = client.alloc(u64::from(count) * 4).expect("alloc b");

        dispatch_fill_f32(client, a.whole(), 1.5, count, groups).expect("fill");
        dispatch_brighten_in_place(client, a.whole(), 0.25, count, groups).expect("brighten in place");
        dispatch_brighten_into(client, a.whole(), b.whole(), 0.5, count, groups).expect("brighten into");

        let values_a = client.read::<f32>(&a).expect("read a");
        let values_b = client.read::<f32>(&b).expect("read b");

        assert!(values_a.iter().all(|&v| (v - 1.75).abs() < 1e-6));
        assert!(values_b.iter().all(|&v| (v - 2.25).abs() < 1e-6));
    }
}
