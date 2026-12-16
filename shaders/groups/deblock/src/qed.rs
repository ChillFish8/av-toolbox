use av_toolbox_shader_common::coords::linear_id_2d;
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::rounding::rounded_product;
use crate::{load_u8, load_u16, store_u8_atomic, store_u16_atomic};

const CHANGE_SCALE: f32 = 1.01;

const COSINES: [f32; 8] = [
    0.98078525,
    0.8314696,
    0.55557024,
    0.19509032,
    -0.19509032,
    -0.55557024,
    -0.8314696,
    -0.98078525,
];

#[repr(C)]
#[derive(Copy, Clone)]
pub struct QedPush {
    pub width: u32,
    pub height: u32,
    pub blocks_across: u32,
    pub blocks: u32,
    pub row_stride: u32,
    pub peak: f32,
    pub neutral: f32,
    pub opaque_zero: u32,
}

struct BlockSums {
    total: f32,
    row_weighted: f32,
    column_weighted: f32,
    cross: f32,
}

#[inline(always)]
fn lowpass_mirror(index: u32, length: u32) -> u32 {
    if index < length {
        index
    } else if index < 2 * length {
        2 * length - 1 - index
    } else {
        0
    }
}

#[inline(always)]
fn is_border(column: u32, row: u32) -> bool {
    let column_place = column % 8;
    let row_place = row % 8;

    column_place == 0 || column_place == 7 || row_place == 0 || row_place == 7
}

#[inline(always)]
fn change_at(
    source: &[u32],
    strong: &[u32],
    changes: &[f32],
    column: u32,
    row: u32,
    push: &QedPush,
    sample_kind: u32,
) -> f32 {
    if !is_border(column, row) {
        return push.neutral;
    }

    let index = row * push.width + column;
    if sample_kind == 2 {
        let source_val = f32::from_bits(unsafe { *source.index_unchecked(index as usize) });
        let strong_val = f32::from_bits(unsafe { *strong.index_unchecked(index as usize) });
        let difference = source_val - strong_val;
        rounded_product(difference, CHANGE_SCALE, push.opaque_zero)
    } else {
        let source_val = if sample_kind == 0 {
            load_u8(source, index) as i32
        } else {
            load_u16(source, index) as i32
        };
        let strong_val = if sample_kind == 0 {
            load_u8(strong, index) as i32
        } else {
            load_u16(strong, index) as i32
        };
        let largest = push.peak as i32;
        let difference = source_val - strong_val;
        let kept = difference.clamp(-largest, largest);
        let entry = (kept + largest) as usize;
        unsafe { *changes.index_unchecked(entry) }
    }
}

#[inline(always)]
fn block_sums(values: &[f32; 64], opaque_zero: u32) -> BlockSums {
    let mut rows = [0.0f32; 8];
    let mut columns = [0.0f32; 8];

    let mut line = 0usize;
    while line < 8 {
        let mut row_total = 0.0f32;
        let mut column_total = 0.0f32;

        let mut place = 0usize;
        while place < 8 {
            row_total += values[line * 8 + place];
            column_total += values[place * 8 + line];
            place += 1;
        }

        rows[line] = row_total;
        columns[line] = column_total;
        line += 1;
    }

    let mut total = 0.0f32;
    let mut line_index = 0usize;
    while line_index < 8 {
        total += rows[line_index];
        line_index += 1;
    }

    let mut row_weighted = 0.0f32;
    let mut column_weighted = 0.0f32;
    let mut cross = 0.0f32;

    let mut outer = 0usize;
    while outer < 4 {
        let mirrored = 7 - outer;
        let outer_weight = COSINES[outer];
        let row_difference = rows[outer] - rows[mirrored];
        let column_difference = columns[outer] - columns[mirrored];
        let mut part = 0.0f32;

        row_weighted += rounded_product(outer_weight, row_difference, opaque_zero);
        column_weighted += rounded_product(outer_weight, column_difference, opaque_zero);

        let mut inner = 0usize;
        while inner < 4 {
            let inner_weight = COSINES[inner];
            let near = values[outer * 8 + inner] - values[outer * 8 + 7 - inner];
            let far = values[mirrored * 8 + inner] - values[mirrored * 8 + 7 - inner];

            part += rounded_product(inner_weight, near - far, opaque_zero);
            inner += 1;
        }

        cross += rounded_product(outer_weight, part, opaque_zero);
        outer += 1;
    }

    BlockSums {
        total,
        row_weighted,
        column_weighted,
        cross,
    }
}

#[inline(always)]
fn round_half_away(value: f32) -> f32 {
    let lower = value.floor();
    let upper = value.ceil();

    if value >= 0.0 {
        if value - lower >= 0.5 { lower + 1.0 } else { lower }
    } else if upper - value >= 0.5 {
        upper - 1.0
    } else {
        upper
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn qed_interiors(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &QedPush,
    #[spirv(spec_constant(id = 0, default = 0))] sample_kind: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] strong: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] changes: &[f32],
) {
    let block = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if block >= push.blocks {
        return;
    }

    let left = (block % push.blocks_across) * 8;
    let top = (block / push.blocks_across) * 8;

    if left + 1 >= push.width || top + 1 >= push.height {
        return;
    }

    let mut values = [0.0f32; 64];

    let mut row = 0usize;
    while row < 8 {
        let source_row = lowpass_mirror(top + row as u32, push.height);

        let mut column = 0usize;
        while column < 8 {
            let source_column = lowpass_mirror(left + column as u32, push.width);
            values[row * 8 + column] = change_at(
                source,
                strong,
                changes,
                source_column,
                source_row,
                push,
                sample_kind,
            );
            column += 1;
        }
        row += 1;
    }

    let sums = block_sums(&values, push.opaque_zero);
    let mean = sums.total * 0.015625;
    let row_part = sums.row_weighted * 0.03125;
    let column_part = sums.column_weighted * 0.03125;
    let cross_part = sums.cross * 0.0625;

    let mut out_row = 1usize;
    while out_row < 7 {
        let y = top + out_row as u32;

        if y < push.height {
            let row_weight = COSINES[out_row];
            let row_value = mean + rounded_product(row_weight, row_part, push.opaque_zero);

            let mut out_col = 1usize;
            while out_col < 7 {
                let x = left + out_col as u32;

                if x < push.width {
                    let column_weight = COSINES[out_col];
                    let cross_weight = row_weight * column_weight;
                    let with_column =
                        row_value + rounded_product(column_weight, column_part, push.opaque_zero);
                    let lowpass = with_column + rounded_product(cross_weight, cross_part, push.opaque_zero);
                    let index = y * push.width + x;

                    if sample_kind == 2 {
                        let original = f32::from_bits(unsafe { *source.index_unchecked(index as usize) });
                        let value = original - lowpass;
                        unsafe {
                            *output.index_unchecked_mut(index as usize) = value.to_bits();
                        }
                    } else {
                        let original = if sample_kind == 0 {
                            load_u8(source, index) as f32
                        } else {
                            load_u16(source, index) as f32
                        };
                        let rounded = round_half_away(lowpass);
                        let stored = rounded.clamp(0.0, push.peak);
                        let moved = original - (stored - push.neutral);
                        let clamped = moved.clamp(0.0, push.peak) as u32;

                        if sample_kind == 0 {
                            store_u8_atomic(output, index, clamped);
                        } else {
                            store_u16_atomic(output, index, clamped);
                        }
                    }
                }
                out_col += 1;
            }
        }
        out_row += 1;
    }
}
