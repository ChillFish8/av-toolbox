use av_toolbox_shader_common::coords::linear_id_2d;
use av_toolbox_shader_common::packed::{pack_u8x4, pack_u16x2};
use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::{load_u8, load_u16};

const GREY_WEIGHT_R: f32 = 0.2126;
const GREY_WEIGHT_G: f32 = 0.7152;
const GREY_WEIGHT_B: f32 = 0.0722;

const MIDDLE_STOP: usize = 3;
const LAST_STOP: usize = 6;
const BASE: usize = 9;
const GAIN: usize = 10;
const OPACITY: usize = 3;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PaintRgbPush {
    pub samples: u32,
    pub words: u32,
    pub row_stride: u32,
    pub scale: f32,
    pub floor: f32,
    pub offset: f32,
    pub span: f32,
    pub largest: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PaintLumaPush {
    pub samples: u32,
    pub words: u32,
    pub row_stride: u32,
    pub scale: f32,
    pub floor: f32,
    pub luma_offset: f32,
    pub luma_scale: f32,
    pub weight_red: f32,
    pub weight_blue: f32,
    pub largest: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PaintChromaPush {
    pub samples: u32,
    pub words: u32,
    pub row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub chroma_width: u32,
    pub width_shift: u32,
    pub height_shift: u32,
    pub scale: f32,
    pub floor: f32,
    pub luma_offset: f32,
    pub luma_scale: f32,
    pub chroma_offset: f32,
    pub chroma_scale: f32,
    pub weight_red: f32,
    pub weight_blue: f32,
    pub largest: f32,
}

#[inline(always)]
fn strength(value: f32, scale: f32, floor: f32) -> f32 {
    let defined = if value.is_nan() { 0.0 } else { value };
    let lifted = (defined / scale - floor) / (1.0 - floor);
    lifted.clamp(0.0, 1.0)
}

#[inline(always)]
fn normalised(code: f32, offset: f32, scale: f32) -> f32 {
    let fraction = (code - offset) / scale;
    fraction.clamp(0.0, 1.0)
}

#[inline(always)]
fn overlaid_channel(palette: &[f32], channel: usize, grey: f32, pixel_strength: f32) -> f32 {
    let opacity = unsafe { *palette.index_unchecked(OPACITY) };
    let colour = unsafe { *palette.index_unchecked(channel) };
    let cover = opacity * pixel_strength;
    grey * (1.0 - cover) + colour * cover
}

#[inline(always)]
fn multiplied_channel(palette: &[f32], channel: usize, grey: f32, pixel_strength: f32) -> f32 {
    let base = unsafe { *palette.index_unchecked(BASE) };
    let gain = unsafe { *palette.index_unchecked(GAIN) };
    let brightness = base + gain * grey;

    let first_stop = unsafe { *palette.index_unchecked(channel) };
    let middle_stop = unsafe { *palette.index_unchecked(MIDDLE_STOP + channel) };
    let last_stop = unsafe { *palette.index_unchecked(LAST_STOP + channel) };

    let (from, to, fraction) = if pixel_strength <= 0.5 {
        (first_stop, middle_stop, pixel_strength * 2.0)
    } else {
        (middle_stop, last_stop, (pixel_strength - 0.5) * 2.0)
    };

    let tint = from + (to - from) * fraction;
    brightness * tint
}

#[inline(always)]
fn colour_channel(palette: &[f32], channel: usize, grey: f32, pixel_strength: f32, overlays: u32) -> f32 {
    if overlays != 0 {
        overlaid_channel(palette, channel, grey, pixel_strength)
    } else {
        multiplied_channel(palette, channel, grey, pixel_strength)
    }
}

#[inline(always)]
fn encode_int(value: f32, offset: f32, scale: f32, largest: f32) -> u32 {
    let code = offset + scale * value;
    let rounded = (code + 0.5).floor();
    rounded.clamp(0.0, largest) as u32
}

#[inline(always)]
fn encode_float(value: f32, offset: f32, scale: f32) -> f32 {
    offset + scale * value
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal YUV shading helper")]
fn painted_yuv(
    luma_code: f32,
    value: f32,
    palette: &[f32],
    scale: f32,
    floor: f32,
    luma_offset: f32,
    luma_scale: f32,
    weight_red: f32,
    weight_blue: f32,
    overlays: u32,
) -> (f32, f32, f32) {
    let grey = normalised(luma_code, luma_offset, luma_scale);
    let pixel_strength = strength(value, scale, floor);
    let red = colour_channel(palette, 0, grey, pixel_strength, overlays);
    let green = colour_channel(palette, 1, grey, pixel_strength, overlays);
    let blue = colour_channel(palette, 2, grey, pixel_strength, overlays);

    let weight_green = 1.0 - weight_red - weight_blue;
    let luma = weight_red * red + weight_green * green + weight_blue * blue;
    let blue_difference = (blue - luma) / (2.0 * (1.0 - weight_blue));
    let red_difference = (red - luma) / (2.0 * (1.0 - weight_red));

    (luma, blue_difference, red_difference)
}

#[inline(always)]
fn rgb_pixel(
    red_value: f32,
    green_value: f32,
    blue_value: f32,
    map_value: f32,
    palette: &[f32],
    push: &PaintRgbPush,
    overlays: u32,
) -> (f32, f32, f32) {
    let red_grey = GREY_WEIGHT_R * normalised(red_value, push.offset, push.span);
    let green_grey = GREY_WEIGHT_G * normalised(green_value, push.offset, push.span);
    let blue_grey = GREY_WEIGHT_B * normalised(blue_value, push.offset, push.span);
    let grey = red_grey + green_grey + blue_grey;
    let pixel_strength = strength(map_value, push.scale, push.floor);

    let red_colour = colour_channel(palette, 0, grey, pixel_strength, overlays);
    let green_colour = colour_channel(palette, 1, grey, pixel_strength, overlays);
    let blue_colour = colour_channel(palette, 2, grey, pixel_strength, overlays);
    (red_colour, green_colour, blue_colour)
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal RGB lane helper")]
fn rgb_lane_u8(
    red: &[u32],
    green: &[u32],
    blue: &[u32],
    values: &[f32],
    palette: &[f32],
    push: &PaintRgbPush,
    overlays: u32,
    index: u32,
) -> (u32, u32, u32) {
    if index >= push.samples {
        return (0, 0, 0);
    }

    let r_val = load_u8(red, index) as f32;
    let g_val = load_u8(green, index) as f32;
    let b_val = load_u8(blue, index) as f32;
    let map_val = unsafe { *values.index_unchecked(index as usize) };
    let (r_col, g_col, b_col) = rgb_pixel(r_val, g_val, b_val, map_val, palette, push, overlays);

    let r_code = encode_int(r_col, push.offset, push.span, push.largest);
    let g_code = encode_int(g_col, push.offset, push.span, push.largest);
    let b_code = encode_int(b_col, push.offset, push.span, push.largest);
    (r_code, g_code, b_code)
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "internal RGB lane helper")]
fn rgb_lane_u16(
    red: &[u32],
    green: &[u32],
    blue: &[u32],
    values: &[f32],
    palette: &[f32],
    push: &PaintRgbPush,
    overlays: u32,
    index: u32,
) -> (u32, u32, u32) {
    if index >= push.samples {
        return (0, 0, 0);
    }

    let r_val = load_u16(red, index) as f32;
    let g_val = load_u16(green, index) as f32;
    let b_val = load_u16(blue, index) as f32;
    let map_val = unsafe { *values.index_unchecked(index as usize) };
    let (r_col, g_col, b_col) = rgb_pixel(r_val, g_val, b_val, map_val, palette, push, overlays);

    let r_code = encode_int(r_col, push.offset, push.span, push.largest);
    let g_code = encode_int(g_col, push.offset, push.span, push.largest);
    let b_code = encode_int(b_col, push.offset, push.span, push.largest);
    (r_code, g_code, b_code)
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(clippy::too_many_arguments, reason = "SPIR-V compute entry point")]
pub fn paint_rgb_u8(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PaintRgbPush,
    #[spirv(spec_constant(id = 0, default = 0))] overlays: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] red: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] green: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] blue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] palette: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] red_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] green_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] blue_out: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 4;
    let (r0, g0, b0) = rgb_lane_u8(red, green, blue, values, palette, push, overlays, base);
    let (r1, g1, b1) = rgb_lane_u8(red, green, blue, values, palette, push, overlays, base + 1);
    let (r2, g2, b2) = rgb_lane_u8(red, green, blue, values, palette, push, overlays, base + 2);
    let (r3, g3, b3) = rgb_lane_u8(red, green, blue, values, palette, push, overlays, base + 3);

    unsafe {
        *red_out.index_unchecked_mut(word_index as usize) = pack_u8x4(r0, r1, r2, r3);
        *green_out.index_unchecked_mut(word_index as usize) = pack_u8x4(g0, g1, g2, g3);
        *blue_out.index_unchecked_mut(word_index as usize) = pack_u8x4(b0, b1, b2, b3);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(clippy::too_many_arguments, reason = "SPIR-V compute entry point")]
pub fn paint_rgb_u16(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PaintRgbPush,
    #[spirv(spec_constant(id = 0, default = 0))] overlays: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] red: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] green: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] blue: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] palette: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] red_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] green_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] blue_out: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 2;
    let (r0, g0, b0) = rgb_lane_u16(red, green, blue, values, palette, push, overlays, base);
    let (r1, g1, b1) = rgb_lane_u16(red, green, blue, values, palette, push, overlays, base + 1);

    unsafe {
        *red_out.index_unchecked_mut(word_index as usize) = pack_u16x2(r0, r1);
        *green_out.index_unchecked_mut(word_index as usize) = pack_u16x2(g0, g1);
        *blue_out.index_unchecked_mut(word_index as usize) = pack_u16x2(b0, b1);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(clippy::too_many_arguments, reason = "SPIR-V compute entry point")]
pub fn paint_rgb_f32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PaintRgbPush,
    #[spirv(spec_constant(id = 0, default = 0))] overlays: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] red: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] green: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] blue: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] palette: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] red_out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] green_out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] blue_out: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let r_val = unsafe { *red.index_unchecked(index as usize) };
    let g_val = unsafe { *green.index_unchecked(index as usize) };
    let b_val = unsafe { *blue.index_unchecked(index as usize) };
    let map_val = unsafe { *values.index_unchecked(index as usize) };
    let (r_col, g_col, b_col) = rgb_pixel(r_val, g_val, b_val, map_val, palette, push, overlays);

    unsafe {
        *red_out.index_unchecked_mut(index as usize) = encode_float(r_col, push.offset, push.span);
        *green_out.index_unchecked_mut(index as usize) = encode_float(g_col, push.offset, push.span);
        *blue_out.index_unchecked_mut(index as usize) = encode_float(b_col, push.offset, push.span);
    }
}

#[inline(always)]
fn luma_lane_u8(
    luma: &[u32],
    values: &[f32],
    palette: &[f32],
    push: &PaintLumaPush,
    overlays: u32,
    index: u32,
) -> u32 {
    if index >= push.samples {
        return 0;
    }

    let luma_code = load_u8(luma, index) as f32;
    let map_val = unsafe { *values.index_unchecked(index as usize) };
    let (painted, _, _) = painted_yuv(
        luma_code,
        map_val,
        palette,
        push.scale,
        push.floor,
        push.luma_offset,
        push.luma_scale,
        push.weight_red,
        push.weight_blue,
        overlays,
    );
    encode_int(painted, push.luma_offset, push.luma_scale, push.largest)
}

#[inline(always)]
fn luma_lane_u16(
    luma: &[u32],
    values: &[f32],
    palette: &[f32],
    push: &PaintLumaPush,
    overlays: u32,
    index: u32,
) -> u32 {
    if index >= push.samples {
        return 0;
    }

    let luma_code = load_u16(luma, index) as f32;
    let map_val = unsafe { *values.index_unchecked(index as usize) };
    let (painted, _, _) = painted_yuv(
        luma_code,
        map_val,
        palette,
        push.scale,
        push.floor,
        push.luma_offset,
        push.luma_scale,
        push.weight_red,
        push.weight_blue,
        overlays,
    );
    encode_int(painted, push.luma_offset, push.luma_scale, push.largest)
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn paint_luma_u8(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PaintLumaPush,
    #[spirv(spec_constant(id = 0, default = 0))] overlays: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] palette: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] luma_out: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 4;
    let l0 = luma_lane_u8(luma, values, palette, push, overlays, base);
    let l1 = luma_lane_u8(luma, values, palette, push, overlays, base + 1);
    let l2 = luma_lane_u8(luma, values, palette, push, overlays, base + 2);
    let l3 = luma_lane_u8(luma, values, palette, push, overlays, base + 3);

    unsafe {
        *luma_out.index_unchecked_mut(word_index as usize) = pack_u8x4(l0, l1, l2, l3);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn paint_luma_u16(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PaintLumaPush,
    #[spirv(spec_constant(id = 0, default = 0))] overlays: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] palette: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] luma_out: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 2;
    let l0 = luma_lane_u16(luma, values, palette, push, overlays, base);
    let l1 = luma_lane_u16(luma, values, palette, push, overlays, base + 1);

    unsafe {
        *luma_out.index_unchecked_mut(word_index as usize) = pack_u16x2(l0, l1);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
pub fn paint_luma_f32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PaintLumaPush,
    #[spirv(spec_constant(id = 0, default = 0))] overlays: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] palette: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] luma_out: &mut [f32],
) {
    let index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if index >= push.samples {
        return;
    }

    let luma_code = unsafe { *luma.index_unchecked(index as usize) };
    let map_val = unsafe { *values.index_unchecked(index as usize) };
    let (painted, _, _) = painted_yuv(
        luma_code,
        map_val,
        palette,
        push.scale,
        push.floor,
        push.luma_offset,
        push.luma_scale,
        push.weight_red,
        push.weight_blue,
        overlays,
    );

    unsafe {
        *luma_out.index_unchecked_mut(index as usize) =
            encode_float(painted, push.luma_offset, push.luma_scale);
    }
}

#[inline(always)]
fn chroma_lane_u8(
    luma: &[u32],
    values: &[f32],
    palette: &[f32],
    push: &PaintChromaPush,
    overlays: u32,
    position: u32,
) -> (u32, u32) {
    if position >= push.samples {
        return (0, 0);
    }

    let chroma_column = position % push.chroma_width;
    let chroma_row = position / push.chroma_width;
    let first_column = chroma_column << push.width_shift;
    let first_row = chroma_row << push.height_shift;
    let end_column = ((chroma_column + 1) << push.width_shift).min(push.width);
    let end_row = ((chroma_row + 1) << push.height_shift).min(push.height);

    let mut blue_total = 0.0f32;
    let mut red_total = 0.0f32;
    let mut count = 0.0f32;

    let mut row = first_row;
    while row < end_row {
        let mut column = first_column;
        while column < end_column {
            let index = row * push.width + column;
            let luma_code = load_u8(luma, index) as f32;
            let map_val = unsafe { *values.index_unchecked(index as usize) };
            let (_, blue_diff, red_diff) = painted_yuv(
                luma_code,
                map_val,
                palette,
                push.scale,
                push.floor,
                push.luma_offset,
                push.luma_scale,
                push.weight_red,
                push.weight_blue,
                overlays,
            );
            blue_total += blue_diff;
            red_total += red_diff;
            count += 1.0;
            column += 1;
        }
        row += 1;
    }

    let blue_code = encode_int(
        blue_total / count,
        push.chroma_offset,
        push.chroma_scale,
        push.largest,
    );
    let red_code = encode_int(
        red_total / count,
        push.chroma_offset,
        push.chroma_scale,
        push.largest,
    );
    (blue_code, red_code)
}

#[inline(always)]
fn chroma_lane_u16(
    luma: &[u32],
    values: &[f32],
    palette: &[f32],
    push: &PaintChromaPush,
    overlays: u32,
    position: u32,
) -> (u32, u32) {
    if position >= push.samples {
        return (0, 0);
    }

    let chroma_column = position % push.chroma_width;
    let chroma_row = position / push.chroma_width;
    let first_column = chroma_column << push.width_shift;
    let first_row = chroma_row << push.height_shift;
    let end_column = ((chroma_column + 1) << push.width_shift).min(push.width);
    let end_row = ((chroma_row + 1) << push.height_shift).min(push.height);

    let mut blue_total = 0.0f32;
    let mut red_total = 0.0f32;
    let mut count = 0.0f32;

    let mut row = first_row;
    while row < end_row {
        let mut column = first_column;
        while column < end_column {
            let index = row * push.width + column;
            let luma_code = load_u16(luma, index) as f32;
            let map_val = unsafe { *values.index_unchecked(index as usize) };
            let (_, blue_diff, red_diff) = painted_yuv(
                luma_code,
                map_val,
                palette,
                push.scale,
                push.floor,
                push.luma_offset,
                push.luma_scale,
                push.weight_red,
                push.weight_blue,
                overlays,
            );
            blue_total += blue_diff;
            red_total += red_diff;
            count += 1.0;
            column += 1;
        }
        row += 1;
    }

    let blue_code = encode_int(
        blue_total / count,
        push.chroma_offset,
        push.chroma_scale,
        push.largest,
    );
    let red_code = encode_int(
        red_total / count,
        push.chroma_offset,
        push.chroma_scale,
        push.largest,
    );
    (blue_code, red_code)
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(clippy::too_many_arguments, reason = "SPIR-V compute entry point")]
pub fn paint_chroma_u8(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PaintChromaPush,
    #[spirv(spec_constant(id = 0, default = 0))] overlays: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] palette: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] blue_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] red_out: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 4;
    let (b0, r0) = chroma_lane_u8(luma, values, palette, push, overlays, base);
    let (b1, r1) = chroma_lane_u8(luma, values, palette, push, overlays, base + 1);
    let (b2, r2) = chroma_lane_u8(luma, values, palette, push, overlays, base + 2);
    let (b3, r3) = chroma_lane_u8(luma, values, palette, push, overlays, base + 3);

    unsafe {
        *blue_out.index_unchecked_mut(word_index as usize) = pack_u8x4(b0, b1, b2, b3);
        *red_out.index_unchecked_mut(word_index as usize) = pack_u8x4(r0, r1, r2, r3);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(clippy::too_many_arguments, reason = "SPIR-V compute entry point")]
pub fn paint_chroma_u16(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PaintChromaPush,
    #[spirv(spec_constant(id = 0, default = 0))] overlays: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] palette: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] blue_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] red_out: &mut [u32],
) {
    let word_index = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if word_index >= push.words {
        return;
    }

    let base = word_index * 2;
    let (b0, r0) = chroma_lane_u16(luma, values, palette, push, overlays, base);
    let (b1, r1) = chroma_lane_u16(luma, values, palette, push, overlays, base + 1);

    unsafe {
        *blue_out.index_unchecked_mut(word_index as usize) = pack_u16x2(b0, b1);
        *red_out.index_unchecked_mut(word_index as usize) = pack_u16x2(r0, r1);
    }
}

#[spirv(compute(threads(256, 1, 1)))]
#[expect(clippy::too_many_arguments, reason = "SPIR-V compute entry point")]
pub fn paint_chroma_f32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] push: &PaintChromaPush,
    #[spirv(spec_constant(id = 0, default = 0))] overlays: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] luma: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] palette: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] blue_out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] red_out: &mut [f32],
) {
    let position = linear_id_2d(global_id.x, global_id.y, push.row_stride);
    if position >= push.samples {
        return;
    }

    let chroma_column = position % push.chroma_width;
    let chroma_row = position / push.chroma_width;
    let first_column = chroma_column << push.width_shift;
    let first_row = chroma_row << push.height_shift;
    let end_column = ((chroma_column + 1) << push.width_shift).min(push.width);
    let end_row = ((chroma_row + 1) << push.height_shift).min(push.height);

    let mut blue_total = 0.0f32;
    let mut red_total = 0.0f32;
    let mut count = 0.0f32;

    let mut row = first_row;
    while row < end_row {
        let mut column = first_column;
        while column < end_column {
            let index = (row * push.width + column) as usize;
            let luma_code = unsafe { *luma.index_unchecked(index) };
            let map_val = unsafe { *values.index_unchecked(index) };
            let (_, blue_diff, red_diff) = painted_yuv(
                luma_code,
                map_val,
                palette,
                push.scale,
                push.floor,
                push.luma_offset,
                push.luma_scale,
                push.weight_red,
                push.weight_blue,
                overlays,
            );
            blue_total += blue_diff;
            red_total += red_diff;
            count += 1.0;
            column += 1;
        }
        row += 1;
    }

    let blue_code = encode_float(blue_total / count, push.chroma_offset, push.chroma_scale);
    let red_code = encode_float(red_total / count, push.chroma_offset, push.chroma_scale);
    unsafe {
        *blue_out.index_unchecked_mut(position as usize) = blue_code;
        *red_out.index_unchecked_mut(position as usize) = red_code;
    }
}
