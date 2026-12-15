use crate::deband::{DebandParams, advance, unit};

/// The sample nearest to `offset_x`, `offset_y` from the centre of `column`, `row`, clamped to the
/// plane.
fn nearest(
    input: &[u16],
    width: u32,
    height: u32,
    column: u32,
    row: u32,
    offset_x: f32,
    offset_y: f32,
) -> f32 {
    let x = (column as f32 + 0.5 + offset_x).floor();
    let y = (row as f32 + 0.5 + offset_y).floor();
    let cast_x = x.clamp(0.0, (width - 1) as f32) as u32;
    let cast_y = y.clamp(0.0, (height - 1) as f32) as u32;
    let clamped_x = u32::min(cast_x, width - 1);
    let clamped_y = u32::min(cast_y, height - 1);

    f32::from(input[(clamped_y * width + clamped_x) as usize])
}

/// Debands a plane on the CPU, rounded and clamped to whole codes.
pub fn reference_deband(
    input: &[u16],
    width: u32,
    height: u32,
    params: &DebandParams,
    salt: u32,
) -> Vec<u16> {
    let codes = reference_deband_codes(input, width, height, params, salt);

    codes
        .iter()
        .map(|code| {
            let scaled = (code + 0.5).floor();
            let clamped = scaled.clamp(0.0, params.peak);
            clamped as u16
        })
        .collect()
}

/// Debands a plane on the CPU into unrounded code values, mirroring [deband](crate::deband::deband).
pub fn reference_deband_codes(
    input: &[u16],
    width: u32,
    height: u32,
    params: &DebandParams,
    salt: u32,
) -> Vec<f32> {
    let threshold = params.threshold / 1000.0;
    let grain = params.grain / 1000.0;
    let neutral = params.neutral / params.peak;
    let draws = params.draws();

    let mut output = Vec::with_capacity(input.len());
    for row in 0..height {
        for column in 0..width {
            let centre = f32::from(input[(row * width + column) as usize]);
            let mut state = [column, row, salt];
            let mut result = centre / params.peak;

            for draw in 0..draws {
                advance(&mut state);
                let first = unit(state[0]);
                let second = unit(state[1]);

                if draw < params.iterations {
                    let step = (draw + 1) as f32;
                    let distance = first * step * params.radius;
                    let angle = second * std::f32::consts::TAU;
                    let offset_x = distance * angle.cos();
                    let offset_y = distance * angle.sin();

                    let total = nearest(input, width, height, column, row, offset_x, offset_y)
                        + nearest(input, width, height, column, row, -offset_x, offset_y)
                        + nearest(input, width, height, column, row, -offset_x, -offset_y)
                        + nearest(input, width, height, column, row, offset_x, -offset_y);
                    let average = total / (4.0 * params.peak);
                    let bound = threshold / step;

                    if (result - average).abs() <= bound {
                        result = average;
                    }
                } else {
                    let strength = (result - neutral).abs().min(grain);
                    result += strength * (first - 0.5);
                }
            }

            output.push(result * params.peak);
        }
    }

    output
}
