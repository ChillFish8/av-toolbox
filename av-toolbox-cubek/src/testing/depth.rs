use crate::depth::{Conversion, Shift, Thresholds, convert_sample};

/// Converts a plane `width` samples across on the CPU, mirroring [convert](crate::depth::convert).
pub fn reference_depth(
    input: &[u16],
    width: u32,
    conversion: &Conversion,
    thresholds: &Thresholds,
    shift: Shift,
) -> Vec<u16> {
    let values: Vec<f32> = input.iter().map(|value| f32::from(*value)).collect();

    reference_float_depth(&values, width, conversion, thresholds, shift)
}

/// Converts a float plane `width` samples across on the CPU, mirroring [convert](crate::depth::convert).
pub fn reference_float_depth(
    input: &[f32],
    width: u32,
    conversion: &Conversion,
    thresholds: &Thresholds,
    shift: Shift,
) -> Vec<u16> {
    input
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let column = index as u32 % width;
            let row = index as u32 / width;
            let threshold = thresholds.at(column, row, shift);

            convert_sample(*value, conversion, threshold)
        })
        .collect()
}
