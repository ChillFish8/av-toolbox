use av_toolbox_cubek::aa::merge_fields;

use crate::support::{backend, empty, plane, read_f32, upload_f32};

const FIRST: [f32; 6] = [0.0, 0.0, 1.0, 254.0, 65534.0, 65535.0];
const SECOND: [f32; 6] = [0.0, 1.0, 2.0, 255.0, 65535.0, 65535.0];
const EXPECTED: [f32; 6] = [0.0, 1.0, 2.0, 255.0, 65535.0, 65535.0];

fn run_merge(in_place: bool) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let bytes = FIRST.len() * size_of::<f32>();

    let first = upload_f32(client, &FIRST);
    let second = upload_f32(client, &SECOND);
    let output = empty(client, bytes);
    let first_plane = plane(&first, 6, 1);
    let second_plane = plane(&second, 6, 1);
    let output_plane = plane(&output, 6, 1);

    if in_place {
        merge_fields(client, first_plane, second_plane, first_plane).expect("merge_fields should succeed");
        return read_f32(client, &first);
    }

    merge_fields(client, first_plane, second_plane, output_plane).expect("merge_fields should succeed");
    read_f32(client, &output)
}

#[test]
fn merge_fields_rounds_half_up() {
    let merged = run_merge(false);

    assert_eq!(merged, EXPECTED);
}

#[test]
fn merge_fields_works_in_place() {
    let merged = run_merge(true);

    assert_eq!(merged, EXPECTED);
}
