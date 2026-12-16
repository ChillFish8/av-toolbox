use super::{Precision, Region, tiles};

#[test]
fn precision_byte_sizes_match_types() {
    assert_eq!(Precision::F16.bytes(), 2);
    assert_eq!(Precision::F32.bytes(), 4);
}

#[test]
fn tiles_cover_plane_with_clipped_halos() {
    let list = tiles(20, 15, 10, 4);
    assert_eq!(list.len(), 4);

    let (first_region, first_core) = list[0];
    assert_eq!(
        first_core,
        Region {
            x: 0,
            y: 0,
            width: 10,
            height: 10,
        }
    );
    assert_eq!(
        first_region,
        Region {
            x: 0,
            y: 0,
            width: 14,
            height: 14,
        }
    );
}
