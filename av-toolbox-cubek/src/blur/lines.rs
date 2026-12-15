/// The workgroups the row pass and the column pass over a `width` by `height` plane take.
///
/// `pass_workgroups` gives the workgroups of one pass from its line length and line count. The result
/// is `None` when either pass exceeds the per-axis workgroup limit.
pub(super) fn both_pass_workgroups(
    width: u32,
    height: u32,
    pass_workgroups: fn(u32, u32) -> Option<[u32; 3]>,
) -> Option<([u32; 3], [u32; 3])> {
    let row_groups = pass_workgroups(width, height)?;
    let column_groups = pass_workgroups(height, width)?;

    Some((row_groups, column_groups))
}
