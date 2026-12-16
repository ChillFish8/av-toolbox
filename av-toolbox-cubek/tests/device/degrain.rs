use av_toolbox_cubek::degrain::{DegrainNeighbour, DegrainSettings, degrain};
use av_toolbox_cubek::motion::{
    BlockGrid,
    FieldBuffers,
    MotionSettings,
    PlaneScale,
    SceneFlags,
    build_pyramid,
    scene_change_flags,
    search,
};
use av_toolbox_cubek::testing::{
    MotionClip,
    OUTPUT_TOLERANCE,
    ReferenceField,
    ReferenceNeighbour,
    largest_difference,
    motion_clips,
    normalised,
    reference_degrain,
    reference_scene_changed,
};

use crate::motion::{CHROMA, DevicePyramid, read_field};
use crate::support::{backend, empty, plane, read_f32, read_u32, upload_f32};

/// The centre frame of a clip and the frames around it, as degrain reads them.
#[derive(Clone)]
pub(crate) struct Frames {
    /// Each frame's luma and first chroma plane, normalised.
    planes: Vec<[Vec<f32>; 2]>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    centre: usize,
    neighbours: Vec<usize>,
}

impl Frames {
    pub(crate) fn new(clip: &MotionClip, centre: usize, neighbours: &[usize]) -> Self {
        let planes = clip
            .frames
            .iter()
            .map(|frame| [normalised(&frame[0], clip.bits), normalised(&frame[1], clip.bits)])
            .collect();

        Self {
            planes,
            width: clip.width as u32,
            height: clip.height as u32,
            centre,
            neighbours: neighbours.to_vec(),
        }
    }
}

/// What the device produced for one degrain run.
pub(crate) struct Outputs {
    /// Each neighbour's field, centre to neighbour.
    pub(crate) fields: Vec<ReferenceField>,
    /// Each neighbour's scene-change flag, as the device set it.
    pub(crate) flags: Vec<bool>,
    pub(crate) luma: Vec<f32>,
    chroma: Vec<f32>,
}

/// Searches each neighbour against the centre and degrains the luma and first chroma plane.
pub(crate) struct DegrainRun {
    frames: Frames,
    motion: MotionSettings,
    settings: DegrainSettings,
}

impl DegrainRun {
    pub(crate) fn new(frames: Frames, motion: MotionSettings, settings: DegrainSettings) -> Self {
        Self {
            frames,
            motion,
            settings,
        }
    }

    pub(crate) fn run(self) -> Outputs {
        let backend = backend();
        let client = backend.client();
        let frames = &self.frames;
        let (width, height) = (frames.width, frames.height);
        let grid = BlockGrid::new(&self.motion, width, height);

        let upload = |frame: usize| {
            let pyramid = DevicePyramid::upload(
                client,
                &frames.planes[frame][0],
                width,
                height,
                self.motion.pyramid_levels,
            );
            build_pyramid(client, &pyramid.pyramid()).expect("build_pyramid should succeed");
            pyramid
        };
        let centre_pyramid = upload(frames.centre);

        let mut fields = Vec::new();
        for neighbour in &frames.neighbours {
            let neighbour_pyramid = upload(*neighbour);
            let field = FieldBuffers::new(client, &grid).expect("field buffers should allocate");
            let device_field = field.field(self.motion.pel, false);
            search(
                client,
                &centre_pyramid.pyramid(),
                &neighbour_pyramid.pyramid(),
                &device_field,
                &self.motion,
                None,
            )
            .expect("search should succeed");
            fields.push(field);
        }

        let scene_flags = SceneFlags::new(client, fields.len() as u32).expect("scene flags should allocate");
        let device_fields: Vec<_> = fields
            .iter()
            .map(|field| field.field(self.motion.pel, false))
            .collect();
        scene_change_flags(
            client,
            &device_fields,
            scene_flags.plane(),
            self.settings.scene_change(),
        )
        .expect("scene_change_flags should succeed");

        let mut outputs = Vec::new();
        for (index, scale) in [(0, PlaneScale::LUMA), (1, CHROMA)] {
            let (plane_width, plane_height) = (width >> scale.shift_x, height >> scale.shift_y);
            let centre = upload_f32(client, &frames.planes[frames.centre][index]);
            let uploaded: Vec<_> = frames
                .neighbours
                .iter()
                .map(|neighbour| upload_f32(client, &frames.planes[*neighbour][index]))
                .collect();
            let output = empty(client, (plane_width * plane_height) as usize * size_of::<f32>());

            let neighbours: Vec<_> = uploaded
                .iter()
                .zip(&fields)
                .enumerate()
                .map(|(index, (buffer, field))| DegrainNeighbour {
                    plane: plane(buffer, plane_width, plane_height),
                    field: field.field(self.motion.pel, false),
                    flag: scene_flags.flag(index as u32),
                })
                .collect();
            degrain(
                client,
                plane(&centre, plane_width, plane_height),
                &neighbours,
                plane(&output, plane_width, plane_height),
                &self.settings,
                scale,
                index == 1,
            )
            .expect("degrain should succeed");

            outputs.push(read_f32(client, &output));
        }

        let chroma = outputs.pop().expect("chroma should be degrained");
        let luma = outputs.pop().expect("luma should be degrained");
        let fields = fields
            .iter()
            .map(|field| read_field(client, field, false))
            .collect();
        let flags = read_u32(client, scene_flags.plane().range().buffer)
            .iter()
            .map(|flag| *flag != 0)
            .collect();

        Outputs {
            fields,
            flags,
            luma,
            chroma,
        }
    }
}

/// Whether each field is a scene change, by the CPU rule.
fn flags_of(fields: &[ReferenceField], grid: &BlockGrid, settings: &DegrainSettings) -> Vec<bool> {
    let rule = settings.scene_change();

    fields
        .iter()
        .map(|field| reference_scene_changed(&field.sads, grid, rule))
        .collect()
}

fn motion_of(pel: u32) -> MotionSettings {
    MotionSettings {
        pel,
        ..MotionSettings::default()
    }
}

#[test]
fn the_device_matches_the_reference_on_the_noisy_clips() {
    let mut largest = 0.0f32;
    for clip in motion_clips()
        .iter()
        .filter(|clip| clip.name.starts_with("noisy"))
    {
        for (radius, pel) in [(1, 2), (2, 2), (3, 2), (1, 1)] {
            let around: Vec<usize> = (4 - radius..4).chain(5..=4 + radius).collect();
            let frames = Frames::new(clip, 4, &around);
            let settings = DegrainSettings {
                temporal_radius: radius as u32,
                ..DegrainSettings::default()
            };
            let motion = motion_of(pel);
            let grid = BlockGrid::new(&motion, frames.width, frames.height);

            let found = DegrainRun::new(frames.clone(), motion, settings).run();
            let flagged = flags_of(&found.fields, &grid, &settings);
            assert_eq!(
                found.flags, flagged,
                "{} radius {radius} pel {pel} flags",
                clip.name
            );

            for (index, scale, found_plane) in
                [(0, PlaneScale::LUMA, &found.luma), (1, CHROMA, &found.chroma)]
            {
                let size = (
                    (frames.width >> scale.shift_x) as usize,
                    (frames.height >> scale.shift_y) as usize,
                );
                let neighbours: Vec<ReferenceNeighbour<'_>> = around
                    .iter()
                    .zip(&found.fields)
                    .map(|(frame, field)| ReferenceNeighbour {
                        plane: &frames.planes[*frame][index],
                        vectors: &field.vectors,
                        sads: &field.sads,
                    })
                    .collect();
                let expected = reference_degrain(
                    &frames.planes[4][index],
                    size,
                    &neighbours,
                    &flagged,
                    &grid,
                    &settings,
                    pel,
                    scale,
                    index == 1,
                );

                let label = format!("{} radius {radius} pel {pel} plane {index}", clip.name);
                let plane_width = size.0 as u32;
                let difference =
                    largest_difference(found_plane, &expected, OUTPUT_TOLERANCE, plane_width, &label);
                largest = largest.max(difference);

                let unchanged = *found_plane == frames.planes[4][index];
                assert!(!unchanged, "{label} is the centre, so no neighbour contributed");
            }
        }
    }

    println!("largest device against CPU difference: {largest:e}");
}

#[test]
fn a_cut_inside_the_window_weighs_zero() {
    let clip = motion_clips()
        .into_iter()
        .find(|clip| clip.name == "cut_8")
        .expect("cut_8 should be a clip");
    let motion = motion_of(2);
    let settings = DegrainSettings {
        thsad: 1e6,
        thsad_chroma: 1e6,
        ..DegrainSettings::default()
    };
    let never_flagged = DegrainSettings {
        thscd2: 255,
        ..settings
    };
    let around = Frames::new(&clip, 4, &[3, 5]);
    let near_side_only = Frames::new(&clip, 4, &[5]);

    let every = DegrainRun::new(around.clone(), motion, never_flagged).run();
    assert_eq!(
        every.flags,
        [false, false],
        "no field should be flagged at thscd2 255"
    );

    let skipping = DegrainRun::new(around, motion, settings).run();
    assert_eq!(
        skipping.flags,
        [true, false],
        "only the field across the cut is a scene change"
    );

    let alone = DegrainRun::new(near_side_only, motion, settings).run();

    assert_ne!(
        every.luma, alone.luma,
        "the far neighbour should have contributed to the luma"
    );
    assert_eq!(skipping.luma, alone.luma, "the cut weighed in the luma");
    assert_eq!(skipping.chroma, alone.chroma, "the cut weighed in the chroma");
}

fn run_lone(centre: &[f32], width: u32) -> Vec<f32> {
    let backend = backend();
    let client = backend.client();
    let height = centre.len() as u32 / width;

    let centre_buffer = upload_f32(client, centre);
    let output_buffer = empty(client, std::mem::size_of_val(centre));
    degrain(
        client,
        plane(&centre_buffer, width, height),
        &[],
        plane(&output_buffer, width, height),
        &DegrainSettings::default(),
        PlaneScale::LUMA,
        false,
    )
    .expect("degrain should succeed");

    read_f32(client, &output_buffer)
}

#[test]
fn degrain_without_neighbours_is_the_centre() {
    let centre: Vec<f32> = (0..12 * 6).map(|sample| sample as f32 / 100.0).collect();
    let grid = BlockGrid::new(&MotionSettings::default(), 12, 6);

    let expected = reference_degrain(
        &centre,
        (12, 6),
        &[],
        &[],
        &grid,
        &DegrainSettings::default(),
        2,
        PlaneScale::LUMA,
        false,
    );
    assert_eq!(expected, centre, "the CPU reference should give the centre");

    let found = run_lone(&centre, 12);

    assert_eq!(found, centre, "the device should give the centre");
}
