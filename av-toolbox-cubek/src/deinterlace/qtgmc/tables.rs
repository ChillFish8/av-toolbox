use av_toolbox_gpu::{GpuClient, GpuError};

use super::{GaussTables, Parity, bob_taps};
use crate::resize::{Weights, upload};

/// The bob taps of one plane height and parity, on the device.
#[derive(Debug)]
pub struct BobWeights {
    weights: Weights,
    parity: Parity,
    field_height: u32,
}

impl BobWeights {
    pub fn new(client: &GpuClient, plane_height: u32, parity: Parity) -> Result<Self, GpuError> {
        assert!(
            plane_height.is_multiple_of(2) && plane_height >= 2,
            "the plane is {plane_height} rows, expected an even count of at least 2"
        );

        let field_height = plane_height / 2;
        let taps = bob_taps(field_height, parity);
        let weights = upload(client, &taps)?;

        Ok(Self {
            weights,
            parity,
            field_height,
        })
    }

    pub const fn parity(&self) -> Parity {
        self.parity
    }

    /// How many rows the field has.
    pub const fn field_height(&self) -> u32 {
        self.field_height
    }

    pub(crate) const fn taps(&self) -> &Weights {
        &self.weights
    }
}

/// Every table one format needs, built once.
#[derive(Debug)]
pub struct QtgmcTables {
    bobs: Vec<[BobWeights; 2]>,
    pub(crate) narrow: GaussTables,
    pub(crate) wide: GaussTables,
}

impl QtgmcTables {
    /// Builds the tables for planes of `planes` sizes, as `(width, height)`.
    ///
    /// The first plane is luma, which the gaussians blur.
    pub fn new(client: &GpuClient, planes: &[(u32, u32)]) -> Result<Self, GpuError> {
        assert!(!planes.is_empty(), "expected at least the luma plane");

        let mut bobs = Vec::with_capacity(planes.len());
        for &(_, height) in planes {
            let top = BobWeights::new(client, height, Parity::Top)?;
            let bottom = BobWeights::new(client, height, Parity::Bottom)?;
            bobs.push([top, bottom]);
        }

        let narrow = GaussTables::new(client, planes[0], 2.0)?;
        let wide = GaussTables::new(client, planes[0], 5.0)?;

        Ok(Self { bobs, narrow, wide })
    }

    /// Builds the gaussian tables of a `luma` plane, as `(width, height)`, without any bob taps.
    ///
    /// This is for frames that are never split into fields, whose planes may have an odd height.
    pub fn without_bobs(client: &GpuClient, luma: (u32, u32)) -> Result<Self, GpuError> {
        let narrow = GaussTables::new(client, luma, 2.0)?;
        let wide = GaussTables::new(client, luma, 5.0)?;

        Ok(Self {
            bobs: Vec::new(),
            narrow,
            wide,
        })
    }

    /// The bob taps of plane `plane` and `parity`, for tables built with them.
    pub fn bob(&self, plane: usize, parity: Parity) -> &BobWeights {
        let Some(pair) = self.bobs.get(plane) else {
            panic!(
                "plane {plane} has no bob taps, the tables hold {}",
                self.bobs.len()
            );
        };

        match parity {
            Parity::Top => &pair[0],
            Parity::Bottom => &pair[1],
        }
    }
}
