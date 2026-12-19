use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError};

pub const NNEDI3_PACK: &str = "nnedi3";
pub const NNEDI3_WEIGHTS_FILE: &str = "nnedi3_weights.bin";
pub const NNEDI3_WEIGHTS_BYTES: usize = 13_574_928;
pub const NNEDI3_XDIM: [u32; 7] = [8, 16, 32, 48, 8, 16, 32];
pub const NNEDI3_YDIM: [u32; 7] = [6, 6, 6, 6, 4, 4, 4];
pub const NNEDI3_NNS: [u32; 5] = [16, 32, 64, 128, 256];

const OLD_PRESCREENER_FLOATS: usize = 252;
const NEW_PRESCREENER_FLOATS: usize = 280;
const PREDICTOR_BASE_OFFSET: usize = OLD_PRESCREENER_FLOATS + 3 * NEW_PRESCREENER_FLOATS;
const PREDICTOR_ETYPE_STRIDE: usize = 1_696_320;
const NNEDI3_WEIGHTS_FLOATS: usize = NNEDI3_WEIGHTS_BYTES / size_of::<f32>();

/// Configuration parameters for NNEDI3 field interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nnedi3Arguments {
    pub nsize: u32,
    pub nns: u32,
    pub qual: u32,
    pub etype: u32,
    pub pscrn: u32,
}

impl Default for Nnedi3Arguments {
    fn default() -> Self {
        Self {
            nsize: 0,
            nns: 4,
            qual: 2,
            etype: 0,
            pscrn: 4,
        }
    }
}

impl Nnedi3Arguments {
    pub fn xdim(&self) -> u32 {
        NNEDI3_XDIM[self.nsize as usize]
    }

    pub fn ydim(&self) -> u32 {
        NNEDI3_YDIM[self.nsize as usize]
    }

    pub fn neurons(&self) -> u32 {
        NNEDI3_NNS[self.nns as usize]
    }

    pub fn taps(&self) -> u32 {
        self.xdim() * self.ydim()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Nnedi3WeightsError {
    #[error("NNEDI3 weights are {found} bytes, expected {expected}")]
    WrongSize { found: usize, expected: usize },
    #[error("NNEDI3 weights contain a non-finite float at index {index}")]
    NonFinite { index: usize },
}

fn check_arguments(arguments: &Nnedi3Arguments, bits: u32) {
    assert!(
        (8..=16).contains(&bits),
        "NNEDI3 takes 8 to 16 bits per sample, not {bits}"
    );
    assert!(
        arguments.nsize <= 6,
        "NNEDI3's nsize must be between 0 and 6, not {}",
        arguments.nsize
    );
    assert!(
        arguments.nns <= 4,
        "NNEDI3's nns must be between 0 and 4, not {}",
        arguments.nns
    );
    assert!(
        (1..=2).contains(&arguments.qual),
        "NNEDI3's qual must be 1 or 2, not {}",
        arguments.qual
    );
    assert!(
        arguments.etype <= 1,
        "NNEDI3's etype must be 0 or 1, not {}",
        arguments.etype
    );
    assert!(
        arguments.pscrn <= 4,
        "NNEDI3's pscrn must be between 0 and 4, not {}",
        arguments.pscrn
    );
}

/// Returns the float offset of the predictor block for `(etype, nns, nsize)` in `nnedi3_weights.bin`.
pub fn predictor_offset(etype: u32, nns: u32, nsize: u32) -> usize {
    assert!(etype <= 1, "NNEDI3's etype must be 0 or 1, not {etype}");
    assert!(nns <= 4, "NNEDI3's nns must be between 0 and 4, not {nns}");
    assert!(nsize <= 6, "NNEDI3's nsize must be between 0 and 6, not {nsize}");

    let mut offset = PREDICTOR_BASE_OFFSET + (etype as usize) * PREDICTOR_ETYPE_STRIDE;

    for (nns_index, &neurons_u32) in NNEDI3_NNS.iter().enumerate() {
        let neurons = neurons_u32 as usize;
        for nsize_index in 0..NNEDI3_XDIM.len() {
            if nns_index == nns as usize && nsize_index == nsize as usize {
                return offset;
            }

            let taps = (NNEDI3_XDIM[nsize_index] * NNEDI3_YDIM[nsize_index]) as usize;
            offset += 4 * neurons * (taps + 1);
        }
    }

    offset
}

fn store_limit_for_bits(bits: u32) -> f32 {
    if bits == 8 { 255.0 } else { 65535.0 }
}

fn peak_for_bits(bits: u32) -> f32 {
    ((1u32 << bits) - 1) as f32
}

/// Host-side prepared NNEDI3 weights packed in the GPU shader layout.
#[derive(Debug, Clone)]
pub struct PreparedNnedi3Weights {
    prescreener: Vec<f32>,
    filters: Vec<f32>,
    biases: Vec<f32>,
    arguments: Nnedi3Arguments,
    bits: u32,
}

impl PreparedNnedi3Weights {
    /// Parses `nnedi3_weights.bin`, performs f64 load-time preparation, and packs the selected model.
    pub fn parse_and_prepare(
        bytes: &[u8],
        arguments: &Nnedi3Arguments,
        bits: u32,
    ) -> Result<Self, Nnedi3WeightsError> {
        check_arguments(arguments, bits);

        if bytes.len() != NNEDI3_WEIGHTS_BYTES {
            return Err(Nnedi3WeightsError::WrongSize {
                found: bytes.len(),
                expected: NNEDI3_WEIGHTS_BYTES,
            });
        }

        let (chunks, _) = bytes.as_chunks::<4>();
        let mut raw = Vec::with_capacity(NNEDI3_WEIGHTS_FLOATS);
        for (index, &word) in chunks.iter().enumerate() {
            let value = f32::from_le_bytes(word);
            if !value.is_finite() {
                return Err(Nnedi3WeightsError::NonFinite { index });
            }

            raw.push(value);
        }

        let half = ((1u32 << bits) - 1) as f64 * 0.5;
        let prescreener = prepare_prescreener(&raw, arguments.pscrn, half);
        let (filters, biases) = prepare_predictor(&raw, arguments);

        Ok(Self {
            prescreener,
            filters,
            biases,
            arguments: *arguments,
            bits,
        })
    }

    /// Builds deterministic synthetic weights for testing without an installed weights file.
    #[cfg(any(test, feature = "test-support"))]
    pub fn synthetic(arguments: &Nnedi3Arguments, bits: u32, seed: u64) -> Self {
        check_arguments(arguments, bits);

        let mut rng = SplitMix64::new(seed);
        let half = ((1u32 << bits) - 1) as f64 * 0.5;
        let prescreener = synthetic_prescreener(&mut rng, arguments.pscrn, half);
        let (filters, biases) = synthetic_predictor(&mut rng, arguments);

        Self {
            prescreener,
            filters,
            biases,
            arguments: *arguments,
            bits,
        }
    }

    pub fn prescreener(&self) -> &[f32] {
        &self.prescreener
    }

    pub fn filters(&self) -> &[f32] {
        &self.filters
    }

    pub fn biases(&self) -> &[f32] {
        &self.biases
    }

    pub fn arguments(&self) -> Nnedi3Arguments {
        self.arguments
    }

    pub fn bits(&self) -> u32 {
        self.bits
    }

    pub fn xdim(&self) -> u32 {
        self.arguments.xdim()
    }

    pub fn ydim(&self) -> u32 {
        self.arguments.ydim()
    }

    pub fn neurons(&self) -> u32 {
        self.arguments.neurons()
    }

    pub fn store_limit(&self) -> f32 {
        store_limit_for_bits(self.bits)
    }

    pub fn peak(&self) -> f32 {
        peak_for_bits(self.bits)
    }
}

fn prepare_prescreener(raw: &[f32], pscrn: u32, half: f64) -> Vec<f32> {
    if pscrn == 0 {
        return Vec::new();
    }

    if pscrn == 1 {
        let mut out = vec![0.0f32; OLD_PRESCREENER_FLOATS];
        for neuron in 0..4 {
            let start = neuron * 48;
            let mut sum = 0.0f64;
            for tap in 0..48 {
                sum += raw[start + tap] as f64;
            }

            let mean = sum / 48.0;
            for tap in 0..48 {
                let centered = raw[start + tap] as f64 - mean;
                out[start + tap] = (centered / half) as f32;
            }
        }

        out[192..OLD_PRESCREENER_FLOATS].copy_from_slice(&raw[192..OLD_PRESCREENER_FLOATS]);
        return out;
    }

    let level = (pscrn - 2) as usize;
    let base = OLD_PRESCREENER_FLOATS + level * NEW_PRESCREENER_FLOATS;
    let mut out = vec![0.0f32; NEW_PRESCREENER_FLOATS];

    for neuron in 0..4 {
        let mut row_major = [0.0f32; 64];
        let mut sum = 0.0f64;
        for (tap, slot) in row_major.iter_mut().enumerate() {
            let src_index = base + 32 * (tap / 8) + 8 * neuron + (tap % 8);
            let value = raw[src_index];
            *slot = value;
            sum += value as f64;
        }

        let mean = sum / 64.0;
        let dst_start = neuron * 64;
        for (tap, &value) in row_major.iter().enumerate() {
            let centered = value as f64 - mean;
            out[dst_start + tap] = (centered / half) as f32;
        }
    }

    for neuron in 0..4 {
        out[256 + neuron] = raw[base + 256 + neuron];
    }

    for neuron in 0..4 {
        for input in 0..4 {
            out[260 + 4 * neuron + input] = raw[base + 260 + 4 * input + neuron];
        }
    }

    for neuron in 0..4 {
        out[276 + neuron] = raw[base + 276 + neuron];
    }

    out
}

fn prepare_predictor(raw: &[f32], arguments: &Nnedi3Arguments) -> (Vec<f32>, Vec<f32>) {
    let neurons = arguments.neurons() as usize;
    let taps = arguments.taps() as usize;
    let qual = arguments.qual as usize;
    let block_offset = predictor_offset(arguments.etype, arguments.nns, arguments.nsize);
    let qual_stride = 2 * neurons * (taps + 1);

    let mut filters = vec![0.0f32; qual * neurons * 2 * taps];
    let mut biases = vec![0.0f32; qual * neurons * 2];

    for qual_index in 0..qual {
        let qual_base = block_offset + qual_index * qual_stride;
        let soft_raw = &raw[qual_base..qual_base + neurons * taps];
        let ell_raw = &raw[qual_base + neurons * taps..qual_base + 2 * neurons * taps];
        let sb_base = qual_base + 2 * neurons * taps;
        let sb_raw = &raw[sb_base..sb_base + neurons];
        let eb_raw = &raw[sb_base + neurons..sb_base + 2 * neurons];

        let mut soft_means = vec![0.0f64; neurons];
        let mut ell_means = vec![0.0f64; neurons];
        for neuron in 0..neurons {
            let row_start = neuron * taps;
            let mut soft_sum = 0.0f64;
            let mut ell_sum = 0.0f64;
            for tap in 0..taps {
                soft_sum += soft_raw[row_start + tap] as f64;
                ell_sum += ell_raw[row_start + tap] as f64;
            }

            soft_means[neuron] = soft_sum / (taps as f64);
            ell_means[neuron] = ell_sum / (taps as f64);
        }

        let mut tap_means = vec![0.0f64; taps];
        for (tap, slot) in tap_means.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for (neuron, &soft_mean) in soft_means.iter().enumerate() {
                sum += soft_raw[neuron * taps + tap] as f64 - soft_mean;
            }

            *slot = sum / (neurons as f64);
        }

        let mut beta_sum = 0.0f64;
        for &bias in sb_raw {
            beta_sum += bias as f64;
        }
        let beta = (beta_sum / (neurons as f64)) as f32;

        for neuron in 0..neurons {
            let src_start = neuron * taps;
            let soft_dst = ((qual_index * neurons + neuron) * 2) * taps;
            let ell_dst = soft_dst + taps;
            let ell_shift = ell_means[neuron] as f32;

            for (tap, &tap_mean) in tap_means.iter().enumerate() {
                let soft_shift = (soft_means[neuron] + tap_mean) as f32;
                filters[soft_dst + tap] = soft_raw[src_start + tap] - soft_shift;
                filters[ell_dst + tap] = ell_raw[src_start + tap] - ell_shift;
            }

            let bias_dst = (qual_index * neurons + neuron) * 2;
            biases[bias_dst] = sb_raw[neuron] - beta;
            biases[bias_dst + 1] = eb_raw[neuron];
        }
    }

    (filters, biases)
}

#[cfg(any(test, feature = "test-support"))]
struct SplitMix64 {
    state: u64,
}

#[cfg(any(test, feature = "test-support"))]
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn signed(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let unit = (bits as f32) / ((1u32 << 24) as f32);
        (unit * 2.0 - 1.0) * scale
    }
}

#[cfg(any(test, feature = "test-support"))]
fn synthetic_prescreener(rng: &mut SplitMix64, pscrn: u32, half: f64) -> Vec<f32> {
    if pscrn == 0 {
        return Vec::new();
    }

    if pscrn == 1 {
        let mut out = vec![0.0f32; OLD_PRESCREENER_FLOATS];
        for neuron in 0..4 {
            let mut raw = [0.0f32; 48];
            let mut sum = 0.0f64;
            for slot in &mut raw {
                let value = rng.signed(0.25);
                *slot = value;
                sum += value as f64;
            }

            let mean = sum / 48.0;
            let start = neuron * 48;
            for (tap, &value) in raw.iter().enumerate() {
                out[start + tap] = ((value as f64 - mean) / half) as f32;
            }
        }

        for slot in &mut out[192..OLD_PRESCREENER_FLOATS] {
            *slot = rng.signed(0.4);
        }

        return out;
    }

    let mut out = vec![0.0f32; NEW_PRESCREENER_FLOATS];
    for neuron in 0..4 {
        let mut raw = [0.0f32; 64];
        let mut sum = 0.0f64;
        for slot in &mut raw {
            let value = rng.signed(0.25);
            *slot = value;
            sum += value as f64;
        }

        let mean = sum / 64.0;
        let start = neuron * 64;
        for (tap, &value) in raw.iter().enumerate() {
            out[start + tap] = ((value as f64 - mean) / half) as f32;
        }
    }

    for slot in &mut out[256..NEW_PRESCREENER_FLOATS] {
        *slot = rng.signed(0.4);
    }

    out
}

#[cfg(any(test, feature = "test-support"))]
fn synthetic_predictor(rng: &mut SplitMix64, arguments: &Nnedi3Arguments) -> (Vec<f32>, Vec<f32>) {
    let neurons = arguments.neurons() as usize;
    let taps = arguments.taps() as usize;
    let qual = arguments.qual as usize;
    let weight_scale = 0.4 / (taps as f32).sqrt();

    let mut filters = vec![0.0f32; qual * neurons * 2 * taps];
    let mut biases = vec![0.0f32; qual * neurons * 2];

    for qual_index in 0..qual {
        let mut soft_raw = vec![0.0f32; neurons * taps];
        let mut ell_raw = vec![0.0f32; neurons * taps];
        let mut sb_raw = vec![0.0f32; neurons];
        let mut eb_raw = vec![0.0f32; neurons];

        for slot in &mut soft_raw {
            *slot = rng.signed(weight_scale);
        }
        for slot in &mut ell_raw {
            *slot = rng.signed(weight_scale);
        }
        for slot in &mut sb_raw {
            *slot = rng.signed(0.5);
        }
        for slot in &mut eb_raw {
            *slot = rng.signed(0.5);
        }

        let mut soft_means = vec![0.0f64; neurons];
        let mut ell_means = vec![0.0f64; neurons];
        for neuron in 0..neurons {
            let start = neuron * taps;
            let mut soft_sum = 0.0f64;
            let mut ell_sum = 0.0f64;
            for tap in 0..taps {
                soft_sum += soft_raw[start + tap] as f64;
                ell_sum += ell_raw[start + tap] as f64;
            }

            soft_means[neuron] = soft_sum / (taps as f64);
            ell_means[neuron] = ell_sum / (taps as f64);
        }

        let mut tap_means = vec![0.0f64; taps];
        for (tap, slot) in tap_means.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for (neuron, &soft_mean) in soft_means.iter().enumerate() {
                sum += soft_raw[neuron * taps + tap] as f64 - soft_mean;
            }

            *slot = sum / (neurons as f64);
        }

        let mut beta_sum = 0.0f64;
        for &bias in &sb_raw {
            beta_sum += bias as f64;
        }
        let beta = (beta_sum / (neurons as f64)) as f32;

        for neuron in 0..neurons {
            let start = neuron * taps;
            let soft_dst = ((qual_index * neurons + neuron) * 2) * taps;
            let ell_dst = soft_dst + taps;
            let ell_shift = ell_means[neuron] as f32;

            for (tap, &tap_mean) in tap_means.iter().enumerate() {
                let soft_shift = (soft_means[neuron] + tap_mean) as f32;
                filters[soft_dst + tap] = soft_raw[start + tap] - soft_shift;
                filters[ell_dst + tap] = ell_raw[start + tap] - ell_shift;
            }

            let bias_dst = (qual_index * neurons + neuron) * 2;
            biases[bias_dst] = sb_raw[neuron] - beta;
            biases[bias_dst + 1] = eb_raw[neuron];
        }
    }

    (filters, biases)
}

fn pack_filters_for_gpu(prepared: &PreparedNnedi3Weights) -> Vec<f32> {
    let qual = prepared.arguments.qual as usize;
    let neurons = prepared.arguments.neurons() as usize;
    let taps = prepared.arguments.taps() as usize;
    let n_blocks = neurons / 4;
    let src = &prepared.filters;

    let mut out = vec![0.0f32; qual * n_blocks * taps * 8];
    for qual_index in 0..qual {
        for nb in 0..n_blocks {
            let block_base = (qual_index * n_blocks + nb) * taps;
            for tap in 0..taps {
                let dst_base = (block_base + tap) * 8;
                for lane in 0..4 {
                    let neuron = nb * 4 + lane;
                    let soft_src = ((qual_index * neurons + neuron) * 2) * taps + tap;
                    let ell_src = soft_src + taps;
                    out[dst_base + lane] = src[soft_src];
                    out[dst_base + 4 + lane] = src[ell_src];
                }
            }
        }
    }

    out
}

fn pack_biases_for_gpu(prepared: &PreparedNnedi3Weights) -> Vec<f32> {
    let qual = prepared.arguments.qual as usize;
    let neurons = prepared.arguments.neurons() as usize;
    let n_blocks = neurons / 4;
    let src = &prepared.biases;

    let mut out = vec![0.0f32; qual * n_blocks * 8];
    for qual_index in 0..qual {
        for nb in 0..n_blocks {
            let dst_base = (qual_index * n_blocks + nb) * 8;
            for lane in 0..4 {
                let neuron = nb * 4 + lane;
                let src_base = (qual_index * neurons + neuron) * 2;
                out[dst_base + lane] = src[src_base];
                out[dst_base + 4 + lane] = src[src_base + 1];
            }
        }
    }

    out
}

/// GPU-resident NNEDI3 weights uploaded once per stage build.
pub struct Nnedi3Weights {
    prescreener: Option<GpuBuffer>,
    filters: GpuBuffer,
    biases: GpuBuffer,
    arguments: Nnedi3Arguments,
    bits: u32,
}

impl Nnedi3Weights {
    pub fn upload(client: &GpuClient, prepared: &PreparedNnedi3Weights) -> Result<Self, GpuError> {
        let prescreener = if prepared.prescreener.is_empty() {
            None
        } else {
            let uploaded = client.upload_read_only(&prepared.prescreener)?;
            Some(uploaded)
        };
        let packed_filters = pack_filters_for_gpu(prepared);
        let packed_biases = pack_biases_for_gpu(prepared);
        let filters = client.upload_read_only(&packed_filters)?;
        let biases = client.upload_read_only(&packed_biases)?;

        Ok(Self {
            prescreener,
            filters,
            biases,
            arguments: prepared.arguments,
            bits: prepared.bits,
        })
    }

    pub fn arguments(&self) -> Nnedi3Arguments {
        self.arguments
    }

    pub fn bits(&self) -> u32 {
        self.bits
    }

    pub fn xdim(&self) -> u32 {
        self.arguments.xdim()
    }

    pub fn ydim(&self) -> u32 {
        self.arguments.ydim()
    }

    pub fn neurons(&self) -> u32 {
        self.arguments.neurons()
    }

    pub fn store_limit(&self) -> f32 {
        store_limit_for_bits(self.bits)
    }

    pub fn peak(&self) -> f32 {
        peak_for_bits(self.bits)
    }

    pub(super) fn prescreener(&self) -> Option<&GpuBuffer> {
        self.prescreener.as_ref()
    }

    pub(super) fn filters(&self) -> &GpuBuffer {
        &self.filters
    }

    pub(super) fn biases(&self) -> &GpuBuffer {
        &self.biases
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_weight_repacking_preserves_every_filter_and_bias_value() {
        for nsize in 0..=6 {
            for nns in [0u32, 1] {
                for qual in [1u32, 2] {
                    let arguments = Nnedi3Arguments {
                        nsize,
                        nns,
                        qual,
                        etype: 0,
                        pscrn: 2,
                    };
                    let seed = u64::from(nsize) * 100 + u64::from(nns) * 10 + u64::from(qual);
                    let prepared = PreparedNnedi3Weights::synthetic(&arguments, 10, seed);
                    let packed_filters = pack_filters_for_gpu(&prepared);
                    let packed_biases = pack_biases_for_gpu(&prepared);

                    let neurons = arguments.neurons() as usize;
                    let taps = arguments.taps() as usize;
                    let n_blocks = neurons / 4;
                    let qual_usize = qual as usize;

                    assert_eq!(packed_filters.len(), prepared.filters().len());
                    assert_eq!(packed_biases.len(), prepared.biases().len());

                    for qual_index in 0..qual_usize {
                        for neuron in 0..neurons {
                            let nb = neuron / 4;
                            let lane = neuron % 4;

                            let src_bias = (qual_index * neurons + neuron) * 2;
                            let dst_bias = (qual_index * n_blocks + nb) * 8;
                            assert_eq!(
                                packed_biases[dst_bias + lane].to_bits(),
                                prepared.biases()[src_bias].to_bits()
                            );
                            assert_eq!(
                                packed_biases[dst_bias + 4 + lane].to_bits(),
                                prepared.biases()[src_bias + 1].to_bits()
                            );

                            let src_soft = ((qual_index * neurons + neuron) * 2) * taps;
                            let src_ell = src_soft + taps;
                            for tap in 0..taps {
                                let dst_tap = ((qual_index * n_blocks + nb) * taps + tap) * 8;
                                assert_eq!(
                                    packed_filters[dst_tap + lane].to_bits(),
                                    prepared.filters()[src_soft + tap].to_bits()
                                );
                                assert_eq!(
                                    packed_filters[dst_tap + 4 + lane].to_bits(),
                                    prepared.filters()[src_ell + tap].to_bits()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
