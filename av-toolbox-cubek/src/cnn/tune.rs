use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use av_toolbox_gpu::tune::{
    DecideLimits,
    DeviceIdentity,
    DeviceLimits,
    KernelPlan,
    LaunchShape,
    Legality,
    PriorityTable,
    SearchMode,
    SiteCandidate,
    SiteKey,
    TuneLock,
    TuneResult,
    TuneStore,
    VariantSite,
    bucket_dim,
    choose,
    entries_hash,
    legal_candidates,
    tune_site,
};
use av_toolbox_gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Retune, Tuning, cnn_tune_dir};

use super::kernels::{
    BodyConvolution,
    Candidate,
    WinogradScratch,
    epilogue_flags,
    run_candidate_with_scratch,
};
use crate::cnn::{CnnError, Precision};

/// The epilogue shape a body convolution site tunes under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Epilogue {
    None,
    Silu,
    Relu,
    Residual,
    ResidualSkip,
    Join,
}

impl Epilogue {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Silu => "silu",
            Self::Relu => "relu",
            Self::Residual => "residual",
            Self::ResidualSkip => "residual_skip",
            Self::Join => "join",
        }
    }
}

/// Configuration for CNN kernel autotuning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CnnTuneConfig {
    pub mode: Tuning,
    pub retune: Retune,
    pub store: Option<PathBuf>,
}

impl Default for CnnTuneConfig {
    fn default() -> Self {
        Self {
            mode: Tuning::Auto,
            retune: Retune::No,
            store: cnn_tune_dir(),
        }
    }
}

impl CnnTuneConfig {
    /// Disables autotuning and always runs the baseline tiled GEMM kernel.
    pub fn off() -> Self {
        Self {
            mode: Tuning::Off,
            retune: Retune::No,
            store: None,
        }
    }
}

/// Resolved per-site CNN kernel plan backed by `av_toolbox_gpu::tune`.
pub struct CnnPlan {
    config: CnnTuneConfig,
    fixed: Option<Candidate>,
    plan: Mutex<KernelPlan>,
    winograd_scratch: Mutex<Option<WinogradScratch>>,
    warned_misses: Mutex<HashSet<SiteKey>>,
}

impl Default for CnnPlan {
    fn default() -> Self {
        Self::baseline()
    }
}

impl CnnPlan {
    /// A plan that runs every body convolution with the baseline tiled GEMM kernel.
    pub fn baseline() -> Self {
        Self {
            config: CnnTuneConfig::off(),
            fixed: Some(Candidate::TiledGemm32x32),
            plan: Mutex::new(KernelPlan::baseline()),
            winograd_scratch: Mutex::new(None),
            warned_misses: Mutex::new(HashSet::new()),
        }
    }

    /// A plan that runs every body convolution with `candidate`.
    pub fn fixed(candidate: Candidate) -> Self {
        Self {
            config: CnnTuneConfig::off(),
            fixed: Some(candidate),
            plan: Mutex::new(KernelPlan::baseline()),
            winograd_scratch: Mutex::new(None),
            warned_misses: Mutex::new(HashSet::new()),
        }
    }

    /// Builds a plan for `client` under `config`, loading any stored winners when appropriate.
    pub fn from_config(client: &GpuClient, config: CnnTuneConfig) -> Self {
        let initial_plan = if config.mode != Tuning::Off && config.retune == Retune::No {
            if let Some(dir) = config.store.as_ref() {
                let store = TuneStore::at(dir);
                let identity = DeviceIdentity::from_gpu_client(client);
                let stored = store.load(&identity);
                stored.kernel_plan(false)
            } else {
                KernelPlan::baseline()
            }
        } else {
            KernelPlan::baseline()
        };

        Self {
            config,
            fixed: None,
            plan: Mutex::new(initial_plan),
            winograd_scratch: Mutex::new(None),
            warned_misses: Mutex::new(HashSet::new()),
        }
    }

    /// Returns cached Winograd strip scratch buffers large enough for `convolution`, growing if needed.
    pub(crate) fn winograd_scratch(
        &self,
        client: &GpuClient,
        convolution: &BodyConvolution<'_>,
    ) -> Result<WinogradScratch, CnnError> {
        let (_, required) =
            WinogradScratch::required_bytes(convolution.width, convolution.height, convolution.features);
        let mut guard = self
            .winograd_scratch
            .lock()
            .expect("the CNN Winograd scratch lock is not poisoned");

        if let Some(scratch) = guard.as_ref()
            && scratch.capacity_bytes() >= required
        {
            return Ok(scratch.clone());
        }

        let allocated = WinogradScratch::alloc(client, required)?;
        *guard = Some(allocated.clone());
        Ok(allocated)
    }

    /// Resolves the candidate to run for `convolution` under `epilogue`, tuning on first encounter if enabled.
    pub(crate) fn choose(
        &self,
        client: &GpuClient,
        convolution: &BodyConvolution<'_>,
        epilogue: Epilogue,
    ) -> Result<Candidate, CnnError> {
        if let Some(candidate) = self.fixed {
            return Ok(candidate);
        }

        if self.config.mode == Tuning::Off {
            return Ok(Candidate::TiledGemm32x32);
        }

        let key = site_key(convolution, epilogue);
        {
            let guard = self.plan.lock().expect("the CNN tune plan lock is not poisoned");
            if let Some(name) = guard.get(&key)
                && let Some(candidate) = Candidate::from_name(name)
                && is_legal_for_site(client, convolution, candidate)
            {
                return Ok(candidate);
            }
        }

        if self.config.mode == Tuning::Cached {
            self.note_cached_miss(&key);
            return Ok(Candidate::TiledGemm32x32);
        }

        let winner = tune_and_store(client, &self.config, convolution, epilogue, &key)?;
        {
            let mut guard = self.plan.lock().expect("the CNN tune plan lock is not poisoned");
            guard.insert(key, winner.name());
        }

        Ok(winner)
    }

    fn note_cached_miss(&self, key: &SiteKey) -> bool {
        if self.config.mode != Tuning::Cached {
            return false;
        }

        let is_new = {
            let mut warned = self
                .warned_misses
                .lock()
                .expect("the CNN warned misses lock is not poisoned");
            warned.insert(key.clone())
        };

        if is_new {
            tracing::warn!(
                site = %key.as_str(),
                "cached CNN tuning result not found under --tune cached, using baseline TiledGemm32x32 kernel (run with --tune auto or `av-toolbox profile --retune` to populate cache)"
            );
        }

        is_new
    }
}

/// Builds the [SiteKey] identifying a body convolution's geometry and epilogue.
pub(crate) fn site_key(convolution: &BodyConvolution<'_>, epilogue: Epilogue) -> SiteKey {
    let width_bucket = bucket_dim(convolution.width);
    let height_bucket = bucket_dim(convolution.height);

    SiteKey::builder(Candidate::SITE, width_bucket, height_bucket)
        .param("precision", convolution.precision.as_str())
        .param("in", convolution.features)
        .param("out", convolution.features)
        .param("k", 3)
        .param("stride", 1)
        .param("epilogue", epilogue.as_str())
        .param("winograd", u8::from(convolution.winograd))
        .build()
}

fn is_legal_for_site(client: &GpuClient, convolution: &BodyConvolution<'_>, candidate: Candidate) -> bool {
    if matches!(candidate, Candidate::Winograd | Candidate::WinogradCoop)
        && (convolution.precision != Precision::F16
            || !convolution.winograd
            || convolution.features == 0
            || !convolution.features.is_multiple_of(16))
    {
        return false;
    }

    if matches!(
        candidate,
        Candidate::CoopMat64x64
            | Candidate::CoopMat128x64
            | Candidate::CoopMatHalo128x64
            | Candidate::CoopMatHalo256x64
    ) && (convolution.precision != Precision::F16
        || convolution.features == 0
        || !convolution.features.is_multiple_of(16))
    {
        return false;
    }

    if matches!(
        candidate,
        Candidate::CoopMatHalo128x64 | Candidate::CoopMatHalo256x64
    ) && convolution.packed_weights.is_none()
    {
        return false;
    }

    candidate.entry(client, convolution.precision).is_some()
}

struct CnnBodySite<'a> {
    client: &'a GpuClient,
    convolution: &'a BodyConvolution<'a>,
    key: SiteKey,
    output_bytes: u64,
    winograd_scratch: Mutex<Option<WinogradScratch>>,
}

impl<'a> VariantSite for CnnBodySite<'a> {
    type Candidate = Candidate;
    type Outputs = GpuBuffer;

    fn client(&self) -> &GpuClient {
        self.client
    }

    fn key(&self) -> SiteKey {
        self.key.clone()
    }

    fn shape(&self, candidate: Self::Candidate) -> LaunchShape {
        match candidate.entry(self.client, self.convolution.precision) {
            Some(entry) => LaunchShape {
                x: entry.workgroup[0],
                y: entry.workgroup[1],
            },
            None => LaunchShape { x: 16, y: 16 },
        }
    }

    fn shared_bytes(&self, candidate: Self::Candidate) -> usize {
        candidate.shared_bytes()
    }

    fn entry(&self, candidate: Self::Candidate) -> &'static KernelEntry {
        candidate
            .entry(self.client, self.convolution.precision)
            .unwrap_or_else(|| {
                Candidate::TiledGemm32x32
                    .entry(self.client, self.convolution.precision)
                    .expect("baseline tiled GEMM entry exists")
            })
    }

    fn spec(&self, candidate: Self::Candidate) -> Vec<u32> {
        if matches!(
            candidate,
            Candidate::CoopMatHalo128x64 | Candidate::CoopMatHalo256x64
        ) {
            let flags = epilogue_flags(
                self.convolution.bias.is_some(),
                self.convolution.activation,
                self.convolution.residual.is_some(),
                self.convolution.skip.is_some(),
            );
            vec![flags]
        } else {
            Vec::new()
        }
    }

    fn legal(&self, candidate: Self::Candidate, _limits: &DeviceLimits, _legality: &Legality) -> bool {
        is_legal_for_site(self.client, self.convolution, candidate)
    }

    fn launch(&self, candidate: Self::Candidate, outputs: &Self::Outputs) -> Result<(), GpuError> {
        let scratch_conv = BodyConvolution {
            output: outputs,
            ..*self.convolution
        };
        let winograd_scratch = if candidate == Candidate::WinogradCoop {
            let (_, required) = WinogradScratch::required_bytes(
                scratch_conv.width,
                scratch_conv.height,
                scratch_conv.features,
            );
            let mut guard = self
                .winograd_scratch
                .lock()
                .expect("the CNN site Winograd scratch lock is not poisoned");
            if guard
                .as_ref()
                .is_none_or(|scratch| scratch.capacity_bytes() < required)
            {
                let allocated = WinogradScratch::alloc(self.client, required)
                    .map_err(|error| GpuError::Backend(error.to_string()))?;
                *guard = Some(allocated);
            }
            guard.clone()
        } else {
            None
        };

        run_candidate_with_scratch(self.client, candidate, &scratch_conv, winograd_scratch.as_ref())
            .map_err(|error| GpuError::Backend(error.to_string()))
    }

    fn real_outputs(&self) -> Self::Outputs {
        self.scratch_outputs()
            .expect("CNN site allocates scratch output buffer")
    }

    fn scratch_outputs(&self) -> Result<Self::Outputs, GpuError> {
        let alloc_bytes = self.output_bytes.max(4).div_ceil(4) * 4;
        let buffer = self.client.alloc(alloc_bytes)?;
        self.clear_outputs(&buffer)?;
        Ok(buffer)
    }

    fn clear_outputs(&self, outputs: &Self::Outputs) -> Result<(), GpuError> {
        let zeros = vec![0u8; outputs.bytes() as usize];
        self.client.upload_into(outputs, &zeros)
    }

    fn read_planes(&self, outputs: &Self::Outputs) -> Result<Vec<Vec<f32>>, GpuError> {
        let samples = (self.convolution.width as usize)
            * (self.convolution.height as usize)
            * (self.convolution.features as usize);
        let values = match self.convolution.precision {
            Precision::F32 => {
                let raw = self.client.read::<f32>(outputs)?;
                raw[..samples].to_vec()
            },
            Precision::F16 => {
                let bytes = self.client.read::<u8>(outputs)?;
                let exact = &bytes[..samples * 2];
                let (pairs, _) = exact.as_chunks::<2>();
                pairs
                    .iter()
                    .map(|pair| half::f16::from_le_bytes(*pair).to_f32())
                    .collect()
            },
        };

        Ok(vec![values])
    }
}

fn tune_and_store(
    client: &GpuClient,
    config: &CnnTuneConfig,
    convolution: &BodyConvolution<'_>,
    epilogue: Epilogue,
    key: &SiteKey,
) -> Result<Candidate, CnnError> {
    let output_bytes = u64::from(convolution.width)
        * u64::from(convolution.height)
        * u64::from(convolution.features)
        * convolution.precision.bytes() as u64;
    let site = CnnBodySite {
        client,
        convolution,
        key: key.clone(),
        output_bytes,
        winograd_scratch: Mutex::new(None),
    };

    let _lock = TuneLock::acquire(config.store.as_deref());

    let mode = match config.retune {
        Retune::Exhaustive => SearchMode::Exhaustive,
        Retune::No | Retune::Families => SearchMode::Families,
    };
    let mut limits = DecideLimits {
        hard_cap: Duration::from_secs(45),
        ..DecideLimits::default()
    };
    if u64::from(convolution.width) * u64::from(convolution.height) <= 4096 {
        limits.min_time = Duration::from_millis(50);
    }
    let priority = PriorityTable::neutral();

    let ranking = tune_site(&site, priority, mode, &limits).map_err(|error| {
        CnnError::Tune(format!(
            "tuning failed for {} ({}): {error}",
            key.as_str(),
            epilogue.as_str()
        ))
    })?;

    let winner = choose(&ranking.candidates, false)
        .and_then(|record| Candidate::from_name(&record.name))
        .unwrap_or(Candidate::TiledGemm32x32);

    if let Some(dir) = config.store.as_ref() {
        let store = TuneStore::at(dir);
        let identity = DeviceIdentity::from_gpu_client(client);
        let device_limits = DeviceLimits::from_gpu_client(client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &device_limits, &legality)
            .unwrap_or_else(|_| vec![Candidate::TiledGemm32x32]);
        let hash = entries_hash(&site, &allowed);

        let mut merged = store.load(&identity);
        let mut newer = TuneResult::default();
        newer.sites.insert(key.clone(), ranking);
        newer.entries_hashes.insert(key.clone(), hash);
        merged.merge(newer);

        let _ = store.save(&identity, &merged);
    }

    Ok(winner)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cached_plan(mode: Tuning) -> CnnPlan {
        CnnPlan {
            config: CnnTuneConfig {
                mode,
                retune: Retune::No,
                store: None,
            },
            fixed: None,
            plan: Mutex::new(KernelPlan::baseline()),
            winograd_scratch: Mutex::new(None),
            warned_misses: Mutex::new(HashSet::new()),
        }
    }

    fn sample_site_key(width: u32, features: u32) -> SiteKey {
        SiteKey::builder(Candidate::SITE, bucket_dim(width), bucket_dim(1080))
            .param("precision", "f16")
            .param("in", features)
            .param("out", features)
            .build()
    }

    #[test]
    fn cached_miss_warns_once_per_site_key() {
        let plan = cached_plan(Tuning::Cached);
        let first_key = sample_site_key(1920, 64);
        let second_key = sample_site_key(640, 96);

        assert_ne!(first_key, second_key);
        assert!(plan.note_cached_miss(&first_key));
        assert!(!plan.note_cached_miss(&first_key));
        assert!(plan.note_cached_miss(&second_key));
        assert!(!plan.note_cached_miss(&second_key));
    }

    #[test]
    fn tuning_off_never_records_cached_miss_warnings() {
        let plan = cached_plan(Tuning::Off);
        let key = sample_site_key(1920, 64);

        assert!(!plan.note_cached_miss(&key));
    }
}
