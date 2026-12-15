use av_gpu_client::{CooperativeMatrixProperties, CooperativeMatrixType, DeviceProperties, SubgroupSizes};
use strum_macros::EnumIter;

use crate::probe::probe_client;
use crate::{Accelerator, Device};

/// An element type a plane can be stored or computed in.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, EnumIter)]
pub enum ElementType {
    F32,
    F16,
    BF16,
    U8,
    U16,
    U32,
    I8,
    I16,
    I32,
}

impl std::fmt::Display for ElementType {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let spelling = match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
        };

        formatter.write_str(spelling)
    }
}

impl ElementType {
    /// How many bytes one sample of this type occupies.
    pub const fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::F16 | Self::BF16 | Self::U16 | Self::I16 => 2,
            Self::F32 | Self::U32 | Self::I32 => 4,
        }
    }

    const fn bit(self) -> u16 {
        match self {
            Self::F32 => 1 << 0,
            Self::F16 => 1 << 1,
            Self::BF16 => 1 << 2,
            Self::U8 => 1 << 3,
            Self::U16 => 1 << 4,
            Self::U32 => 1 << 5,
            Self::I8 => 1 << 6,
            Self::I16 => 1 << 7,
            Self::I32 => 1 << 8,
        }
    }
}

/// Bitset of supported [ElementType] values.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
struct ElementSet(u16);

impl ElementSet {
    const fn empty() -> Self {
        Self(0)
    }

    fn from_iter(elements: impl IntoIterator<Item = ElementType>) -> Self {
        let mut bits = 0_u16;
        for element in elements {
            bits |= element.bit();
        }

        Self(bits)
    }

    const fn insert(self, element: ElementType) -> Self {
        Self(self.0 | element.bit())
    }

    const fn contains(self, element: ElementType) -> bool {
        (self.0 & element.bit()) != 0
    }
}

/// What a device can do, read once when its client is opened.
#[derive(Debug, Clone)]
pub struct Capabilities {
    pub accelerator: Accelerator,
    /// Byte alignment every ranged buffer view has to start on.
    pub alignment: u64,
    /// The most workgroups one dispatch can launch on each axis.
    pub max_workgroups: [u32; 3],
    /// The most threads one workgroup can hold on each axis.
    pub max_workgroup_size: [u32; 3],
    /// The most threads one workgroup can hold across all three axes.
    pub max_workgroup_invocations: u32,
    /// The most shared memory bytes one workgroup can declare.
    pub max_shared_memory: usize,
    /// The subgroup width the driver reports.
    pub subgroup_size: u32,
    /// The subgroup sizes a pipeline can pin, or `None` when not supported.
    pub pinnable_subgroup_sizes: Option<SubgroupSizes>,
    /// Whether pipelines can use 16-bit float arithmetic and 16-bit storage buffers.
    pub supports_f16: bool,
    /// Cooperative matrix shapes and element types supported by the device.
    pub cooperative_matrices: Vec<CooperativeMatrixProperties>,
    /// The device's working memory size in bytes, or zero when unknown.
    pub device_memory_bytes: u64,
    storable: ElementSet,
    computable: ElementSet,
    atomic_add: ElementSet,
}

impl Capabilities {
    pub fn from_properties(accelerator: Accelerator, properties: &DeviceProperties) -> Self {
        let base_elements = ElementSet::from_iter([
            ElementType::F32,
            ElementType::U8,
            ElementType::U16,
            ElementType::U32,
            ElementType::I8,
            ElementType::I16,
            ElementType::I32,
        ]);
        let elements = if properties.supports_f16 {
            base_elements.insert(ElementType::F16)
        } else {
            base_elements
        };
        let atomic_add = ElementSet::from_iter([ElementType::U32, ElementType::I32]);

        Self {
            accelerator,
            alignment: properties.storage_offset_alignment,
            max_workgroups: properties.max_workgroups,
            max_workgroup_size: properties.max_workgroup_size,
            max_workgroup_invocations: properties.max_workgroup_invocations,
            max_shared_memory: properties.max_shared_bytes as usize,
            subgroup_size: properties.subgroup_size,
            pinnable_subgroup_sizes: properties.pinnable_subgroup_sizes,
            supports_f16: properties.supports_f16,
            cooperative_matrices: properties.cooperative_matrices.clone(),
            device_memory_bytes: properties.device_memory_bytes,
            storable: elements,
            computable: elements,
            atomic_add,
        }
    }

    /// Describes a device without opening one.
    ///
    /// Required geometry limits start at zero so a test that forgets to set one fails at
    /// construction rather than silently computing wrong dispatch sizes.
    pub fn builder(accelerator: Accelerator) -> CapabilitiesBuilder {
        CapabilitiesBuilder {
            capabilities: Self {
                accelerator,
                alignment: 0,
                max_workgroups: [0, 0, 0],
                max_workgroup_size: [0, 0, 0],
                max_workgroup_invocations: 0,
                max_shared_memory: 0,
                subgroup_size: 0,
                pinnable_subgroup_sizes: None,
                supports_f16: false,
                cooperative_matrices: Vec::new(),
                device_memory_bytes: 0,
                storable: ElementSet::empty(),
                computable: ElementSet::empty(),
                atomic_add: ElementSet::empty(),
            },
        }
    }

    /// Whether a plane of this type can live in a buffer.
    pub fn can_store(&self, element: ElementType) -> bool {
        self.storable.contains(element)
    }

    /// Whether kernels can do arithmetic in this type.
    pub fn can_compute(&self, element: ElementType) -> bool {
        self.computable.contains(element)
    }

    /// Whether atomic add is available for this element type.
    pub fn can_atomic_add(&self, element: ElementType) -> bool {
        self.atomic_add.contains(element)
    }

    /// Whether the device supports any cooperative matrix configuration.
    pub fn has_cooperative_matrix(&self) -> bool {
        !self.cooperative_matrices.is_empty()
    }

    /// Whether the device supports a cooperative matrix with the given shape and element types.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches the seven cooperative matrix shape and type parameters"
    )]
    pub fn supports_cooperative_matrix(
        &self,
        m: u32,
        n: u32,
        k: u32,
        a: CooperativeMatrixType,
        b: CooperativeMatrixType,
        c: CooperativeMatrixType,
        result: CooperativeMatrixType,
    ) -> bool {
        self.cooperative_matrices.iter().any(|entry| {
            entry.m_size == m
                && entry.n_size == n
                && entry.k_size == k
                && entry.a_type == a
                && entry.b_type == b
                && entry.c_type == c
                && entry.result_type == result
        })
    }
}

/// Builds a [Capabilities] table by hand, for tests and solvers that need one without a device.
#[derive(Debug, Clone)]
pub struct CapabilitiesBuilder {
    capabilities: Capabilities,
}

impl CapabilitiesBuilder {
    pub fn storable(mut self, elements: impl IntoIterator<Item = ElementType>) -> Self {
        self.capabilities.storable = ElementSet::from_iter(elements);
        self
    }

    pub fn computable(mut self, elements: impl IntoIterator<Item = ElementType>) -> Self {
        self.capabilities.computable = ElementSet::from_iter(elements);
        self
    }

    pub fn atomic_add(mut self, elements: impl IntoIterator<Item = ElementType>) -> Self {
        self.capabilities.atomic_add = ElementSet::from_iter(elements);
        self
    }

    pub fn alignment(mut self, alignment: u64) -> Self {
        self.capabilities.alignment = alignment;
        self
    }

    pub fn subgroup_size(mut self, size: u32) -> Self {
        self.capabilities.subgroup_size = size;
        self
    }

    pub fn pinnable_subgroup_sizes(mut self, sizes: Option<SubgroupSizes>) -> Self {
        self.capabilities.pinnable_subgroup_sizes = sizes;
        self
    }

    pub fn max_workgroup_invocations(mut self, invocations: u32) -> Self {
        self.capabilities.max_workgroup_invocations = invocations;
        self
    }

    pub fn max_workgroup_size(mut self, size: [u32; 3]) -> Self {
        self.capabilities.max_workgroup_size = size;
        self
    }

    pub fn max_workgroups(mut self, groups: [u32; 3]) -> Self {
        self.capabilities.max_workgroups = groups;
        self
    }

    pub fn max_shared_memory(mut self, bytes: usize) -> Self {
        self.capabilities.max_shared_memory = bytes;
        self
    }

    pub fn supports_f16(mut self, supported: bool) -> Self {
        self.capabilities.supports_f16 = supported;
        self
    }

    pub fn cooperative_matrices(mut self, matrices: Vec<CooperativeMatrixProperties>) -> Self {
        self.capabilities.cooperative_matrices = matrices;
        self
    }

    pub fn device_memory_bytes(mut self, bytes: u64) -> Self {
        self.capabilities.device_memory_bytes = bytes;
        self
    }

    /// Finishes the table, refusing one that cannot describe a device.
    pub fn build(self) -> Capabilities {
        assert_ne!(
            self.capabilities.subgroup_size, 0,
            "CapabilitiesBuilder::subgroup_size was never set, so this table cannot describe a device",
        );
        assert_ne!(
            self.capabilities.max_workgroup_invocations, 0,
            "CapabilitiesBuilder::max_workgroup_invocations was never set, so this table cannot describe a device",
        );
        assert_ne!(
            self.capabilities.max_workgroups,
            [0, 0, 0],
            "CapabilitiesBuilder::max_workgroups was never set, so this table cannot describe a device",
        );

        self.capabilities
    }
}

/// Opens `accelerator` on `device` and reads what it can do.
///
/// Returns `None` when the backend cannot express the device or does not start.
pub fn capabilities_for(accelerator: Accelerator, device: Device) -> Option<Capabilities> {
    let client = probe_client(accelerator, device)?;
    let capabilities = Capabilities::from_properties(accelerator, client.properties());

    Some(capabilities)
}

#[cfg(test)]
mod tests {
    use av_gpu_client::{CooperativeMatrixScope, GpuFeatures};

    use super::*;
    use crate::default_accelerators;

    fn any_accelerator() -> Accelerator {
        default_accelerators()[0]
    }

    fn properties(supports_f16: bool) -> DeviceProperties {
        DeviceProperties {
            name: "Test GPU".to_string(),
            vendor_id: 0x1002,
            device_id: 0x1234,
            driver_version: 1,
            subgroup_size: 32,
            pinnable_subgroup_sizes: Some(SubgroupSizes {
                min: 32,
                max: 64,
                full_subgroups: true,
            }),
            supports_f16,
            enabled_features: GpuFeatures::none(),
            cooperative_matrices: Vec::new(),
            max_workgroups: [65535, 65535, 65535],
            max_shared_bytes: 48 << 10,
            max_workgroup_invocations: 1024,
            max_workgroup_size: [1024, 1024, 64],
            host_mapped_device_memory: true,
            device_memory_bytes: 8 << 30,
            storage_offset_alignment: 32,
        }
    }

    fn f16_into_f32_matrix() -> CooperativeMatrixProperties {
        CooperativeMatrixProperties {
            m_size: 16,
            n_size: 16,
            k_size: 16,
            a_type: CooperativeMatrixType::F16,
            b_type: CooperativeMatrixType::F16,
            c_type: CooperativeMatrixType::F32,
            result_type: CooperativeMatrixType::F32,
            saturating_accumulation: false,
            scope: CooperativeMatrixScope::Subgroup,
        }
    }

    #[test]
    fn the_geometry_is_read_straight_off_the_properties() {
        let props = properties(false);
        let capabilities = Capabilities::from_properties(any_accelerator(), &props);

        assert_eq!(capabilities.accelerator, any_accelerator());
        assert_eq!(capabilities.alignment, 32);
        assert_eq!(capabilities.max_workgroups, [65535, 65535, 65535]);
        assert_eq!(capabilities.max_workgroup_size, [1024, 1024, 64]);
        assert_eq!(capabilities.max_workgroup_invocations, 1024);
        assert_eq!(capabilities.max_shared_memory, 48 << 10);
        assert_eq!(capabilities.subgroup_size, 32);
        assert_eq!(capabilities.device_memory_bytes, 8 << 30);
        assert!(capabilities.pinnable_subgroup_sizes.is_some());
    }

    #[test]
    fn f16_capability_gates_f16_storage_and_compute() {
        let without = Capabilities::from_properties(any_accelerator(), &properties(false));
        assert!(!without.supports_f16);
        assert!(!without.can_store(ElementType::F16));
        assert!(!without.can_compute(ElementType::F16));
        assert!(without.can_store(ElementType::F32));
        assert!(without.can_compute(ElementType::F32));
        assert!(without.can_atomic_add(ElementType::U32));
        assert!(without.can_atomic_add(ElementType::I32));
        assert!(!without.can_atomic_add(ElementType::F32));

        let with = Capabilities::from_properties(any_accelerator(), &properties(true));
        assert!(with.supports_f16);
        assert!(with.can_store(ElementType::F16));
        assert!(with.can_compute(ElementType::F16));
    }

    #[test]
    fn cooperative_matrix_matching_checks_shape_and_types() {
        let mut props = properties(true);
        props.cooperative_matrices.push(f16_into_f32_matrix());

        let capabilities = Capabilities::from_properties(any_accelerator(), &props);

        assert!(capabilities.has_cooperative_matrix());
        assert!(capabilities.supports_cooperative_matrix(
            16,
            16,
            16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F32,
            CooperativeMatrixType::F32,
        ));
        assert!(!capabilities.supports_cooperative_matrix(
            16,
            16,
            16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F16,
            CooperativeMatrixType::F16,
        ));
    }

    #[test]
    fn a_built_table_answers_from_what_it_was_told() {
        let capabilities = Capabilities::builder(any_accelerator())
            .storable([ElementType::F32, ElementType::U16, ElementType::U8])
            .computable([ElementType::F32, ElementType::U8])
            .atomic_add([ElementType::U32])
            .alignment(64)
            .subgroup_size(32)
            .max_workgroup_invocations(1024)
            .max_workgroup_size([1024, 1024, 64])
            .max_workgroups([65535, 65535, 65535])
            .supports_f16(true)
            .cooperative_matrices(vec![f16_into_f32_matrix()])
            .device_memory_bytes(4 << 30)
            .build();

        assert!(capabilities.can_store(ElementType::U16));
        assert!(!capabilities.can_compute(ElementType::U16));
        assert!(capabilities.can_compute(ElementType::F32));
        assert!(capabilities.can_atomic_add(ElementType::U32));
        assert!(!capabilities.can_atomic_add(ElementType::U8));
        assert!(capabilities.supports_f16);
        assert!(capabilities.has_cooperative_matrix());
        assert_eq!(capabilities.device_memory_bytes, 4 << 30);
    }

    #[test]
    #[should_panic(expected = "CapabilitiesBuilder::subgroup_size was never set")]
    fn building_without_subgroup_size_fails_at_construction() {
        Capabilities::builder(any_accelerator())
            .max_workgroup_invocations(1024)
            .max_workgroups([65535, 65535, 65535])
            .build();
    }

    #[test]
    #[should_panic(expected = "CapabilitiesBuilder::max_workgroup_invocations was never set")]
    fn building_without_max_workgroup_invocations_fails_at_construction() {
        Capabilities::builder(any_accelerator())
            .subgroup_size(32)
            .max_workgroups([65535, 65535, 65535])
            .build();
    }

    #[test]
    #[should_panic(expected = "CapabilitiesBuilder::max_workgroups was never set")]
    fn building_without_max_workgroups_fails_at_construction() {
        Capabilities::builder(any_accelerator())
            .subgroup_size(32)
            .max_workgroup_invocations(1024)
            .build();
    }

    #[test]
    fn every_element_reports_its_own_width() {
        let widths = [
            (ElementType::U8, 1),
            (ElementType::I8, 1),
            (ElementType::F16, 2),
            (ElementType::BF16, 2),
            (ElementType::U16, 2),
            (ElementType::I16, 2),
            (ElementType::F32, 4),
            (ElementType::U32, 4),
            (ElementType::I32, 4),
        ];

        for (element, expected) in widths {
            assert_eq!(element.bytes(), expected, "{element:?}");
        }
    }

    #[test]
    fn element_type_displays_its_lower_case_spelling() {
        assert_eq!(ElementType::F32.to_string(), "f32");
        assert_eq!(ElementType::BF16.to_string(), "bf16");
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn the_built_backend_reports_a_usable_capability_table() {
        use crate::test_device;
        use crate::testing::TEST_ACCELERATOR;

        let capabilities =
            capabilities_for(TEST_ACCELERATOR, test_device()).expect("the backend should open");

        assert_eq!(capabilities.accelerator, TEST_ACCELERATOR);
        assert!(
            capabilities.alignment.is_power_of_two(),
            "{}",
            capabilities.alignment
        );
        assert!(capabilities.max_workgroup_invocations > 0);
        assert!(capabilities.subgroup_size > 0);
        assert!(capabilities.max_workgroups[0] > 0);
        assert!(capabilities.can_store(ElementType::F32));
        assert!(capabilities.can_compute(ElementType::F32));
    }

    #[cfg(all(feature = "gpu-tests", any(feature = "vulkan", feature = "metal")))]
    #[test]
    fn a_device_the_backend_does_not_have_reports_nothing() {
        use crate::testing::TEST_ACCELERATOR;

        assert!(capabilities_for(TEST_ACCELERATOR, Device::Discrete { index: 99 }).is_none());
    }
}
