use std::fmt;
use std::str::FromStr;

use crate::Accelerator;

/// Where to run the compute.
///
/// Each variant maps onto the concrete device selector passed to `av-gpu-client`.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Device {
    /// The device the backend picks for itself.
    #[default]
    Default,
    /// Discrete GPU at ordinal `index`.
    Discrete { index: usize },
    /// Integrated GPU at ordinal `index`.
    Integrated { index: usize },
    /// Virtual GPU at ordinal `index`.
    Virtual { index: usize },
    /// The software device, such as lavapipe under Vulkan.
    Cpu,
}

/// A device selector a backend cannot express.
#[derive(Debug, thiserror::Error)]
pub enum DeviceError {
    #[error("device '{device}' is not supported on the {accelerator} backend, use {supported}")]
    Unsupported {
        device: Device,
        accelerator: Accelerator,
        supported: &'static str,
    },
    #[error(
        "device '{device}' is not on this machine, the {accelerator} backend sees {available} {noun}",
        noun = gpu_noun(*.available)
    )]
    Missing {
        device: Device,
        accelerator: Accelerator,
        available: usize,
    },
}

fn gpu_noun(count: usize) -> &'static str {
    match count {
        1 => "GPU",
        _ => "GPUs",
    }
}

/// A device selector that could not be read.
#[derive(Debug, thiserror::Error)]
pub enum ParseDeviceError {
    #[error("device kind '{kind}' takes no index, only discrete, integrated and virtual take one")]
    UnexpectedIndex { kind: String },
    #[error("invalid device index '{index}'")]
    InvalidIndex { index: String },
    #[error(
        "unknown device kind '{kind}', expected default, discrete[:N], integrated[:N], virtual[:N] or cpu"
    )]
    UnknownKind { kind: String },
}

impl FromStr for Device {
    type Err = ParseDeviceError;

    /// Reads a selector, which is a kind and an optional `:N` ordinal.
    ///
    /// `default` and `cpu` take no ordinal. `discrete`, `integrated` and `virtual` take one and
    /// default it to zero.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (kind, index) = match text.split_once(':') {
            Some((kind, index)) => (kind, Some(index)),
            None => (text, None),
        };

        if matches!(kind, "default" | "cpu") && index.is_some() {
            return Err(ParseDeviceError::UnexpectedIndex {
                kind: kind.to_string(),
            });
        }

        let raw_index = index.unwrap_or("0");
        let parse_index = || -> Result<usize, ParseDeviceError> {
            raw_index.parse().map_err(|_| ParseDeviceError::InvalidIndex {
                index: raw_index.to_string(),
            })
        };

        match kind {
            "default" => Ok(Self::Default),
            "cpu" => Ok(Self::Cpu),
            "discrete" => {
                let index = parse_index()?;
                Ok(Self::Discrete { index })
            },
            "integrated" => {
                let index = parse_index()?;
                Ok(Self::Integrated { index })
            },
            "virtual" => {
                let index = parse_index()?;
                Ok(Self::Virtual { index })
            },
            other => Err(ParseDeviceError::UnknownKind {
                kind: other.to_string(),
            }),
        }
    }
}

impl fmt::Display for Device {
    /// Writes the selector spelling [FromStr] accepts, so a device prints as `discrete:1`
    /// rather than as its variant name.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Default => formatter.write_str("default"),
            Self::Discrete { index } => write!(formatter, "discrete:{index}"),
            Self::Integrated { index } => write!(formatter, "integrated:{index}"),
            Self::Virtual { index } => write!(formatter, "virtual:{index}"),
            Self::Cpu => formatter.write_str("cpu"),
        }
    }
}

impl Device {
    pub(crate) fn to_gpu_device(self) -> av_gpu_client::Device {
        match self {
            Self::Default => av_gpu_client::Device::Default,
            Self::Discrete { index } => av_gpu_client::Device::Discrete { index },
            Self::Integrated { index } => av_gpu_client::Device::Integrated { index },
            Self::Virtual { index } => av_gpu_client::Device::Virtual { index },
            Self::Cpu => av_gpu_client::Device::Cpu,
        }
    }

    pub(crate) fn from_gpu_device(device: av_gpu_client::Device) -> Self {
        match device {
            av_gpu_client::Device::Default => Self::Default,
            av_gpu_client::Device::Discrete { index } => Self::Discrete { index },
            av_gpu_client::Device::Integrated { index } => Self::Integrated { index },
            av_gpu_client::Device::Virtual { index } => Self::Virtual { index },
            av_gpu_client::Device::Cpu => Self::Cpu,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kind_without_an_index_parses() {
        assert_eq!(
            "default".parse::<Device>().expect("should parse"),
            Device::Default
        );
        assert_eq!("cpu".parse::<Device>().expect("should parse"), Device::Cpu);
    }

    #[test]
    fn an_indexed_kind_defaults_to_zero() {
        let parsed = "discrete".parse::<Device>().expect("should parse");
        assert_eq!(parsed, Device::Discrete { index: 0 });
    }

    #[test]
    fn an_indexed_kind_takes_its_index() {
        let parsed = "discrete:3".parse::<Device>().expect("should parse");
        assert_eq!(parsed, Device::Discrete { index: 3 });

        let parsed = "integrated:1".parse::<Device>().expect("should parse");
        assert_eq!(parsed, Device::Integrated { index: 1 });

        let parsed = "virtual:2".parse::<Device>().expect("should parse");
        assert_eq!(parsed, Device::Virtual { index: 2 });
    }

    #[test]
    fn parsing_rejects_an_unknown_kind() {
        let error = "unicorn".parse::<Device>().expect_err("should reject");
        assert!(matches!(error, ParseDeviceError::UnknownKind { .. }));
    }

    #[test]
    fn parsing_rejects_a_non_numeric_index() {
        let error = "discrete:abc".parse::<Device>().expect_err("should reject");
        assert!(matches!(error, ParseDeviceError::InvalidIndex { .. }));
    }

    #[test]
    fn parsing_rejects_an_index_on_a_kind_that_takes_none() {
        let error = "default:1".parse::<Device>().expect_err("should reject");
        assert!(matches!(error, ParseDeviceError::UnexpectedIndex { .. }));
        assert!(error.to_string().contains("default"), "{error}");

        let error = "cpu:2".parse::<Device>().expect_err("should reject");
        assert!(error.to_string().contains("cpu"), "{error}");
    }

    #[test]
    fn a_device_displays_as_its_selector() {
        assert_eq!(Device::Default.to_string(), "default");
        assert_eq!(Device::Discrete { index: 1 }.to_string(), "discrete:1");
        assert_eq!(Device::Integrated { index: 0 }.to_string(), "integrated:0");
        assert_eq!(Device::Virtual { index: 2 }.to_string(), "virtual:2");
        assert_eq!(Device::Cpu.to_string(), "cpu");
    }

    #[test]
    fn a_displayed_device_parses_back_to_itself() {
        let devices = [
            Device::Default,
            Device::Discrete { index: 3 },
            Device::Integrated { index: 1 },
            Device::Virtual { index: 0 },
            Device::Cpu,
        ];

        for device in devices {
            let printed = device.to_string();
            let parsed = printed.parse::<Device>().expect("should parse");
            assert_eq!(parsed, device, "{printed}");
        }
    }

    #[test]
    fn the_default_device_is_the_backend_default() {
        assert_eq!(Device::default(), Device::Default);
    }

    #[test]
    fn gpu_device_conversion_roundtrips_every_variant() {
        let devices = [
            Device::Default,
            Device::Discrete { index: 2 },
            Device::Integrated { index: 1 },
            Device::Virtual { index: 3 },
            Device::Cpu,
        ];

        for device in devices {
            let converted = device.to_gpu_device();
            let roundtripped = Device::from_gpu_device(converted);
            assert_eq!(roundtripped, device, "{device}");
        }
    }

    #[test]
    fn a_missing_device_names_how_many_gpus_the_backend_sees() {
        let accelerator = crate::default_accelerators()[0];
        let one = DeviceError::Missing {
            device: Device::Discrete { index: 1 },
            accelerator,
            available: 1,
        };
        let two = DeviceError::Missing {
            device: Device::Discrete { index: 2 },
            accelerator,
            available: 2,
        };

        let one_message = one.to_string();
        let two_message = two.to_string();

        assert_eq!(
            one_message,
            format!("device 'discrete:1' is not on this machine, the {accelerator} backend sees 1 GPU"),
        );
        assert!(two_message.ends_with("sees 2 GPUs"), "{two_message}");
    }
}
