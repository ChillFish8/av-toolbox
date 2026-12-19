#![no_std]

#[cfg(feature = "common")]
pub mod based;
#[cfg(feature = "eedi2")]
pub mod eedi2;
#[cfg(feature = "eedi3")]
pub mod eedi3;
#[cfg(feature = "common")]
pub mod merge;
#[cfg(feature = "nnedi3")]
pub mod nnedi3;
#[cfg(feature = "sangnom")]
pub mod sangnom;
#[cfg(feature = "common")]
pub mod transpose;
