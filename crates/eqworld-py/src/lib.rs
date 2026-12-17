//! PyO3 entry point for `eqworld._native` (stub for future Rust scale-up).
//!
//! When enabled, exports `RustProverBackend` and `RustRefuterBackend` matching
//! `eqworld.core.protocols.ProverBackend` and `RefuterBackend`.

pub use eqworld_core::{Equation, Status, Term};
