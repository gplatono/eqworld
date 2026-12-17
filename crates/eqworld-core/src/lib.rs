//! Pure-Rust core for `eqworld` (Milestone 1 stub).
//!
//! Mirrors `python/eqworld/core/types.py` so the Python backend can be swapped
//! transparently once we scale up RL and long-horizon self-play search.

/// Compact binary magma term (prefix/arena-friendly representation).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Term {
    Var(u8),
    Op(Box<Term>, Box<Term>),
}

/// Universally quantified equational law: `lhs = rhs`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Equation {
    pub lhs: Term,
    pub rhs: Term,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Proved,
    Refuted,
    Unknown,
}
