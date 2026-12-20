//! The live server: one engine thread runs a [`brain_engine::session::Session`] and streams JSON frames to
//! every connected viewer.

pub mod engine;
pub mod protocol;
