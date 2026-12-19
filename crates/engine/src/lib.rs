//! Spiking neural network engine: model files, network builder and GPU stepper.

pub mod build;
pub mod fixed;
pub mod model;
pub mod neuron;
pub mod philox;

pub use build::{Network, NeuronId, build};
pub use model::{Model, Provenance, Status, load_model, parse_model};
pub use neuron::{NeuronModel, model_by_name};
