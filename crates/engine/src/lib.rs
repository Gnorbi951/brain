//! Spiking neural network engine: model files, network builder and GPU stepper.

pub mod build;
pub mod doc;
pub mod fixed;
pub mod gpu;
pub mod model;
pub mod neuron;
pub mod philox;
pub mod readout;
pub mod session;
pub mod stim;
#[doc(hidden)]
pub mod testing;

pub use build::{Network, NeuronId, build};
pub use gpu::sim::{BatchResult, RecordSpec, Sim, SimOptions, Spike, SpikeRecord};
pub use model::{Model, Provenance, Status, load_model, parse_model};
pub use neuron::{NeuronModel, model_by_name};
