//! Writes a model's Markdown page: `cargo run --example model_doc -- <model.toml> <out.md>`.

use std::path::Path;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "usage: model_doc <model.toml> <out.md>");
    let model = brain_engine::load_model(Path::new(&args[1]))?;
    std::fs::write(&args[2], brain_engine::doc::markdown(&model))?;
    Ok(())
}
