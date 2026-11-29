//! 连续五笔解码器的公共接口。

pub mod code_table;
pub mod config;
pub mod decoder;
#[cfg(feature = "tiny")]
pub mod engine;
pub mod evaluation;
pub mod feedback;
pub mod ime;
pub mod language_model;
pub mod lexicon;
pub mod llm_search;
pub mod personal;
pub mod presentation;
#[cfg(feature = "tiny")]
pub mod quality;
pub mod reverse_lookup;
#[cfg(all(feature = "mlx", target_os = "macos"))]
pub mod tiny_mlx;
pub mod word_lm;

pub use code_table::{CodeEntry, CodeTable};
pub use config::DecoderConfig;
pub use decoder::{Candidate, DecodeError, Decoder, Segment};
pub use evaluation::{EvaluationReport, evaluate_file};
pub use language_model::LanguageModel;

#[cfg(all(test, feature = "tiny"))]
#[path = "../tests/external/regression.rs"]
mod external_regression;
