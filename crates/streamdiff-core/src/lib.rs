pub mod clock;
pub mod config;
pub mod detection_diff;
pub mod diff;
pub mod engine;
pub mod runner;
pub mod schema;
pub mod store;
pub mod tracker;
pub mod video;
pub mod vlm;
pub mod yolo;

pub use config::{ClockMode, EvalConfig, GateConfig, GateThresholds, ModelConfig, RunnerConfig};
pub use detection_diff::{ClassAgreement, DetectionAgreement, FrameDisagreement};
pub use diff::{DiffReport, GateResult, MetricDelta, WindowDelta, compute_diff, evaluate_gate};
pub use engine::{RunSummary, run_eval};
pub use schema::{Detection, FrameError, FrameEvent, RunMeta, VlmEvent, WindowMetric};
pub use store::{QueryTable, run_query};
