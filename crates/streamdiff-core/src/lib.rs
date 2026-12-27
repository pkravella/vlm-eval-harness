pub mod answers;
pub mod average_precision;
pub mod clips;
pub mod clock;
pub mod config;
pub mod detection_diff;
pub mod diff;
pub mod engine;
mod hardware;
pub mod labels;
pub mod noise;
pub mod overall;
pub mod redact;
pub mod runner;
pub mod schema;
pub mod stdio;
pub mod store;
pub mod tracker;
pub mod tracking;
pub mod video;
pub mod vlm;
pub mod yolo;

pub use answers::{AnswerReport, Answers, FieldAccuracy, ValueRecall, VlmMatch, WrongAnswer};
pub use average_precision::{AveragePrecision, ClassAp};
pub use clips::{
    ClipDiff, ClipDrop, ClipGate, MissingClip, SetDiff, SetGate, SetValueRecall, compute_set_diff,
    evaluate_set_gate, load_clip_answers, load_clip_labels,
};
pub use config::{
    Clip, ClockMode, EvalConfig, GateConfig, GateThresholds, ModelConfig, OverallThresholds,
    RunnerConfig,
};
pub use detection_diff::{ClassAgreement, DetectionAgreement, FrameDisagreement};
pub use diff::{
    AccuracyReport, DiffReport, GateCheck, GateResult, MetricDelta, RunStats, SetupChange,
    WindowDelta, compute_diff, evaluate_gate,
};
pub use engine::{BUILD_PROFILE, RunSummary, TOOL_VERSION, run_eval};
pub use labels::{Accuracy, ClassAccuracy, Labels};
pub use noise::{MIN_RUNS, Noise};
pub use overall::{MIN_CLIPS_FOR_RANGE, OverallCheck, Tally};
pub use redact::hide_passwords;
pub use schema::{Detection, FrameError, FrameEvent, RunMeta, VlmEvent, WindowMetric};
pub use store::{QueryTable, mark_starting, run_query, run_query_rounded};
pub use tracking::{IdSwitch, TrackAccuracy};
