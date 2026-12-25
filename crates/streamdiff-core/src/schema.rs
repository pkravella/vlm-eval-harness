use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunMeta {
    pub run_id: String,
    pub model_name: String,
    pub model_version: String,
    pub runtime: String,
    pub clock_mode: String,
    pub video_uri: String,
    pub video_sha256: String,
    /// Original video size, and the size of the frames the model was given.
    pub source_width: u32,
    pub source_height: u32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub hardware_info: String,
    pub config_json: String,
    pub created_at: String,
    /// Version of streamdiff that recorded the run, with its git commit if known.
    pub tool_version: String,
    /// `debug` or `release`.
    pub build_profile: String,
    /// `None` when the runner doesn't load a model file itself.
    pub model_sha256: Option<String>,
    /// Shared by repeated runs of one setup, which are compared together.
    pub group_id: String,
    /// Which clip of a set this run covers. `None` for a config with a single video.
    pub clip: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameEvent {
    pub run_id: String,
    pub frame_idx: u64,
    pub stream_ts_ms: f64,
    pub start_ts_ms: f64,
    pub end_ts_ms: f64,
    /// `None` when the runner skipped the frame (no inference, so nothing to time).
    pub latency_ms: Option<f64>,
    pub dropped: bool,
    pub deadline_missed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Detection {
    pub run_id: String,
    pub frame_idx: u64,
    pub stream_ts_ms: f64,
    pub track_id: Option<i64>,
    pub class_id: i32,
    pub class_name: String,
    pub score: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlmEvent {
    pub run_id: String,
    pub event_id: String,
    pub frame_start_idx: u64,
    pub frame_end_idx: u64,
    pub stream_ts_ms: f64,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub event_type: String,
    pub text: String,
    pub structured_json: Option<String>,
    pub tokens_out: Option<i64>,
    /// Prompt tokens, including the image. `None` if the server didn't report usage.
    pub tokens_in: Option<i64>,
    /// How many of `tokens_in` the server reused from its prompt cache.
    pub cached_tokens: Option<i64>,
}

/// A frame the runner tried to process and couldn't, e.g. because the VLM request timed out.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameError {
    pub run_id: String,
    pub frame_idx: u64,
    pub stream_ts_ms: f64,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowMetric {
    pub run_id: String,
    pub window_start_ms: f64,
    pub window_end_ms: f64,
    pub metric_name: String,
    pub metric_value: f64,
    pub meta_json: Option<String>,
}
