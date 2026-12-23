use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ClockMode {
    Deterministic,
    Realtime,
}

impl ClockMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            ClockMode::Deterministic => "deterministic",
            ClockMode::Realtime => "realtime",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RunnerConfig {
    Stub {
        #[serde(default = "default_stub_latency_ms")]
        simulated_latency_ms: f64,
        #[serde(default = "default_stub_detections")]
        detections_per_frame: usize,
    },
    OnnxYolo {
        model_path: String,
        #[serde(default = "default_yolo_input_size")]
        input_size: u32,
        #[serde(default = "default_conf_threshold")]
        conf_threshold: f32,
        #[serde(default = "default_iou_threshold")]
        iou_threshold: f32,
        #[serde(default)]
        labels_path: Option<String>,
        #[serde(default)]
        enable_tracking: bool,
        #[serde(default = "default_track_high_thresh")]
        track_high_thresh: f32,
        #[serde(default = "default_track_low_thresh")]
        track_low_thresh: f32,
        #[serde(default = "default_track_match_iou")]
        track_match_iou: f32,
        #[serde(default = "default_track_max_lost")]
        track_max_lost_frames: u64,
    },
    OpenaiVlm {
        endpoint: String,
        model: String,
        prompt: String,
        #[serde(default)]
        api_key_env: Option<String>,
        #[serde(default = "default_sample_every_n_frames")]
        sample_every_n_frames: u64,
        #[serde(default = "default_true")]
        stream: bool,
        #[serde(default = "default_max_tokens")]
        max_tokens: Option<u32>,
        #[serde(default = "default_temperature")]
        temperature: Option<f32>,
        #[serde(default = "default_jpeg_quality")]
        jpeg_quality: u8,
        #[serde(default = "default_timeout_secs")]
        timeout_secs: u64,
        #[serde(default = "default_event_type")]
        event_type: String,
        #[serde(default)]
        json_mode: bool,
        /// Ask for token counts when streaming. Turn off if the server rejects `stream_options`.
        #[serde(default = "default_true")]
        report_usage: bool,
        /// Start every prompt with a unique tag so the server can't reuse cached image work.
        #[serde(default)]
        avoid_prompt_cache: bool,
    },
    StdioJsonl {
        /// Program and arguments, started once per run.
        command: Vec<String>,
        /// Longest wait for a reply. The first one includes the time to load the model.
        #[serde(default = "default_timeout_secs")]
        timeout_secs: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalConfig {
    pub video_uri: String,
    #[serde(default = "default_clock_mode")]
    pub clock_mode: ClockMode,
    #[serde(default = "default_deadline_ms")]
    pub deadline_ms: f64,
    #[serde(default)]
    pub max_frames: Option<u64>,
    #[serde(default)]
    pub warmup_frames: u64,
    #[serde(default = "default_window_ms")]
    pub window_ms: f64,
    #[serde(default)]
    pub target_width: Option<u32>,
    #[serde(default)]
    pub target_height: Option<u32>,
    pub model: ModelConfig,
    pub runner: RunnerConfig,
}

impl EvalConfig {
    pub fn from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;
        toml::from_str(&raw)
            .with_context(|| format!("failed to parse eval config {}", path.display()))
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateThresholds {
    pub latency_p95_pct_increase: Option<f64>,
    pub drop_rate_max: Option<f64>,
    pub deadline_miss_rate_max: Option<f64>,
    pub track_frag_rate_increase: Option<f64>,
    pub vlm_ttft_p95_ms_max: Option<f64>,
    pub vlm_event_agreement_min: Option<f64>,
    pub det_agreement_min: Option<f64>,
    /// These four need labels. The `decrease` rules compare with the baseline, in points out of 1.
    pub recall_min: Option<f64>,
    pub precision_min: Option<f64>,
    pub recall_decrease_max: Option<f64>,
    pub precision_decrease_max: Option<f64>,
    /// Largest share of candidate frames that may fail. Defaults to 0 when any frame failed.
    pub error_rate_max: Option<f64>,
    /// By default the gate fails when the two runs used different videos.
    #[serde(default)]
    pub allow_video_mismatch: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateConfig {
    pub thresholds: GateThresholds,
}

impl GateConfig {
    pub fn from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read gate file {}", path.display()))?;
        toml::from_str(&raw)
            .with_context(|| format!("failed to parse gate config {}", path.display()))
    }
}

fn default_clock_mode() -> ClockMode {
    ClockMode::Deterministic
}

fn default_deadline_ms() -> f64 {
    33.3
}

fn default_window_ms() -> f64 {
    1000.0
}

fn default_stub_latency_ms() -> f64 {
    5.0
}

fn default_stub_detections() -> usize {
    1
}

fn default_yolo_input_size() -> u32 {
    640
}

fn default_conf_threshold() -> f32 {
    0.25
}

fn default_iou_threshold() -> f32 {
    0.45
}

fn default_track_high_thresh() -> f32 {
    0.5
}

fn default_track_low_thresh() -> f32 {
    0.1
}

fn default_track_match_iou() -> f32 {
    0.25
}

fn default_track_max_lost() -> u64 {
    30
}

fn default_sample_every_n_frames() -> u64 {
    30
}

fn default_true() -> bool {
    true
}

fn default_max_tokens() -> Option<u32> {
    Some(256)
}

fn default_temperature() -> Option<f32> {
    Some(0.0)
}

fn default_jpeg_quality() -> u8 {
    80
}

fn default_timeout_secs() -> u64 {
    60
}

fn default_event_type() -> String {
    "caption".to_string()
}
