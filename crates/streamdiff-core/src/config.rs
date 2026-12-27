use crate::video::check_exists;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeSet;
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
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub name: String,
    pub version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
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
        /// `"none"` leaves it out of requests, for servers that reject it.
        #[serde(default = "default_max_tokens", deserialize_with = "value_or_none")]
        max_tokens: Option<u32>,
        /// `"none"` leaves it out of requests, for servers that reject it.
        #[serde(default = "default_temperature", deserialize_with = "value_or_none")]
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

impl RunnerConfig {
    /// The model file this runner loads itself, if any.
    pub fn model_file(&self) -> Option<&Path> {
        match self {
            Self::OnnxYolo { model_path, .. } => Some(Path::new(model_path)),
            Self::Stub { .. } | Self::OpenaiVlm { .. } | Self::StdioJsonl { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    /// Identifies the clip in both runs. `EvalConfig::from_path` fills it in from the file name.
    #[serde(default)]
    pub name: String,
    pub video_uri: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalConfig {
    /// Empty when `clips` is used instead.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub video_uri: String,
    /// Videos to run as one set, compared clip by clip.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clips: Vec<Clip>,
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
        let mut config: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse eval config {}", path.display()))?;
        config
            .name_clips()
            .and_then(|()| config.validate())
            .with_context(|| format!("invalid eval config {}", path.display()))?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        if !(self.deadline_ms.is_finite() && self.deadline_ms > 0.0) {
            bail!("deadline_ms = {} must be more than 0", self.deadline_ms);
        }
        if !(self.window_ms.is_finite() && self.window_ms > 0.0) {
            bail!("window_ms = {} must be more than 0", self.window_ms);
        }
        if self.max_frames == Some(0) {
            bail!("max_frames must be at least 1");
        }
        if self.target_width == Some(0) {
            bail!("target_width must be at least 1");
        }
        if self.target_height == Some(0) {
            bail!("target_height must be at least 1");
        }
        match &self.runner {
            RunnerConfig::Stub {
                simulated_latency_ms,
                ..
            } => {
                if !(simulated_latency_ms.is_finite() && *simulated_latency_ms >= 0.0) {
                    bail!("simulated_latency_ms = {simulated_latency_ms} must be 0 or more");
                }
            }
            RunnerConfig::OnnxYolo {
                input_size,
                conf_threshold,
                iou_threshold,
                track_high_thresh,
                track_low_thresh,
                track_match_iou,
                ..
            } => {
                if *input_size == 0 {
                    bail!("input_size must be at least 1");
                }
                for (name, v) in [
                    ("conf_threshold", *conf_threshold),
                    ("iou_threshold", *iou_threshold),
                    ("track_high_thresh", *track_high_thresh),
                    ("track_low_thresh", *track_low_thresh),
                    ("track_match_iou", *track_match_iou),
                ] {
                    if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                        bail!("{name} = {v} must be between 0 and 1");
                    }
                }
                if track_low_thresh > track_high_thresh {
                    bail!(
                        "track_low_thresh ({track_low_thresh}) can't be above track_high_thresh ({track_high_thresh})"
                    );
                }
            }
            RunnerConfig::OpenaiVlm {
                sample_every_n_frames,
                jpeg_quality,
                timeout_secs,
                max_tokens,
                temperature,
                ..
            } => {
                if *sample_every_n_frames == 0 {
                    bail!("sample_every_n_frames must be at least 1");
                }
                if !(1..=100).contains(jpeg_quality) {
                    bail!("jpeg_quality = {jpeg_quality} must be between 1 and 100");
                }
                if *timeout_secs == 0 {
                    bail!("timeout_secs must be at least 1");
                }
                if *max_tokens == Some(0) {
                    bail!("max_tokens must be at least 1 (or \"none\")");
                }
                if let Some(t) = temperature
                    && !(t.is_finite() && *t >= 0.0)
                {
                    bail!("temperature = {t} must be 0 or more (or \"none\")");
                }
            }
            RunnerConfig::StdioJsonl {
                command,
                timeout_secs,
            } => {
                if command.is_empty() {
                    bail!("stdio_jsonl needs a command");
                }
                if *timeout_secs == 0 {
                    bail!("timeout_secs must be at least 1");
                }
            }
        }
        Ok(())
    }

    fn name_clips(&mut self) -> Result<()> {
        if self.video_uri.is_empty() == self.clips.is_empty() {
            bail!("set either video_uri or [[clips]]");
        }
        let mut names = BTreeSet::new();
        for clip in &mut self.clips {
            if clip.name.is_empty() {
                // A stream's address says little about it, and can hold a password.
                if clip.video_uri.contains("://") {
                    bail!("a clip that isn't a file needs a name");
                }
                clip.name = Path::new(&clip.video_uri)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .context("a clip has no video_uri")?;
            }
            // Names are also used to find each clip's labels and answers.
            if clip.name.contains(['/', '\\']) {
                bail!("clip name '{}' can't contain slashes", clip.name);
            }
            // Some file systems ignore case.
            if !names.insert(clip.name.to_lowercase()) {
                bail!(
                    "two clips are called '{}'; give each its own name",
                    clip.name
                );
            }
        }
        Ok(())
    }

    /// Finds missing files before the first clip runs, rather than partway through the set.
    pub fn check_clips(&self) -> Result<()> {
        self.clips
            .iter()
            .try_for_each(|clip| check_exists(&clip.video_uri))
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
    /// Smallest share of frames that both runs must have processed, rather than dropped or failed
    /// on. Defaults to 0.9 when a quality rule is set.
    pub compared_frames_min: Option<f64>,
    /// Fewest frames a quality score may rest on. Defaults to 10 when a quality rule is set.
    pub scored_frames_min: Option<u64>,
    /// The `class_` rules leave out classes with fewer labeled objects than this, or fewer
    /// detections for precision.
    pub class_objects_min: Option<u64>,
    /// The `answer_value_recall` rules leave out values expected on fewer frames than this.
    pub answer_value_frames_min: Option<u64>,
    /// These four need labels. The `decrease` rules compare with the baseline, in points out of 1.
    pub recall_min: Option<f64>,
    pub precision_min: Option<f64>,
    pub recall_decrease_max: Option<f64>,
    pub precision_decrease_max: Option<f64>,
    /// The same four for each labeled class on its own. The worst class decides.
    pub class_recall_min: Option<f64>,
    pub class_precision_min: Option<f64>,
    pub class_recall_decrease_max: Option<f64>,
    pub class_precision_decrease_max: Option<f64>,
    /// These need labels and confidence scores.
    pub map50_min: Option<f64>,
    pub map50_decrease_max: Option<f64>,
    pub map50_95_min: Option<f64>,
    pub map50_95_decrease_max: Option<f64>,
    /// These three need labels with track IDs. The last is a number of switches per video.
    pub idf1_min: Option<f64>,
    pub idf1_decrease_max: Option<f64>,
    pub id_switches_increase_max: Option<f64>,
    /// These two need the right answers. A decrease is in points out of 1.
    pub answer_accuracy_min: Option<f64>,
    pub answer_accuracy_decrease_max: Option<f64>,
    /// Of the frames where a field should have had a certain value, such as `hazard = true`, the
    /// share that did. The worst value decides.
    pub answer_value_recall_min: Option<f64>,
    pub answer_value_recall_decrease_max: Option<f64>,
    /// Largest share of candidate frames that may fail. Defaults to 0 when any frame failed.
    pub error_rate_max: Option<f64>,
    /// By default the gate fails when the two runs used different videos.
    #[serde(default)]
    pub allow_video_mismatch: bool,
    /// By default the gate fails when one run covered frames that the other skipped or never read.
    #[serde(default)]
    pub allow_frame_mismatch: bool,
    /// By default latency rules fail when the runs used different runtimes, e.g. CPU and CUDA.
    #[serde(default)]
    pub allow_runtime_mismatch: bool,
    /// By default latency rules fail when the runs used different hardware.
    #[serde(default)]
    pub allow_hardware_mismatch: bool,
    /// By default the gate fails when runs labeled as different models used the same model file.
    #[serde(default)]
    pub allow_same_model_file: bool,
}

impl GateThresholds {
    /// Catches limits that can't work, such as `drop_rate_max = 5`, which nothing could exceed.
    fn validate(&self) -> Result<()> {
        for (name, value, min) in [
            ("drop_rate_max", self.drop_rate_max, 0.0),
            ("deadline_miss_rate_max", self.deadline_miss_rate_max, 0.0),
            ("error_rate_max", self.error_rate_max, 0.0),
            ("det_agreement_min", self.det_agreement_min, 0.0),
            ("vlm_event_agreement_min", self.vlm_event_agreement_min, 0.0),
            ("compared_frames_min", self.compared_frames_min, 0.0),
            ("recall_min", self.recall_min, 0.0),
            ("precision_min", self.precision_min, 0.0),
            ("map50_min", self.map50_min, 0.0),
            ("map50_95_min", self.map50_95_min, 0.0),
            ("idf1_min", self.idf1_min, 0.0),
            ("answer_accuracy_min", self.answer_accuracy_min, 0.0),
            ("class_recall_min", self.class_recall_min, 0.0),
            ("class_precision_min", self.class_precision_min, 0.0),
            ("answer_value_recall_min", self.answer_value_recall_min, 0.0),
            // A negative decrease asks for an improvement.
            ("recall_decrease_max", self.recall_decrease_max, -1.0),
            ("precision_decrease_max", self.precision_decrease_max, -1.0),
            ("map50_decrease_max", self.map50_decrease_max, -1.0),
            ("map50_95_decrease_max", self.map50_95_decrease_max, -1.0),
            ("idf1_decrease_max", self.idf1_decrease_max, -1.0),
            (
                "answer_accuracy_decrease_max",
                self.answer_accuracy_decrease_max,
                -1.0,
            ),
            (
                "class_recall_decrease_max",
                self.class_recall_decrease_max,
                -1.0,
            ),
            (
                "class_precision_decrease_max",
                self.class_precision_decrease_max,
                -1.0,
            ),
            (
                "answer_value_recall_decrease_max",
                self.answer_value_recall_decrease_max,
                -1.0,
            ),
        ] {
            if let Some(v) = value
                && !(min..=1.0).contains(&v)
            {
                bail!("{name} = {v} must be between {min} and 1; for example, 5% is 0.05");
            }
        }
        for (name, value) in [
            ("latency_p95_pct_increase", self.latency_p95_pct_increase),
            ("track_frag_rate_increase", self.track_frag_rate_increase),
            ("vlm_ttft_p95_ms_max", self.vlm_ttft_p95_ms_max),
            ("id_switches_increase_max", self.id_switches_increase_max),
        ] {
            if value.is_some_and(|v| !v.is_finite()) {
                bail!("{name} must be a normal number");
            }
        }
        if self.vlm_ttft_p95_ms_max.is_some_and(|v| v <= 0.0) {
            bail!("vlm_ttft_p95_ms_max must be more than 0");
        }
        Ok(())
    }
}

/// Quality scores need this many frames, unless a rule says otherwise. A perfect score on a frame
/// or two says nothing.
pub(crate) const DEFAULT_SCORED_FRAMES_MIN: u64 = 10;

/// Rules for all the clips of a set together. They mean the same as in `GateThresholds`, but count
/// every frame or object of every clip.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverallThresholds {
    pub det_agreement_min: Option<f64>,
    pub vlm_event_agreement_min: Option<f64>,
    pub recall_min: Option<f64>,
    pub precision_min: Option<f64>,
    pub recall_decrease_max: Option<f64>,
    pub precision_decrease_max: Option<f64>,
    pub class_recall_min: Option<f64>,
    pub class_precision_min: Option<f64>,
    pub class_recall_decrease_max: Option<f64>,
    pub class_precision_decrease_max: Option<f64>,
    pub answer_accuracy_min: Option<f64>,
    pub answer_accuracy_decrease_max: Option<f64>,
    pub answer_value_recall_min: Option<f64>,
    pub answer_value_recall_decrease_max: Option<f64>,
    /// These three count over all the clips too.
    pub scored_frames_min: Option<u64>,
    pub class_objects_min: Option<u64>,
    pub answer_value_frames_min: Option<u64>,
}

impl OverallThresholds {
    pub(crate) fn judges_labels(&self) -> bool {
        [
            self.recall_min,
            self.precision_min,
            self.recall_decrease_max,
            self.precision_decrease_max,
            self.class_recall_min,
            self.class_precision_min,
            self.class_recall_decrease_max,
            self.class_precision_decrease_max,
        ]
        .iter()
        .any(Option::is_some)
    }

    pub(crate) fn judges_answers(&self) -> bool {
        [
            self.answer_accuracy_min,
            self.answer_accuracy_decrease_max,
            self.answer_value_recall_min,
            self.answer_value_recall_decrease_max,
        ]
        .iter()
        .any(Option::is_some)
    }

    pub fn has_rules(&self) -> bool {
        self.judges_labels()
            || self.judges_answers()
            || self.det_agreement_min.is_some()
            || self.vlm_event_agreement_min.is_some()
    }

    fn validate(&self) -> Result<()> {
        // The limits have the same valid ranges as the rules for single clips.
        GateThresholds {
            det_agreement_min: self.det_agreement_min,
            vlm_event_agreement_min: self.vlm_event_agreement_min,
            recall_min: self.recall_min,
            precision_min: self.precision_min,
            recall_decrease_max: self.recall_decrease_max,
            precision_decrease_max: self.precision_decrease_max,
            class_recall_min: self.class_recall_min,
            class_precision_min: self.class_precision_min,
            class_recall_decrease_max: self.class_recall_decrease_max,
            class_precision_decrease_max: self.class_precision_decrease_max,
            answer_accuracy_min: self.answer_accuracy_min,
            answer_accuracy_decrease_max: self.answer_accuracy_decrease_max,
            answer_value_recall_min: self.answer_value_recall_min,
            answer_value_recall_decrease_max: self.answer_value_recall_decrease_max,
            ..Default::default()
        }
        .validate()
        .context("in [overall]")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateConfig {
    /// For a single video, or each clip of a set on its own.
    #[serde(default)]
    pub thresholds: GateThresholds,
    /// For all the clips of a set together.
    #[serde(default)]
    pub overall: OverallThresholds,
}

impl GateConfig {
    pub fn from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read gate file {}", path.display()))?;
        let config: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse gate config {}", path.display()))?;
        config
            .thresholds
            .validate()
            .and_then(|()| config.overall.validate())
            .with_context(|| format!("invalid gate config {}", path.display()))?;
        Ok(config)
    }
}

/// TOML has no null, so `"none"` stands for a setting that's turned off.
fn value_or_none<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Setting<T> {
        Value(T),
        Word(String),
    }
    match Setting::deserialize(deserializer) {
        Ok(Setting::Value(v)) => Ok(Some(v)),
        Ok(Setting::Word(w)) if w == "none" => Ok(None),
        _ => Err(serde::de::Error::custom(
            "max_tokens must be a whole number and temperature a number, or \"none\" to leave them out",
        )),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn load_gate(text: &str) -> Result<GateConfig> {
        let path = std::env::temp_dir().join(format!("streamdiff-{}.toml", uuid::Uuid::new_v4()));
        fs::write(&path, text).unwrap();
        let result = GateConfig::from_path(&path);
        fs::remove_file(&path).unwrap();
        result
    }

    #[test]
    fn limits_that_can_never_work_are_rejected() {
        for rule in [
            "drop_rate_max = 5",
            "deadline_miss_rate_max = 10",
            "error_rate_max = 2.0",
            "det_agreement_min = 90",
            "compared_frames_min = 90",
            "vlm_event_agreement_min = -0.1",
            "recall_min = 80",
            "precision_min = 80",
            "recall_decrease_max = 2",
            "precision_decrease_max = 2",
            "map50_min = 80",
            "map50_95_min = 80",
            "map50_decrease_max = 2",
            "map50_95_decrease_max = 2",
            "idf1_min = 80",
            "idf1_decrease_max = 2",
            "id_switches_increase_max = inf",
            "answer_accuracy_min = 80",
            "answer_accuracy_decrease_max = 2",
            "latency_p95_pct_increase = inf",
            "track_frag_rate_increase = nan",
            "vlm_ttft_p95_ms_max = 0",
        ] {
            let name = rule.split(' ').next().unwrap();
            let err = match load_gate(&format!("[thresholds]\n{rule}\n")) {
                Ok(_) => panic!("accepted {rule}"),
                Err(err) => format!("{err:#}"),
            };
            assert!(err.contains(name), "{err}");
        }
    }

    #[test]
    fn usable_limits_are_accepted() {
        // Negative changes ask for an improvement.
        load_gate(
            "[thresholds]\ndrop_rate_max = 0.0\nrecall_min = 1.0\nrecall_decrease_max = -0.01\nlatency_p95_pct_increase = -10",
        )
        .unwrap();
    }

    #[test]
    fn gate_settings_outside_the_thresholds_table_are_rejected() {
        assert!(
            load_gate("allow_video_mismatch = true\n[thresholds]\ndrop_rate_max = 0.1").is_err()
        );
    }

    #[test]
    fn misspelled_run_settings_are_rejected() {
        let good = "video_uri = \"v.mp4\"\ndeadline_ms = 5.0\n[model]\nname = \"m\"\nversion = \"1\"\n[runner]\ntype = \"stub\"\nsimulated_latency_ms = 1.0\n";
        toml::from_str::<EvalConfig>(good).unwrap();
        for (right, wrong) in [
            ("deadline_ms", "deadlin_ms"),
            ("version = \"1\"", "version = \"1\"\nversoin = \"2\""),
            ("simulated_latency_ms", "simulated_latencyms"),
        ] {
            let err = match toml::from_str::<EvalConfig>(&good.replace(right, wrong)) {
                Ok(_) => panic!("accepted {wrong}"),
                Err(err) => err.to_string(),
            };
            assert!(err.contains("unknown field"), "{err}");
        }
    }

    #[test]
    fn vlm_request_limits_can_be_left_out() {
        let load = |extra: &str| {
            toml::from_str::<EvalConfig>(&format!(
                "video_uri = \"v.mp4\"\n[model]\nname = \"m\"\nversion = \"1\"\n[runner]\ntype = \"openai_vlm\"\nendpoint = \"e\"\nmodel = \"m\"\nprompt = \"p\"\n{extra}"
            ))
            .map(|c| match c.runner {
                RunnerConfig::OpenaiVlm { max_tokens, temperature, .. } => (max_tokens, temperature),
                _ => unreachable!(),
            })
        };
        assert_eq!(load("").unwrap(), (Some(256), Some(0.0)));
        assert_eq!(
            load("max_tokens = 9\ntemperature = 1").unwrap(),
            (Some(9), Some(1.0))
        );
        assert_eq!(
            load("max_tokens = \"none\"\ntemperature = \"none\"").unwrap(),
            (None, None)
        );
        for bad in [
            "temperature = \"off\"",
            "max_tokens = -1",
            "max_tokens = 1.5",
        ] {
            let err = load(bad).unwrap_err().to_string();
            assert!(err.contains("\"none\""), "{err}");
        }
    }

    fn load_eval(videos: &str) -> Result<EvalConfig> {
        let path = std::env::temp_dir().join(format!("streamdiff-{}.toml", uuid::Uuid::new_v4()));
        let text =
            format!("{videos}\n[model]\nname = 'm'\nversion = '1'\n[runner]\ntype = 'stub'\n");
        fs::write(&path, text).unwrap();
        let result = EvalConfig::from_path(&path);
        fs::remove_file(&path).unwrap();
        result
    }

    #[test]
    fn clips_are_named_after_their_files() {
        let cfg = load_eval(
            "[[clips]]\nvideo_uri = 'a/street.v2.mp4'\n[[clips]]\nname = 'gate'\nvideo_uri = 'rtsp://u:pw@cam/1'",
        )
        .unwrap();
        let names: Vec<_> = cfg.clips.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["street.v2", "gate"]);
        // A single video's config is saved as it always was.
        let single = serde_json::to_value(load_eval("video_uri = 'v.mp4'").unwrap()).unwrap();
        assert!(single.get("clips").is_none());
    }

    #[test]
    fn clip_lists_that_cannot_work_are_rejected() {
        for (videos, expected) in [
            ("", "either video_uri or"),
            ("clips = []", "either video_uri or"),
            (
                "video_uri = 'v.mp4'\n[[clips]]\nvideo_uri = 'a.mp4'",
                "either video_uri or",
            ),
            (
                "[[clips]]\nvideo_uri = 'x/cam.mp4'\n[[clips]]\nvideo_uri = 'y/Cam.mp4'",
                "two clips",
            ),
            ("[[clips]]\nvideo_uri = 'rtsp://u:pw@cam'", "needs a name"),
            ("[[clips]]\nvideo_uri = 'a.mp4'\nname = '../a'", "slashes"),
            ("[[clips]]\nvideo_uri = ''", "no video_uri"),
            ("[[clips]]\nvideo_url = 'a.mp4'", "unknown field"),
        ] {
            let err = format!("{:#}", load_eval(videos).unwrap_err());
            assert!(
                err.contains(expected) && !err.contains("pw@"),
                "{videos}: {err}"
            );
        }
    }

    #[test]
    fn a_missing_clip_is_found_before_running() {
        let real = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        let cfg = load_eval(&format!(
            "[[clips]]\nvideo_uri = '{real}'\n[[clips]]\nvideo_uri = 'gone.mp4'"
        ))
        .unwrap();
        assert!(
            cfg.check_clips()
                .unwrap_err()
                .to_string()
                .contains("gone.mp4")
        );
    }

    #[test]
    fn overall_rules_are_checked_like_the_others() {
        let load = |text: &str| {
            let path =
                std::env::temp_dir().join(format!("streamdiff-{}.toml", uuid::Uuid::new_v4()));
            fs::write(&path, text).unwrap();
            let result = GateConfig::from_path(&path);
            fs::remove_file(&path).unwrap();
            result.map_err(|e| format!("{e:#}"))
        };
        assert!(
            load("[overall]\nrecall_min = 0.9")
                .unwrap()
                .overall
                .has_rules()
        );
        assert!(
            !load("[thresholds]\nrecall_min = 0.9")
                .unwrap()
                .overall
                .has_rules()
        );
        let err = load("[overall]\nrecall_min = 90").unwrap_err();
        assert!(
            err.contains("[overall]") && err.contains("between 0 and 1"),
            "{err}"
        );
        // Latency can't be added up over clips.
        assert!(load("[overall]\nlatency_p95_pct_increase = 15.0").is_err());
    }

    #[test]
    fn example_configs_load() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        for name in ["eval", "yolo_eval", "vlm_eval", "custom_eval", "clips_eval"] {
            EvalConfig::from_path(&dir.join(format!("{name}.toml"))).unwrap();
        }
        GateConfig::from_path(&dir.join("gate.toml")).unwrap();
    }

    #[test]
    fn invalid_run_settings_are_rejected() {
        let check = |text: &str, expected: &str| {
            let path =
                std::env::temp_dir().join(format!("streamdiff-{}.toml", uuid::Uuid::new_v4()));
            fs::write(&path, text).unwrap();
            let err = format!("{:#}", EvalConfig::from_path(&path).unwrap_err());
            fs::remove_file(&path).unwrap();
            assert!(err.contains(expected), "{text}: {err}");
        };
        let base = "video_uri = 'v.mp4'\n[model]\nname = 'm'\nversion = '1'\n";
        for (extra, expected) in [
            ("deadline_ms = -5.0\n[runner]\ntype = 'stub'", "deadline_ms"),
            ("window_ms = 0.0\n[runner]\ntype = 'stub'", "window_ms"),
            ("max_frames = 0\n[runner]\ntype = 'stub'", "max_frames"),
            ("target_width = 0\n[runner]\ntype = 'stub'", "target_width"),
            (
                "target_height = 0\n[runner]\ntype = 'stub'",
                "target_height",
            ),
            (
                "[runner]\ntype = 'stub'\nsimulated_latency_ms = -1.0",
                "simulated_latency_ms",
            ),
            (
                "[runner]\ntype = 'onnx_yolo'\nmodel_path = 'm.onnx'\ninput_size = 0",
                "input_size",
            ),
            (
                "[runner]\ntype = 'onnx_yolo'\nmodel_path = 'm.onnx'\nconf_threshold = 25",
                "conf_threshold",
            ),
            (
                "[runner]\ntype = 'onnx_yolo'\nmodel_path = 'm.onnx'\niou_threshold = -0.1",
                "iou_threshold",
            ),
            (
                "[runner]\ntype = 'onnx_yolo'\nmodel_path = 'm.onnx'\ntrack_low_thresh = 0.8\ntrack_high_thresh = 0.5",
                "track_low_thresh",
            ),
            (
                "[runner]\ntype = 'onnx_yolo'\nmodel_path = 'm.onnx'\ntrack_match_iou = 1.5",
                "track_match_iou",
            ),
            (
                "[runner]\ntype = 'openai_vlm'\nendpoint = 'e'\nmodel = 'm'\nprompt = 'p'\nsample_every_n_frames = 0",
                "sample_every_n_frames",
            ),
            (
                "[runner]\ntype = 'openai_vlm'\nendpoint = 'e'\nmodel = 'm'\nprompt = 'p'\njpeg_quality = 101",
                "jpeg_quality",
            ),
            (
                "[runner]\ntype = 'openai_vlm'\nendpoint = 'e'\nmodel = 'm'\nprompt = 'p'\ntimeout_secs = 0",
                "timeout_secs",
            ),
            (
                "[runner]\ntype = 'openai_vlm'\nendpoint = 'e'\nmodel = 'm'\nprompt = 'p'\nmax_tokens = 0",
                "max_tokens",
            ),
            (
                "[runner]\ntype = 'openai_vlm'\nendpoint = 'e'\nmodel = 'm'\nprompt = 'p'\ntemperature = -0.2",
                "temperature",
            ),
            ("[runner]\ntype = 'stdio_jsonl'\ncommand = []", "command"),
            (
                "[runner]\ntype = 'stdio_jsonl'\ncommand = ['cat']\ntimeout_secs = 0",
                "timeout_secs",
            ),
        ] {
            check(&format!("{base}{extra}\n"), expected);
        }
    }
}
