use crate::answers::{
    AnswerReport, Answers, Reply, TEXT_FIELD, ValueRecall, VlmMatch, covers, flatten_json,
    score_answers,
};
use crate::average_precision::AveragePrecision;
use crate::clips::{ClipDiff, compute_set_diff};
use crate::config::{ClockMode, DEFAULT_SCORED_FRAMES_MIN, GateThresholds, OverallThresholds};
use crate::detection_diff::{DetectedBox, DetectionAgreement, FrameDetections, compare_detections};
use crate::hardware::same_hardware;
use crate::labels::{Accuracy, ClassAccuracy, FrameSizes, Labels};
use crate::noise::{self, Noise};
use crate::redact::hide_passwords;
use crate::store::open_read_only;
use crate::tracker::box_iou;
use crate::tracking::TrackAccuracy;
use crate::video::LIVE_VIDEO;
use crate::vlm::extract_structured_json;
use anyhow::{Context, Result, bail};
use duckdb::types::Value as SqlValue;
use duckdb::{Connection, params_from_iter};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Runs whose cached share of prompt tokens differs by more than this can't be timed fairly. That
/// goes for repeats of the same model too.
const MAX_CACHE_SHARE_GAP: f64 = 0.1;

/// Noise never excuses a latency increase of more than this many times the limit.
const MAX_NOISE_EXCUSE: f64 = 2.0;

/// Quality scores need both runs to have processed this share of the frames, unless a rule says
/// otherwise. A model that drops most frames could otherwise score well on the few it kept.
const DEFAULT_COMPARED_FRAMES_MIN: f64 = 0.9;

/// Metrics about a run's output, as opposed to its speed.
const OUTPUT_METRICS: [&str; 9] = [
    "detections_total",
    "vlm_events_total",
    "det_agreement",
    "vlm_event_agreement",
    "det_flicker_rate",
    "unique_tracks",
    "track_frag_rate",
    "mean_track_len_frames",
    "box_iou_jitter",
];
const LABEL_METRICS: [&str; 6] = [
    "recall",
    "precision",
    "map50",
    "map50_95",
    "idf1",
    "id_switches",
];

/// One value per repeated run, latest first.
#[derive(Debug, Clone, Default, Serialize)]
pub struct PerRunLatency {
    pub latency_p50_ms: Vec<f64>,
    pub latency_p95_ms: Vec<f64>,
    pub vlm_ttft_p50_ms: Vec<f64>,
    pub vlm_ttft_p95_ms: Vec<f64>,
    pub vlm_total_p95_ms: Vec<f64>,
}

impl PerRunLatency {
    fn get(&self, metric: &str) -> Option<&[f64]> {
        Some(match metric {
            "latency_p50_ms" => &self.latency_p50_ms,
            "latency_p95_ms" => &self.latency_p95_ms,
            "vlm_ttft_p50_ms" => &self.vlm_ttft_p50_ms,
            "vlm_ttft_p95_ms" => &self.vlm_ttft_p95_ms,
            "vlm_total_p95_ms" => &self.vlm_total_p95_ms,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RunStats {
    /// The latest run. Detections and VLM answers are compared using this one.
    pub run_id: String,
    /// How many repeated runs the latency, drop and error figures cover.
    pub runs: usize,
    pub per_run: PerRunLatency,
    pub model_name: String,
    pub model_version: String,
    pub runtime: String,
    pub clock_mode: String,
    pub deadline_ms: Option<f64>,
    pub video_sha256: String,
    pub hardware_info: String,
    pub frames_total: u64,
    /// Summed over repeated runs.
    pub frames_dropped: u64,
    pub drop_rate: f64,
    pub deadline_miss_rate: f64,
    pub latency_p50_ms: Option<f64>,
    pub latency_p95_ms: Option<f64>,
    pub detections_total: u64,
    pub unique_tracks: u64,
    pub track_frag_rate: Option<f64>,
    pub mean_track_len_frames: Option<f64>,
    pub det_flicker_rate: Option<f64>,
    pub box_iou_jitter: Option<f64>,
    pub vlm_events_total: u64,
    pub vlm_ttft_p50_ms: Option<f64>,
    pub vlm_ttft_p95_ms: Option<f64>,
    pub vlm_total_p95_ms: Option<f64>,
    /// Share of prompt tokens the server took from its cache. `None` if it didn't report them.
    pub vlm_cached_token_share: Option<f64>,
    /// The same for each repeated run that reported them, latest first.
    pub vlm_cached_token_shares: Vec<f64>,
    pub frames_failed: u64,
    /// Frames the runner attempted: not dropped or skipped.
    pub frames_tried: u64,
    /// Failed frames as a share of the frames the runner tried.
    pub error_rate: f64,
    pub first_error: Option<String>,
    /// `None` for files written before runs recorded whether they finished.
    pub complete: Option<bool>,
    /// `None` for files written before this was recorded.
    pub tool_version: Option<String>,
    pub build_profile: Option<String>,
    /// Also `None` when the runner doesn't load a model file itself.
    pub model_sha256: Option<String>,
    #[serde(skip)]
    config: Value,
}

/// A setting that differs between the runs. A value is `None` if it wasn't set or recorded.
#[derive(Debug, Clone, Serialize)]
pub struct SetupChange {
    pub setting: String,
    pub baseline: Option<Value>,
    pub candidate: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricDelta {
    pub name: String,
    /// `None` when that run has no data for this metric.
    pub baseline: Option<f64>,
    pub candidate: Option<f64>,
    pub delta: Option<f64>,
    pub pct_change: Option<f64>,
    /// Only for latency metrics with enough repeated runs on both sides.
    pub noise: Option<Noise>,
    /// Lowest and highest value of the candidate's repeated runs, for quality metrics that vary.
    pub candidate_range: Option<(f64, f64)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WindowDelta {
    pub window_start_ms: f64,
    pub window_end_ms: f64,
    /// `None` when no frame in the window has a latency (all skipped or dropped).
    pub baseline_p95_ms: Option<f64>,
    pub candidate_p95_ms: Option<f64>,
    pub delta_p95_ms: Option<f64>,
    pub baseline_drop_rate: f64,
    pub candidate_drop_rate: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffReport {
    pub warnings: Vec<String>,
    /// At least one recorded run is in both the baseline and the candidate.
    pub shared_runs: bool,
    pub baseline: RunStats,
    pub candidate: RunStats,
    pub setup_changes: Vec<SetupChange>,
    pub detection_agreement: DetectionAgreement,
    /// Class names `detection_agreement` is limited to; empty means all.
    pub det_classes: Vec<String>,
    /// Set by `add_labels`.
    pub accuracy: Option<AccuracyReport>,
    /// Set by `add_answers`.
    pub answers: Option<AnswerReport>,
    pub vlm_match: VlmMatch,
    pub vlm_event_agreement: Option<f64>,
    pub vlm_aligned_events: u64,
    pub vlm_field_agreement: Vec<FieldAgreement>,
    pub deltas: Vec<MetricDelta>,
    pub worst_windows: Vec<WindowDelta>,
    /// Frames that one run gave its model and the other skipped or never read.
    pub frames_mismatched: u64,
    /// Share of the frames due for processing that both runs processed, rather than dropped or
    /// failed on. `None` if no frames were due.
    pub compared_share: Option<f64>,
    /// The same comparison for each earlier repeat, if there are any. Everything above is about the
    /// latest one, except for `deltas` and latency, drop and error figures, which cover them all.
    #[serde(skip)]
    pub other_repeats: Vec<DiffReport>,
}

/// Both runs scored against labels, on the labeled frames that both processed.
#[derive(Debug, Clone, Serialize)]
pub struct AccuracyReport {
    pub frames_labeled: u64,
    pub frames_scored: u64,
    /// Like `DiffReport::compared_share`, for labeled frames only.
    pub compared_share: Option<f64>,
    pub baseline: Accuracy,
    pub candidate: Accuracy,
}

/// Agreement on one JSON field across all aligned VLM events, e.g. `zone.id`.
#[derive(Debug, Clone, Serialize)]
pub struct FieldAgreement {
    pub field: String,
    pub agreement: f64,
    pub compared: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GateCheck {
    pub rule: String,
    pub limit: f64,
    /// `None` when the runs have no data for this rule, which fails the check.
    pub actual: Option<f64>,
    /// The baseline's own score, for rules where `actual` is the candidate's score.
    pub baseline: Option<f64>,
    pub passed: bool,
    /// Not in the rules file, but checked anyway.
    pub built_in: bool,
    /// Over the limit, but the runs vary too much to call it a real change. It still fails if
    /// it's far over.
    pub within_noise: bool,
    /// Passed without data, because this clip of a set has nothing in it for the rule to judge.
    pub nothing_to_check: bool,
    /// For rules that judge classes or answer values one by one, which one `actual` is about.
    pub worst: Option<String>,
    /// Classes or answer values that were left out because there's too little of them.
    pub too_few: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GateResult {
    pub passed: bool,
    /// Whether any rule judges the results themselves, rather than only speed, drops and errors.
    pub quality_checked: bool,
    pub checks: Vec<GateCheck>,
}

/// Compares the latest runs of a single video. Use `compute_set_diff` for files that may hold a set
/// of clips.
///
/// `vlm_match` says which VLM answers count as the same. `det_classes` limits detection agreement to
/// those class names; empty means all classes.
pub fn compute_diff(
    baseline_db: &Path,
    candidate_db: &Path,
    window_ms: f64,
    vlm_match: &VlmMatch,
    det_classes: &[String],
) -> Result<DiffReport> {
    let mut set = compute_set_diff(baseline_db, candidate_db, window_ms, vlm_match, det_classes)?;
    match set.clips.pop() {
        Some(ClipDiff { clip: None, diff }) => Ok(diff),
        _ => bail!("the runs have a set of clips, not a single video"),
    }
}

/// Compares two sets of repeated runs of one video, given their ids, latest first.
///
/// Repeats are compared in pairs. If one side has fewer, its runs are used more than once.
pub(crate) fn diff_runs(
    base_conn: &Connection,
    cand_conn: &Connection,
    base_runs: &[String],
    cand_runs: &[String],
    window_ms: f64,
    vlm_match: &VlmMatch,
    det_classes: &[String],
) -> Result<DiffReport> {
    let compare = |base: &[String], cand: &[String]| {
        diff_latest(
            base_conn,
            cand_conn,
            base,
            cand,
            window_ms,
            vlm_match,
            det_classes,
        )
    };
    let mut report = compare(base_runs, cand_runs)?;
    for i in 1..base_runs.len().max(cand_runs.len()) {
        let run = |runs: &[String]| vec![runs[i % runs.len()].clone()];
        report
            .other_repeats
            .push(compare(&run(base_runs), &run(cand_runs))?);
    }
    if report.frames_mismatched == 0 && report.other_repeats.iter().any(|r| r.frames_mismatched > 0)
    {
        report
            .warnings
            .push("in an earlier repeat, the runs covered different frames".to_string());
    }
    report.average_repeats(&OUTPUT_METRICS);
    Ok(report)
}

/// Latency, drops and errors cover all the runs. The rest only covers the latest of each.
fn diff_latest(
    base_conn: &Connection,
    cand_conn: &Connection,
    base_runs: &[String],
    cand_runs: &[String],
    window_ms: f64,
    vlm_match: &VlmMatch,
    det_classes: &[String],
) -> Result<DiffReport> {
    let baseline = load_group_stats(base_conn, base_runs)?;
    let candidate = load_group_stats(cand_conn, cand_runs)?;

    let mut warnings = Vec::new();
    let shared_runs = base_runs.iter().any(|id| cand_runs.contains(id));
    if shared_runs {
        warnings.push(
            "the baseline and candidate include the same run, so they aren't separate recordings; check the file paths"
                .to_string(),
        );
    }
    if baseline.video_sha256 == LIVE_VIDEO && candidate.video_sha256 == LIVE_VIDEO {
        warnings.push(
            "both runs watched a live stream, so they saw different footage; save the stream to a file and run both on that"
                .to_string(),
        );
    } else if !same_video(&baseline, &candidate) {
        warnings.push(format!(
            "video mismatch: baseline={} candidate={}",
            short_hash(&baseline.video_sha256),
            short_hash(&candidate.video_sha256)
        ));
    }
    if baseline.clock_mode != candidate.clock_mode {
        warnings.push(format!(
            "clock_mode mismatch: baseline={} candidate={}",
            baseline.clock_mode, candidate.clock_mode
        ));
    }
    if baseline.deadline_ms != candidate.deadline_ms {
        let show = |ms: Option<f64>| ms.map_or("unknown".to_string(), |ms| ms.to_string());
        warnings.push(format!(
            "deadline_ms mismatch: baseline={} candidate={}, so deadline misses and drops aren't comparable",
            show(baseline.deadline_ms),
            show(candidate.deadline_ms)
        ));
    }
    if !same_hardware(&baseline.hardware_info, &candidate.hardware_info) {
        warnings.push(format!(
            "hardware mismatch: baseline={} candidate={}",
            baseline.hardware_info, candidate.hardware_info
        ));
    }
    if baseline.runtime != candidate.runtime {
        warnings.push(format!(
            "runtime mismatch: baseline={} candidate={}, so latency differences may not come from the model",
            baseline.runtime, candidate.runtime
        ));
    }

    if let (Some(b), Some(c)) = (&baseline.build_profile, &candidate.build_profile)
        && b != c
    {
        warnings.push(format!(
            "build mismatch: baseline={b} candidate={c}, so latency isn't comparable; use release builds for both"
        ));
    }
    if let (Some(b), Some(c)) = (&baseline.tool_version, &candidate.tool_version)
        && b != c
    {
        warnings.push(format!(
            "different versions of streamdiff recorded these runs: baseline={b} candidate={c}"
        ));
    }
    if relabeled_model(&baseline, &candidate) == Some(true) {
        warnings.push(
            "the runs are labeled as different models but used the same model file; check model_path"
                .to_string(),
        );
    }

    for (side, run) in [("baseline", &baseline), ("candidate", &candidate)] {
        if run.complete == Some(false) {
            warnings.push(format!(
                "the {side} run didn't finish, so it only covers part of the video"
            ));
        }
        if let Some(err) = &run.first_error {
            warnings.push(format!(
                "failed frames in the {side} run: {} ({:.1}%), first error: {err}",
                run.frames_failed,
                run.error_rate * 100.0
            ));
        }
    }
    if let Some(gap) = cache_gap(&baseline, &candidate) {
        let (b, c) = (cache_range(&baseline), cache_range(&candidate));
        let percent = format!(
            "baseline={} candidate={}",
            fmt_percent_range(b),
            fmt_percent_range(c)
        );
        if gap > MAX_CACHE_SHARE_GAP {
            warnings.push(format!(
                "the VLM server reused different amounts of cached prompt ({percent}), so latency isn't comparable; restart it before each run, including repeats, or set avoid_prompt_cache"
            ));
        } else if b.0.min(c.0) > 0.5 {
            warnings.push(format!(
                "the VLM server reused most of the prompt from its cache in both runs ({percent}), so latency is lower than it would be on new frames"
            ));
        }
    }

    let base_use = load_frame_use(base_conn, &baseline.run_id)?;
    let cand_use = load_frame_use(cand_conn, &candidate.run_id)?;
    let frames_mismatched = count_mismatched_frames(&base_use, &cand_use);
    if frames_mismatched > 0 {
        warnings.push(format!(
            "the runs covered different frames: {frames_mismatched} frames were used by one run and not the other; check max_frames, warmup_frames and frame sampling"
        ));
    }

    let vlm = compute_vlm_agreement(
        base_conn,
        &baseline.run_id,
        cand_conn,
        &candidate.run_id,
        vlm_match,
        |idx| processed(&base_use, idx) && processed(&cand_use, idx),
    )?;
    for (option, path) in vlm_match
        .tolerances
        .iter()
        .map(|(path, _)| ("--vlm-tolerance", path))
        .chain(
            vlm_match
                .any_order
                .iter()
                .map(|path| ("--vlm-any-order", path)),
        )
    {
        if !vlm.fields.iter().any(|f| covers(path, &f.field)) {
            warnings.push(format!(
                "no compared VLM answer has the field '{path}', so {option} did nothing"
            ));
        }
    }
    if vlm.aligned < baseline.vlm_events_total.max(candidate.vlm_events_total) {
        warnings.push(format!(
            "only {} VLM events line up by frame (baseline={} candidate={}); frames that both runs processed but only one answered count as disagreements, and other frames are left out",
            vlm.aligned, baseline.vlm_events_total, candidate.vlm_events_total
        ));
    }

    let mut base_dets = load_frame_detections(base_conn, &baseline.run_id)?;
    let mut cand_dets = load_frame_detections(cand_conn, &candidate.run_id)?;
    if baseline.detections_total > 0 || candidate.detections_total > 0 {
        let base_size = FrameSize::load(base_conn, &baseline.run_id)?;
        let cand_size = FrameSize::load(cand_conn, &candidate.run_id)?;
        if base_size != cand_size {
            // Compare in original video pixels, since the models saw frames of different sizes.
            match (base_size.to_source(), cand_size.to_source()) {
                (Some(b), Some(c)) => {
                    scale_boxes(&mut base_dets, b);
                    scale_boxes(&mut cand_dets, c);
                }
                _ => warnings.push(
                    "the runs may have used different frame sizes, and an older file doesn't say; det_agreement may be too low, so record it again with this version"
                        .to_string(),
                ),
            }
        }
        let compared = base_dets
            .keys()
            .filter(|k| cand_dets.contains_key(k))
            .count();
        if compared < base_dets.len().max(cand_dets.len()) {
            warnings.push(format!(
                "only {compared} frames were processed by both runs (baseline={} candidate={}); det_agreement covers just those",
                base_dets.len(),
                cand_dets.len()
            ));
        }
        let base_classes = class_names(&base_dets);
        let cand_classes = class_names(&cand_dets);
        if !base_classes.is_empty()
            && !cand_classes.is_empty()
            && base_classes.is_disjoint(&cand_classes)
        {
            warnings.push(
                "the runs have no class names in common, so no detections can match; check labels_path"
                    .to_string(),
            );
        }
        for class in det_classes {
            if !base_classes.contains(class.as_str()) && !cand_classes.contains(class.as_str()) {
                warnings.push(format!("neither run detected class '{class}'"));
            }
        }
    }
    if !det_classes.is_empty() {
        // Keep emptied frames: both runs still processed them.
        for frame in base_dets.values_mut().chain(cand_dets.values_mut()) {
            frame.boxes.retain(|b| det_classes.contains(&b.class_name));
        }
    }
    let detection_agreement = compare_detections(&base_dets, &cand_dets);

    let mut deltas = Vec::new();
    for (name, base, cand) in [
        (
            "latency_p50_ms",
            baseline.latency_p50_ms,
            candidate.latency_p50_ms,
        ),
        (
            "latency_p95_ms",
            baseline.latency_p95_ms,
            candidate.latency_p95_ms,
        ),
    ] {
        match (base, cand) {
            (Some(b), Some(c)) => deltas.push(metric_delta(name, b, c)),
            _ => warnings.push(format!("{name} is missing: a run has no timed frames")),
        }
    }
    deltas.extend([
        metric_delta("drop_rate", baseline.drop_rate, candidate.drop_rate),
        metric_delta(
            "deadline_miss_rate",
            baseline.deadline_miss_rate,
            candidate.deadline_miss_rate,
        ),
        metric_delta(
            "detections_total",
            baseline.detections_total as f64,
            candidate.detections_total as f64,
        ),
        metric_delta(
            "vlm_events_total",
            baseline.vlm_events_total as f64,
            candidate.vlm_events_total as f64,
        ),
    ]);

    if baseline.frames_failed > 0 || candidate.frames_failed > 0 {
        deltas.push(metric_delta(
            "error_rate",
            baseline.error_rate,
            candidate.error_rate,
        ));
    }

    if baseline.detections_total > 0 || candidate.detections_total > 0 {
        if let Some(agree) = detection_agreement.agreement {
            deltas.push(metric_delta("det_agreement", 1.0, agree));
        }
        deltas.push(metric_delta(
            "det_flicker_rate",
            baseline.det_flicker_rate,
            candidate.det_flicker_rate,
        ));
        if baseline.unique_tracks > 0 || candidate.unique_tracks > 0 {
            deltas.push(metric_delta(
                "unique_tracks",
                baseline.unique_tracks as f64,
                candidate.unique_tracks as f64,
            ));
            deltas.push(metric_delta(
                "track_frag_rate",
                baseline.track_frag_rate,
                candidate.track_frag_rate,
            ));
            deltas.push(metric_delta(
                "mean_track_len_frames",
                baseline.mean_track_len_frames,
                candidate.mean_track_len_frames,
            ));
            deltas.push(metric_delta(
                "box_iou_jitter",
                baseline.box_iou_jitter,
                candidate.box_iou_jitter,
            ));
        }
    }

    if baseline.vlm_events_total > 0 || candidate.vlm_events_total > 0 {
        deltas.push(metric_delta(
            "vlm_ttft_p50_ms",
            baseline.vlm_ttft_p50_ms,
            candidate.vlm_ttft_p50_ms,
        ));
        deltas.push(metric_delta(
            "vlm_ttft_p95_ms",
            baseline.vlm_ttft_p95_ms,
            candidate.vlm_ttft_p95_ms,
        ));
        deltas.push(metric_delta(
            "vlm_total_p95_ms",
            baseline.vlm_total_p95_ms,
            candidate.vlm_total_p95_ms,
        ));
        if let Some(agree) = vlm.agreement {
            deltas.push(metric_delta("vlm_event_agreement", 1.0, agree));
        }
    }

    for d in &mut deltas {
        if let (Some(b), Some(c)) = (
            baseline.per_run.get(&d.name),
            candidate.per_run.get(&d.name),
        ) {
            d.noise = noise::compare(b, c);
        }
    }

    let base_win = load_window_stats(base_conn, base_runs, window_ms)?;
    let cand_win = load_window_stats(cand_conn, cand_runs, window_ms)?;
    let mut keys: Vec<i64> = base_win.keys().chain(cand_win.keys()).copied().collect();
    keys.sort();
    keys.dedup();

    let mut worst_windows = Vec::new();
    for k in keys {
        let (b_p95, b_drop) = base_win.get(&k).copied().unwrap_or((None, 0.0));
        let (c_p95, c_drop) = cand_win.get(&k).copied().unwrap_or((None, 0.0));
        if b_p95.is_none() && c_p95.is_none() {
            continue;
        }
        worst_windows.push(WindowDelta {
            window_start_ms: k as f64 * window_ms,
            window_end_ms: (k as f64 + 1.0) * window_ms,
            baseline_p95_ms: b_p95,
            candidate_p95_ms: c_p95,
            delta_p95_ms: b_p95.zip(c_p95).map(|(b, c)| c - b),
            baseline_drop_rate: b_drop,
            candidate_drop_rate: c_drop,
        });
    }
    // A window where only the candidate has no latency (e.g. it dropped every frame) ranks worst.
    let badness = |w: &WindowDelta| match (w.delta_p95_ms, w.candidate_p95_ms) {
        (Some(delta), _) => delta,
        (None, None) => f64::INFINITY,
        (None, Some(_)) => f64::NEG_INFINITY,
    };
    worst_windows.sort_by(|a, b| badness(b).total_cmp(&badness(a)));
    worst_windows.truncate(10);

    Ok(DiffReport {
        warnings,
        shared_runs,
        setup_changes: setup_changes(&baseline, &candidate),
        baseline,
        candidate,
        detection_agreement,
        det_classes: det_classes.to_vec(),
        accuracy: None,
        answers: None,
        vlm_match: vlm_match.clone(),
        vlm_event_agreement: vlm.agreement,
        vlm_aligned_events: vlm.aligned,
        vlm_field_agreement: vlm.fields,
        deltas,
        worst_windows,
        frames_mismatched,
        compared_share: compared_share(&base_use, &cand_use, |_| true),
        other_repeats: Vec::new(),
    })
}

/// Lowest and highest share of the prompt that was cached in any of the repeated runs.
fn cache_range(run: &RunStats) -> (f64, f64) {
    let shares = || run.vlm_cached_token_shares.iter().copied();
    (
        shares().fold(f64::INFINITY, f64::min),
        shares().fold(f64::NEG_INFINITY, f64::max),
    )
}

/// The biggest difference in cache use between any two runs, since a run that was mostly cached can't
/// be averaged or compared with one that wasn't. `None` if either side didn't report its cache use.
fn cache_gap(a: &RunStats, b: &RunStats) -> Option<f64> {
    if a.vlm_cached_token_shares.is_empty() || b.vlm_cached_token_shares.is_empty() {
        return None;
    }
    let (a, b) = (cache_range(a), cache_range(b));
    Some(a.1.max(b.1) - a.0.min(b.0))
}

fn fmt_percent_range((low, high): (f64, f64)) -> String {
    let [low, high] = [low, high].map(|v| format!("{:.0}%", v * 100.0));
    if low == high {
        low
    } else {
        format!("{low} to {high}")
    }
}

/// Two recordings of a live stream never see the same footage, even from the same camera.
fn same_video(a: &RunStats, b: &RunStats) -> bool {
    a.video_sha256 == b.video_sha256 && a.video_sha256 != LIVE_VIDEO
}

/// Whether runs labeled as different models used the same model file. `None` if they have the same
/// label, or a file wasn't recorded.
fn relabeled_model(a: &RunStats, b: &RunStats) -> Option<bool> {
    let same_label = (&a.model_name, &a.model_version) == (&b.model_name, &b.model_version);
    let files = a.model_sha256.as_ref().zip(b.model_sha256.as_ref());
    files.filter(|_| !same_label).map(|(a, b)| a == b)
}

/// Settings that differ and decide which low-scoring detections are saved, with both values. `None`
/// if either runner doesn't have them.
fn cutoff_changes(a: &RunStats, b: &RunStats) -> Option<Vec<(&'static str, Value, Value)>> {
    let (a, b) = (&a.config["runner"], &b.config["runner"]);
    if a["conf_threshold"].is_null() || b["conf_threshold"].is_null() {
        return None;
    }
    let mut names = vec!["conf_threshold", "enable_tracking"];
    // The tracker's own limits only matter if both runs use it.
    if a["enable_tracking"] == true && b["enable_tracking"] == true {
        names.extend(["track_high_thresh", "track_low_thresh"]);
    }
    names.retain(|name| a[*name] != b[*name]);
    Some(
        names
            .into_iter()
            .map(|name| (name, a[name].clone(), b[name].clone()))
            .collect(),
    )
}

fn setup_changes(baseline: &RunStats, candidate: &RunStats) -> Vec<SetupChange> {
    let text = |v: &Option<String>| v.clone().map(Value::String);
    let mut pairs = vec![
        (
            "streamdiff".to_string(),
            text(&baseline.tool_version),
            text(&candidate.tool_version),
        ),
        (
            "build".to_string(),
            text(&baseline.build_profile),
            text(&candidate.build_profile),
        ),
        (
            "model_file".to_string(),
            text(&baseline.model_sha256),
            text(&candidate.model_sha256),
        ),
    ];
    // Reports show these elsewhere: videos and clips have checks, and the model is in the heading.
    let shown = ["video_uri", "clips", "model.name", "model.version"].map(str::to_string);
    let settings = |run: &RunStats| {
        let mut out = BTreeMap::new();
        flatten_json(String::new(), run.config.clone(), &shown, &mut out);
        out.retain(|_, v| !v.is_null());
        out.values_mut().for_each(hide_passwords_in);
        out
    };
    let (mut base, mut cand) = (settings(baseline), settings(candidate));
    let names: BTreeSet<String> = base.keys().chain(cand.keys()).cloned().collect();
    pairs.extend(names.into_iter().map(|name| {
        let (b, c) = (base.remove(&name), cand.remove(&name));
        (name, b, c)
    }));
    pairs
        .into_iter()
        .filter(|(_, b, c)| b != c)
        .map(|(setting, baseline, candidate)| SetupChange {
            setting,
            baseline,
            candidate,
        })
        .collect()
}

fn hide_passwords_in(value: &mut Value) {
    match value {
        Value::String(s) => *s = hide_passwords(s),
        Value::Array(items) => items.iter_mut().for_each(hide_passwords_in),
        _ => {}
    }
}

impl DiffReport {
    /// This comparison and those of the earlier repeats.
    pub fn repeats(&self) -> impl Iterator<Item = &DiffReport> {
        std::iter::once(self).chain(&self.other_repeats)
    }

    /// Averages a score over the repeats. `None` if any of them doesn't have it, since an average of
    /// the rest would hide that.
    fn mean_over_repeats(&self, value: impl Fn(&DiffReport) -> Option<f64>) -> Option<f64> {
        mean(&self.repeats().map(value).collect::<Option<Vec<f64>>>()?)
    }

    /// Like `AnswerReport::values`, but averaged over the repeats.
    pub(crate) fn average_values(&self) -> Vec<ValueRecall> {
        let mut out: Vec<(ValueRecall, f64)> = Vec::new();
        for v in self
            .repeats()
            .filter_map(|r| r.answers.as_ref())
            .flat_map(|a| &a.values)
        {
            match out
                .iter_mut()
                .find(|(o, _)| o.field == v.field && o.value == v.value)
            {
                Some((sum, n)) => {
                    sum.baseline += v.baseline;
                    sum.candidate += v.candidate;
                    sum.frames = sum.frames.max(v.frames);
                    *n += 1.0;
                }
                None => out.push((v.clone(), 1.0)),
            }
        }
        let average = |(v, n): (ValueRecall, f64)| ValueRecall {
            baseline: v.baseline / n,
            candidate: v.candidate / n,
            ..v
        };
        out.into_iter().map(average).collect()
    }

    /// The smallest value of any repeat, ignoring those without one.
    fn min_over_repeats(&self, value: impl Fn(&DiffReport) -> Option<f64>) -> Option<f64> {
        self.repeats().filter_map(value).reduce(f64::min)
    }

    /// Replaces the latest repeat's values of these metrics with averages.
    fn average_repeats(&mut self, metrics: &[&str]) {
        if self.other_repeats.is_empty() {
            return;
        }
        for i in 0..self.deltas.len() {
            let name = self.deltas[i].name.clone();
            if !metrics.contains(&name.as_str()) {
                continue;
            }
            let each = |value: fn(&MetricDelta) -> Option<f64>| -> Option<Vec<f64>> {
                self.repeats()
                    .map(|r| r.deltas.iter().find(|d| d.name == name).and_then(value))
                    .collect()
            };
            let (baseline, candidate) = (each(|d| d.baseline), each(|d| d.candidate));
            let range = candidate.as_ref().map(|all| {
                all.iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                        (lo.min(*v), hi.max(*v))
                    })
            });
            self.deltas[i] = MetricDelta {
                candidate_range: range.filter(|(lo, hi)| lo < hi),
                ..metric_delta(
                    &name,
                    baseline.and_then(|v| mean(&v)),
                    candidate.and_then(|v| mean(&v)),
                )
            };
        }
    }

    /// Scores both runs against `labels`. Uses the same files and class filter as the diff.
    pub fn add_labels(
        &mut self,
        baseline_db: &Path,
        candidate_db: &Path,
        labels: &Labels,
    ) -> Result<()> {
        for repeat in &mut self.other_repeats {
            repeat.add_labels(baseline_db, candidate_db, labels)?;
        }
        let mut labels = labels.clone();
        if !self.det_classes.is_empty() {
            labels.classes.retain(|c| self.det_classes.contains(c));
        }

        let base_conn = open_read_only(baseline_db)?;
        let cand_conn = open_read_only(candidate_db)?;
        let base_sizes = FrameSize::load(&base_conn, &self.baseline.run_id)?.for_labels()?;
        let cand_sizes = FrameSize::load(&cand_conn, &self.candidate.run_id)?.for_labels()?;
        let mut base_dets = load_frame_detections(&base_conn, &self.baseline.run_id)?;
        let mut cand_dets = load_frame_detections(&cand_conn, &self.candidate.run_id)?;
        // Score both runs on the same frames.
        base_dets.retain(|idx, _| cand_dets.contains_key(idx));
        cand_dets.retain(|idx, _| base_dets.contains_key(idx));

        let compared_share = compared_share(
            &load_frame_use(&base_conn, &self.baseline.run_id)?,
            &load_frame_use(&cand_conn, &self.candidate.run_id)?,
            |idx| labels.frames.contains_key(&idx),
        );
        let frames_labeled = labels.frames.len() as u64;
        let baseline = labels.score(&base_dets, base_sizes);
        let candidate = labels.score(&cand_dets, cand_sizes);
        let frames_scored = baseline.matches.frames_compared;
        if frames_scored == 0 {
            self.warnings.push(
                "no labeled frames were processed by both runs, so there's no recall or precision; check --labels-start"
                    .to_string(),
            );
        }
        let detected: BTreeSet<&str> = class_names(&base_dets)
            .union(&class_names(&cand_dets))
            .copied()
            .collect();
        for c in &baseline.classes {
            if c.labeled > 0 && !detected.contains(c.class_name.as_str()) {
                self.warnings.push(format!(
                    "neither run found any '{0}', which the labels have; if the model calls it something else, pass --label-class {0}=NAME",
                    c.class_name
                ));
            }
        }

        for (name, base, cand) in [
            ("recall", baseline.recall, candidate.recall),
            ("precision", baseline.precision, candidate.precision),
        ] {
            if let (Some(b), Some(c)) = (base, cand) {
                self.deltas.push(metric_delta(name, b, c));
            }
        }
        let (base, cand) = (&baseline.average_precision, &candidate.average_precision);
        if base.is_some() || cand.is_some() {
            let each = |value: fn(&AveragePrecision) -> f64| {
                (base.as_ref().map(value), cand.as_ref().map(value))
            };
            for (name, (b, c)) in [
                ("map50", each(|a| a.map50)),
                ("map50_95", each(|a| a.map50_95)),
            ] {
                self.deltas.push(metric_delta(name, b, c));
            }
            for (name, b, c) in cutoff_changes(&self.baseline, &self.candidate).unwrap_or_default()
            {
                self.warnings.push(format!(
                    "{name} mismatch: baseline={b} candidate={c}, so map50 and map50_95 aren't comparable; it decides which weak detections are saved"
                ));
            }
        }
        let (base, cand) = (&baseline.tracking, &candidate.tracking);
        if base.is_some() || cand.is_some() {
            let each = |value: fn(&TrackAccuracy) -> f64| {
                (base.as_ref().map(value), cand.as_ref().map(value))
            };
            for (name, (b, c)) in [
                ("idf1", each(|t| t.idf1)),
                ("id_switches", each(|t| t.id_switches as f64)),
            ] {
                self.deltas.push(metric_delta(name, b, c));
            }
        }
        self.accuracy = Some(AccuracyReport {
            frames_labeled,
            frames_scored,
            compared_share,
            baseline,
            candidate,
        });
        self.average_repeats(&LABEL_METRICS);
        Ok(())
    }

    /// Scores both runs against the right `answers`, matching values the way the diff does.
    pub fn add_answers(
        &mut self,
        baseline_db: &Path,
        candidate_db: &Path,
        answers: &Answers,
    ) -> Result<()> {
        for repeat in &mut self.other_repeats {
            repeat.add_answers(baseline_db, candidate_db, answers)?;
        }
        let base_conn = open_read_only(baseline_db)?;
        let cand_conn = open_read_only(candidate_db)?;
        let base_use = load_frame_use(&base_conn, &self.baseline.run_id)?;
        let cand_use = load_frame_use(&cand_conn, &self.candidate.run_id)?;
        let report = AnswerReport {
            frames_with_answers: answers.frames.len() as u64,
            compared_share: compared_share(&base_use, &cand_use, |idx| {
                answers.frames.contains_key(&idx)
            }),
            ..score_answers(
                answers
                    .frames
                    .iter()
                    .map(|(idx, answer)| (*idx, answer))
                    .filter(|(idx, _)| processed(&base_use, *idx) && processed(&cand_use, *idx)),
                &load_vlm_replies(&base_conn, &self.baseline.run_id)?,
                &load_vlm_replies(&cand_conn, &self.candidate.run_id)?,
                &self.vlm_match,
            )
        };
        if report.frames_scored == 0 {
            self.warnings.push(
                "no frames with an expected answer were processed by both runs, so there's no answer_accuracy; check frame_idx (the first frame is 0) and sample_every_n_frames"
                    .to_string(),
            );
        }
        if let (Some(b), Some(c)) = (report.baseline, report.candidate) {
            self.deltas.push(metric_delta("answer_accuracy", b, c));
        }
        self.answers = Some(report);
        self.average_repeats(&["answer_accuracy"]);
        Ok(())
    }
}

/// What a run file says about the size of the frames its detections refer to.
#[derive(PartialEq)]
enum FrameSize {
    Known(FrameSizes),
    /// An older file whose frames weren't resized, so boxes are in original video pixels.
    Original,
    /// An older file whose frames were resized to these targets, from an unknown size.
    Resized(Value, Value),
}

impl FrameSize {
    fn load(conn: &Connection, run_id: &str) -> Result<Self> {
        if has_column(conn, "runs", "frame_width")? {
            let sizes: [Option<u32>; 4] = conn.query_row(
                "SELECT source_width, source_height, frame_width, frame_height
                 FROM runs WHERE run_id = ?1",
                [run_id],
                |r| Ok([r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?]),
            )?;
            if let [Some(sw), Some(sh), Some(fw), Some(fh)] = sizes {
                return Ok(Self::Known(FrameSizes {
                    source: (sw as f32, sh as f32),
                    frame: (fw as f32, fh as f32),
                }));
            }
        }
        let config: String = conn.query_row(
            "SELECT config_json FROM runs WHERE run_id = ?1",
            [run_id],
            |r| r.get(0),
        )?;
        let mut config: Value =
            serde_json::from_str(&config).context("invalid config_json in run file")?;
        let (width, height) = (
            config["target_width"].take(),
            config["target_height"].take(),
        );
        Ok(if width.is_null() && height.is_null() {
            Self::Original
        } else {
            Self::Resized(width, height)
        })
    }

    /// Factors that turn box coordinates into original video pixels, if that's known.
    fn to_source(&self) -> Option<(f32, f32)> {
        match self {
            Self::Known(s) => Some((s.source.0 / s.frame.0, s.source.1 / s.frame.1)),
            Self::Original => Some((1.0, 1.0)),
            Self::Resized(..) => None,
        }
    }

    /// For lining up labels; `None` means boxes are already in original video pixels.
    fn for_labels(self) -> Result<Option<FrameSizes>> {
        match self {
            Self::Known(sizes) => Ok(Some(sizes)),
            Self::Original => Ok(None),
            Self::Resized(..) => bail!(
                "this run resized its frames but doesn't say what the original size was, so labels can't be lined up; record it again with this version"
            ),
        }
    }
}

fn scale_boxes(frames: &mut BTreeMap<i64, FrameDetections>, (sx, sy): (f32, f32)) {
    for b in frames.values_mut().flat_map(|f| &mut f.boxes) {
        let [x1, y1, x2, y2] = b.xyxy;
        b.xyxy = [x1 * sx, y1 * sy, x2 * sx, y2 * sy];
    }
}

/// Both sides' score on one class or answer value, averaged over repeated runs.
struct PartScore {
    /// Includes how much there is of it.
    name: String,
    count: u64,
    baseline: Option<f64>,
    candidate: Option<f64>,
    decrease: Option<f64>,
}

#[derive(Default)]
struct PartRepeats {
    count: u64,
    /// Baseline and candidate, for each repeat.
    scores: Vec<[Option<f64>; 2]>,
}

impl PartRepeats {
    fn average(self, name: String) -> PartScore {
        let [baseline, candidate] = [0, 1].map(|i| {
            self.scores
                .iter()
                .filter_map(|s| s[i])
                .collect::<Vec<f64>>()
        });
        // No precision means no detections, so none were wrong. That way, a class that only the
        // candidate invents counts as a decrease.
        let decreases: Vec<f64> = self
            .scores
            .iter()
            .map(|[b, c]| b.unwrap_or(1.0) - c.unwrap_or(1.0))
            .collect();
        let has_data = self.scores.iter().flatten().any(Option::is_some);
        PartScore {
            name,
            count: self.count,
            baseline: mean(&baseline),
            candidate: mean(&candidate),
            decrease: mean(&decreases).filter(|_| has_data),
        }
    }
}

/// `count` says how much of a class a run has, and `unit` what that number is.
fn class_scores(
    report: &DiffReport,
    value: fn(&ClassAccuracy) -> Option<f64>,
    count: fn(&ClassAccuracy) -> u64,
    unit: &str,
) -> Vec<PartScore> {
    let mut parts: BTreeMap<&str, PartRepeats> = BTreeMap::new();
    for accuracy in report.repeats().filter_map(|r| r.accuracy.as_ref()) {
        let mut scores: BTreeMap<&str, [Option<f64>; 2]> = BTreeMap::new();
        for (i, run) in [&accuracy.baseline, &accuracy.candidate]
            .into_iter()
            .enumerate()
        {
            for c in &run.classes {
                scores.entry(&c.class_name).or_default()[i] = value(c);
                let part = parts.entry(&c.class_name).or_default();
                part.count = part.count.max(count(c));
            }
        }
        for (name, pair) in scores {
            parts.entry(name).or_default().scores.push(pair);
        }
    }
    parts
        .into_iter()
        .map(|(name, part)| {
            let name = format!("{name}, {} {unit}", part.count);
            part.average(name)
        })
        .collect()
}

fn value_scores(report: &DiffReport) -> Vec<PartScore> {
    let mut parts: BTreeMap<(&str, String), PartRepeats> = BTreeMap::new();
    for v in report
        .repeats()
        .filter_map(|r| r.answers.as_ref())
        .flat_map(|a| &a.values)
    {
        let part = parts.entry((&v.field, v.value.to_string())).or_default();
        part.count = part.count.max(v.frames);
        part.scores.push([Some(v.baseline), Some(v.candidate)]);
    }
    parts
        .into_iter()
        .map(|((field, value), part)| {
            let name = format!("{field} = {value}, {} frames", part.count);
            part.average(name)
        })
        .collect()
}

/// `None` if there are no values. Exact if they're all the same, so a perfect score stays 1.
fn mean(values: &[f64]) -> Option<f64> {
    let first = *values.first()?;
    if values.iter().all(|v| *v == first) {
        return Some(first);
    }
    Some(values.iter().sum::<f64>() / values.len() as f64)
}

pub(crate) fn yes_no_check(rule: &str, passed: bool) -> GateCheck {
    GateCheck {
        rule: rule.to_string(),
        limit: 1.0,
        actual: Some(if passed { 1.0 } else { 0.0 }),
        baseline: None,
        passed,
        built_in: true,
        within_noise: false,
        nothing_to_check: false,
        worst: None,
        too_few: Vec::new(),
    }
}

/// Fails closed: a rule whose metric is missing fails, and so does a gate with no rules.
pub fn evaluate_gate(report: &DiffReport, thresholds: &GateThresholds) -> GateResult {
    evaluate_clip(report, thresholds, &OverallThresholds::default())
}

/// Like `evaluate_gate`, for a clip that `overall` rules use too. Those are judged elsewhere, but the
/// clip still has to be usable for them, e.g. with enough frames that both runs processed.
pub(crate) fn evaluate_clip(
    report: &DiffReport,
    thresholds: &GateThresholds,
    overall: &OverallThresholds,
) -> GateResult {
    let base = &report.baseline;
    let cand = &report.candidate;

    let at_most = |rule: &str, limit: Option<f64>, actual: Option<f64>| {
        limit.map(|limit| GateCheck {
            rule: rule.to_string(),
            limit,
            actual,
            baseline: None,
            built_in: false,
            passed: actual.is_some_and(|a| a <= limit),
            within_noise: false,
            nothing_to_check: false,
            worst: None,
            too_few: Vec::new(),
        })
    };

    let at_least = |rule: &str, limit: Option<f64>, actual: Option<f64>| {
        limit.map(|limit| GateCheck {
            rule: rule.to_string(),
            limit,
            actual,
            baseline: None,
            built_in: false,
            passed: actual.is_some_and(|a| a >= limit),
            within_noise: false,
            nothing_to_check: false,
            worst: None,
            too_few: Vec::new(),
        })
    };

    // Failed frames aren't in any other metric, so they fail the gate unless a rule allows them.
    let error_limit = thresholds
        .error_rate_max
        .or((cand.frames_failed > 0).then_some(0.0));
    // An increase over the limit only fails if it's also bigger than the variation between runs.
    let latency_noise = noise::compare(&base.per_run.latency_p95_ms, &cand.per_run.latency_p95_ms);
    let has_rules = [
        thresholds.latency_p95_pct_increase,
        thresholds.drop_rate_max,
        thresholds.deadline_miss_rate_max,
        thresholds.track_frag_rate_increase,
        thresholds.vlm_ttft_p95_ms_max,
        thresholds.vlm_event_agreement_min,
        thresholds.det_agreement_min,
        thresholds.compared_frames_min,
        thresholds.error_rate_max,
        thresholds.recall_min,
        thresholds.precision_min,
        thresholds.recall_decrease_max,
        thresholds.precision_decrease_max,
        thresholds.class_recall_min,
        thresholds.class_precision_min,
        thresholds.class_recall_decrease_max,
        thresholds.class_precision_decrease_max,
        thresholds.map50_min,
        thresholds.map50_decrease_max,
        thresholds.map50_95_min,
        thresholds.map50_95_decrease_max,
        thresholds.idf1_min,
        thresholds.idf1_decrease_max,
        thresholds.id_switches_increase_max,
        thresholds.answer_accuracy_min,
        thresholds.answer_accuracy_decrease_max,
        thresholds.answer_value_recall_min,
        thresholds.answer_value_recall_decrease_max,
    ]
    .iter()
    .any(Option::is_some);
    type Side = fn(&AccuracyReport) -> &Accuracy;
    let (baseline, candidate): (Side, Side) = (|a| &a.baseline, |a| &a.candidate);
    let accuracy = |side: Side, value: fn(&Accuracy) -> Option<f64>| {
        report.mean_over_repeats(|r| value(side(r.accuracy.as_ref()?)))
    };
    let accuracy_decrease = |value: fn(&Accuracy) -> Option<f64>| {
        accuracy(baseline, value)
            .zip(accuracy(candidate, value))
            .map(|(b, c)| b - c)
    };
    let tracking = |side: Side, value: fn(&TrackAccuracy) -> f64| {
        report.mean_over_repeats(|r| side(r.accuracy.as_ref()?).tracking.as_ref().map(value))
    };
    let increase = |value: fn(&TrackAccuracy) -> f64| {
        tracking(baseline, value)
            .zip(tracking(candidate, value))
            .map(|(b, c)| c - b)
    };
    let ap = |side: Side, value: fn(&AveragePrecision) -> f64| {
        report.mean_over_repeats(|r| {
            side(r.accuracy.as_ref()?)
                .average_precision
                .as_ref()
                .map(value)
        })
    };
    let ap_decrease = |value: fn(&AveragePrecision) -> f64| {
        ap(baseline, value)
            .zip(ap(candidate, value))
            .map(|(b, c)| b - c)
    };
    let has_latency_rule = thresholds.latency_p95_pct_increase.is_some()
        || thresholds.deadline_miss_rate_max.is_some()
        || thresholds.vlm_ttft_p95_ms_max.is_some();
    let has_label_rule = [
        thresholds.recall_min,
        thresholds.precision_min,
        thresholds.recall_decrease_max,
        thresholds.precision_decrease_max,
        thresholds.class_recall_min,
        thresholds.class_precision_min,
        thresholds.class_recall_decrease_max,
        thresholds.class_precision_decrease_max,
        thresholds.map50_min,
        thresholds.map50_decrease_max,
        thresholds.map50_95_min,
        thresholds.map50_95_decrease_max,
        thresholds.idf1_min,
        thresholds.idf1_decrease_max,
        thresholds.id_switches_increase_max,
    ]
    .iter()
    .any(Option::is_some);
    let has_answer_rule = [
        thresholds.answer_accuracy_min,
        thresholds.answer_accuracy_decrease_max,
        thresholds.answer_value_recall_min,
        thresholds.answer_value_recall_decrease_max,
    ]
    .iter()
    .any(Option::is_some);
    let has_quality_rule = has_label_rule
        || has_answer_rule
        || thresholds.det_agreement_min.is_some()
        || thresholds.vlm_event_agreement_min.is_some()
        || thresholds.track_frag_rate_increase.is_some();
    let compared_limit = thresholds
        .compared_frames_min
        .or((has_quality_rule || overall.has_rules()).then_some(DEFAULT_COMPARED_FRAMES_MIN));
    let compared_share = report.min_over_repeats(|r| {
        let labeled = r
            .accuracy
            .as_ref()
            .filter(|_| has_label_rule || overall.judges_labels())
            .and_then(|a| a.compared_share);
        let answered = r
            .answers
            .as_ref()
            .filter(|_| has_answer_rule || overall.judges_answers())
            .and_then(|a| a.compared_share);
        let all = r.compared_share?;
        Some(all.min(labeled.unwrap_or(all)).min(answered.unwrap_or(all)))
    });
    // The fewest frames behind any score that a rule uses.
    let has_box_rule =
        thresholds.det_agreement_min.is_some() || thresholds.track_frag_rate_increase.is_some();
    let scored_frames = report.min_over_repeats(|r| {
        [
            has_box_rule.then_some(r.detection_agreement.frames_compared),
            thresholds
                .vlm_event_agreement_min
                .map(|_| r.vlm_aligned_events),
            r.accuracy
                .as_ref()
                .filter(|_| has_label_rule)
                .map(|a| a.frames_scored),
            r.answers
                .as_ref()
                .filter(|_| has_answer_rule)
                .map(|a| a.frames_scored),
        ]
        .into_iter()
        .flatten()
        .min()
        .map(|n| n as f64)
    });
    let scored_limit = thresholds
        .scored_frames_min
        .or(has_quality_rule.then_some(DEFAULT_SCORED_FRAMES_MIN))
        // The rules themselves already fail without any data.
        .filter(|_| scored_frames.is_some_and(|n| n > 0.0))
        .map(|n| n as f64);
    let answer_accuracy = |value: fn(&AnswerReport) -> Option<f64>| {
        report.mean_over_repeats(|r| value(r.answers.as_ref()?))
    };
    let cache_gap = cache_gap(base, cand).filter(|_| has_latency_rule);

    let recalls = class_scores(report, |c| c.recall, |c| c.labeled, "labeled");
    let precisions = class_scores(report, |c| c.precision, |c| c.detected, "detected");
    let values = value_scores(report);
    let class_min = thresholds.class_objects_min.unwrap_or(0);
    let value_min = thresholds.answer_value_frames_min.unwrap_or(0);
    // The worst part decides, and the check says which one that is. `badness` picks it.
    let judge_worst = |check: &dyn Fn(Option<f64>) -> Option<GateCheck>,
                       parts: &[PartScore],
                       min_count: u64,
                       score: fn(&PartScore) -> Option<f64>,
                       badness: fn(f64) -> f64| {
        let scored = || parts.iter().filter_map(|p| Some((score(p)?, p)));
        let worst = scored()
            .filter(|(_, p)| p.count >= min_count)
            .reduce(|a, b| if badness(b.0) > badness(a.0) { b } else { a });
        Some(GateCheck {
            worst: worst.map(|(_, p)| p.name.clone()),
            too_few: scored()
                .filter(|(_, p)| p.count < min_count)
                .map(|(_, p)| p.name.clone())
                .collect(),
            ..check(worst.map(|(value, _)| value))?
        })
    };
    let worst_at_least = |rule: &str, limit: Option<f64>, parts: &[PartScore], min_count: u64| {
        let mut check = judge_worst(
            &|actual| at_least(rule, limit, actual),
            parts,
            min_count,
            |p| p.candidate,
            |v| -v,
        )?;
        let judged = parts.iter().find(|p| Some(&p.name) == check.worst.as_ref());
        check.baseline = judged.and_then(|p| p.baseline);
        Some(check)
    };
    let worst_decrease = |rule: &str, limit: Option<f64>, parts: &[PartScore], min_count: u64| {
        let mut check = judge_worst(
            &|actual| at_most(rule, limit, actual),
            parts,
            min_count,
            |p| p.decrease,
            |v| v,
        )?;
        let judged = parts.iter().find(|p| Some(&p.name) == check.worst.as_ref());
        check.baseline = judged.and_then(|p| p.baseline);
        Some(check)
    };

    let with_baseline = |check: Option<GateCheck>, baseline: Option<f64>| {
        check.map(|c| GateCheck { baseline, ..c })
    };
    let drop_rate = |run: &RunStats| {
        // Deterministic runs wait for the model, so their drop rate of 0 means nothing.
        (run.frames_total > 0 && run.clock_mode != ClockMode::Deterministic.as_str())
            .then_some(run.drop_rate)
    };
    let deadline_miss_rate = |run: &RunStats| {
        (run.latency_p95_ms.is_some() || run.frames_dropped > 0).then_some(run.deadline_miss_rate)
    };
    let error_rate = |run: &RunStats| (run.frames_total > 0).then_some(run.error_rate);

    let mut checks: Vec<GateCheck> = [
        at_most(
            "latency_p95_pct_increase",
            thresholds.latency_p95_pct_increase,
            base.latency_p95_ms
                .filter(|b| *b > 0.0)
                .zip(cand.latency_p95_ms)
                .map(|(b, c)| (c - b) / b * 100.0),
        ),
        with_baseline(
            at_most("drop_rate_max", thresholds.drop_rate_max, drop_rate(cand)),
            drop_rate(base),
        ),
        with_baseline(
            at_most(
                "deadline_miss_rate_max",
                thresholds.deadline_miss_rate_max,
                deadline_miss_rate(cand),
            ),
            deadline_miss_rate(base),
        ),
        at_most(
            "track_frag_rate_increase",
            thresholds.track_frag_rate_increase,
            report
                .mean_over_repeats(|r| r.baseline.track_frag_rate)
                .zip(report.mean_over_repeats(|r| r.candidate.track_frag_rate))
                .map(|(b, c)| c - b),
        ),
        with_baseline(
            at_most(
                "vlm_ttft_p95_ms_max",
                thresholds.vlm_ttft_p95_ms_max,
                cand.vlm_ttft_p95_ms,
            ),
            base.vlm_ttft_p95_ms,
        ),
        at_least(
            "vlm_event_agreement_min",
            thresholds.vlm_event_agreement_min,
            report.mean_over_repeats(|r| r.vlm_event_agreement),
        ),
        at_least(
            "det_agreement_min",
            thresholds.det_agreement_min,
            report.mean_over_repeats(|r| r.detection_agreement.agreement),
        ),
        at_least("compared_frames_min", compared_limit, compared_share),
        at_least("scored_frames_min", scored_limit, scored_frames),
        with_baseline(
            at_least(
                "recall_min",
                thresholds.recall_min,
                accuracy(candidate, |a| a.recall),
            ),
            accuracy(baseline, |a| a.recall),
        ),
        with_baseline(
            at_least(
                "precision_min",
                thresholds.precision_min,
                accuracy(candidate, |a| a.precision),
            ),
            accuracy(baseline, |a| a.precision),
        ),
        with_baseline(
            at_most(
                "recall_decrease_max",
                thresholds.recall_decrease_max,
                accuracy_decrease(|a| a.recall),
            ),
            accuracy(baseline, |a| a.recall),
        ),
        with_baseline(
            at_most(
                "precision_decrease_max",
                thresholds.precision_decrease_max,
                accuracy_decrease(|a| a.precision),
            ),
            accuracy(baseline, |a| a.precision),
        ),
        worst_at_least(
            "class_recall_min",
            thresholds.class_recall_min,
            &recalls,
            class_min,
        ),
        worst_at_least(
            "class_precision_min",
            thresholds.class_precision_min,
            &precisions,
            class_min,
        ),
        worst_decrease(
            "class_recall_decrease_max",
            thresholds.class_recall_decrease_max,
            &recalls,
            class_min,
        ),
        worst_decrease(
            "class_precision_decrease_max",
            thresholds.class_precision_decrease_max,
            &precisions,
            class_min,
        ),
        with_baseline(
            at_least(
                "map50_min",
                thresholds.map50_min,
                ap(candidate, |a| a.map50),
            ),
            ap(baseline, |a| a.map50),
        ),
        with_baseline(
            at_most(
                "map50_decrease_max",
                thresholds.map50_decrease_max,
                ap_decrease(|a| a.map50),
            ),
            ap(baseline, |a| a.map50),
        ),
        with_baseline(
            at_least(
                "map50_95_min",
                thresholds.map50_95_min,
                ap(candidate, |a| a.map50_95),
            ),
            ap(baseline, |a| a.map50_95),
        ),
        with_baseline(
            at_most(
                "map50_95_decrease_max",
                thresholds.map50_95_decrease_max,
                ap_decrease(|a| a.map50_95),
            ),
            ap(baseline, |a| a.map50_95),
        ),
        with_baseline(
            at_least(
                "idf1_min",
                thresholds.idf1_min,
                tracking(candidate, |t| t.idf1),
            ),
            tracking(baseline, |t| t.idf1),
        ),
        with_baseline(
            at_most(
                "idf1_decrease_max",
                thresholds.idf1_decrease_max,
                increase(|t| t.idf1).map(|d| 0.0 - d),
            ),
            tracking(baseline, |t| t.idf1),
        ),
        at_most(
            "id_switches_increase_max",
            thresholds.id_switches_increase_max,
            increase(|t| t.id_switches as f64),
        ),
        with_baseline(
            at_least(
                "answer_accuracy_min",
                thresholds.answer_accuracy_min,
                answer_accuracy(|a| a.candidate),
            ),
            answer_accuracy(|a| a.baseline),
        ),
        with_baseline(
            at_most(
                "answer_accuracy_decrease_max",
                thresholds.answer_accuracy_decrease_max,
                answer_accuracy(|a| a.baseline)
                    .zip(answer_accuracy(|a| a.candidate))
                    .map(|(b, c)| b - c),
            ),
            answer_accuracy(|a| a.baseline),
        ),
        worst_at_least(
            "answer_value_recall_min",
            thresholds.answer_value_recall_min,
            &values,
            value_min,
        ),
        worst_decrease(
            "answer_value_recall_decrease_max",
            thresholds.answer_value_recall_decrease_max,
            &values,
            value_min,
        ),
        with_baseline(
            at_most("error_rate_max", error_limit, error_rate(cand)),
            error_rate(base),
        ),
        at_most(
            "vlm_cache_match",
            cache_gap.map(|_| MAX_CACHE_SHARE_GAP),
            cache_gap,
        ),
    ]
    .into_iter()
    .flatten()
    .collect();

    for check in &mut checks {
        check.built_in = match check.rule.as_str() {
            "error_rate_max" => thresholds.error_rate_max.is_none(),
            "compared_frames_min" => thresholds.compared_frames_min.is_none(),
            "scored_frames_min" => thresholds.scored_frames_min.is_none(),
            "vlm_cache_match" => true,
            _ => false,
        };
        if check.rule == "latency_p95_pct_increase"
            && !check.passed
            && check.actual.is_some()
            && latency_noise.is_some_and(|n| n.within_noise)
        {
            check.within_noise = true;
            check.passed = check
                .actual
                .is_some_and(|a| a <= check.limit * MAX_NOISE_EXCUSE);
        }
    }

    let different_model = relabeled_model(base, cand).map(|same| !same);
    let same_cutoffs = cutoff_changes(base, cand).map(|changes| changes.is_empty());
    let has_ap_decrease_rule =
        thresholds.map50_decrease_max.is_some() || thresholds.map50_95_decrease_max.is_some();
    for (rule, passed) in [
        ("different_runs", Some(!report.shared_runs)),
        (
            "different_model_file",
            different_model.filter(|_| !thresholds.allow_same_model_file),
        ),
        (
            "same_score_cutoffs",
            same_cutoffs.filter(|_| has_ap_decrease_rule),
        ),
    ] {
        if let Some(passed) = passed {
            checks.push(yes_no_check(rule, passed));
        }
    }

    let complete = base.complete != Some(false) && cand.complete != Some(false);
    checks.push(yes_no_check("complete_runs", complete));
    // A debug build slows down every frame. Older files don't say which build they used.
    if let (true, Some(b), Some(c)) = (has_latency_rule, &base.build_profile, &cand.build_profile) {
        checks.push(yes_no_check("same_build", b == c));
    }
    for (rule, allowed, same) in [
        (
            "same_runtime",
            thresholds.allow_runtime_mismatch,
            base.runtime == cand.runtime,
        ),
        (
            "same_hardware",
            thresholds.allow_hardware_mismatch,
            same_hardware(&base.hardware_info, &cand.hardware_info),
        ),
    ] {
        if has_latency_rule && !allowed {
            checks.push(yes_no_check(rule, same));
        }
    }
    // Realtime latency includes time spent waiting for the model, and only realtime runs drop frames.
    let same_clock = base.clock_mode == cand.clock_mode;
    checks.push(yes_no_check("same_clock_mode", same_clock));
    // In realtime the deadline also decides which frames are dropped, which affects every metric.
    let realtime = ClockMode::Realtime.as_str();
    if thresholds.deadline_miss_rate_max.is_some()
        || base.clock_mode == realtime
        || cand.clock_mode == realtime
    {
        let same = base.deadline_ms == cand.deadline_ms;
        checks.push(yes_no_check("same_deadline", same));
    }
    if !thresholds.allow_video_mismatch {
        checks.push(yes_no_check("same_video", same_video(base, cand)));
    }

    if !thresholds.allow_video_mismatch && !thresholds.allow_frame_mismatch {
        let same = report.repeats().all(|r| r.frames_mismatched == 0);
        checks.push(yes_no_check("same_frames", same));
    }

    let passed = (has_rules || overall.has_rules()) && checks.iter().all(|c| c.passed);
    GateResult {
        passed,
        quality_checked: has_quality_rule || overall.has_rules(),
        checks,
    }
}

/// Stats of the latest run, with latency, drops and errors combined over all of `run_ids`.
fn load_group_stats(conn: &Connection, run_ids: &[String]) -> Result<RunStats> {
    let runs = run_ids
        .iter()
        .map(|id| load_run_stats(conn, id))
        .collect::<Result<Vec<_>>>()?;
    let average =
        |value: fn(&RunStats) -> f64| runs.iter().map(value).sum::<f64>() / runs.len() as f64;
    let each =
        |value: fn(&RunStats) -> Option<f64>| runs.iter().filter_map(value).collect::<Vec<_>>();
    // Missing from any run means missing, rather than an average that hides the gap.
    let combine = |values: &[f64]| noise::mean(values).filter(|_| values.len() == runs.len());

    let per_run = PerRunLatency {
        latency_p50_ms: each(|r| r.latency_p50_ms),
        latency_p95_ms: each(|r| r.latency_p95_ms),
        vlm_ttft_p50_ms: each(|r| r.vlm_ttft_p50_ms),
        vlm_ttft_p95_ms: each(|r| r.vlm_ttft_p95_ms),
        vlm_total_p95_ms: each(|r| r.vlm_total_p95_ms),
    };
    let cached = each(|r| r.vlm_cached_token_share);
    let frames_tried: u64 = runs.iter().map(|r| r.frames_tried).sum();
    let frames_failed: u64 = runs.iter().map(|r| r.frames_failed).sum();
    Ok(RunStats {
        runs: runs.len(),
        frames_dropped: runs.iter().map(|r| r.frames_dropped).sum(),
        drop_rate: average(|r| r.drop_rate),
        deadline_miss_rate: average(|r| r.deadline_miss_rate),
        latency_p50_ms: combine(&per_run.latency_p50_ms),
        latency_p95_ms: combine(&per_run.latency_p95_ms),
        vlm_ttft_p50_ms: combine(&per_run.vlm_ttft_p50_ms),
        vlm_ttft_p95_ms: combine(&per_run.vlm_ttft_p95_ms),
        vlm_total_p95_ms: combine(&per_run.vlm_total_p95_ms),
        vlm_cached_token_share: (!cached.is_empty())
            .then(|| cached.iter().sum::<f64>() / cached.len() as f64),
        vlm_cached_token_shares: cached,
        frames_failed,
        frames_tried,
        error_rate: frames_failed as f64 / frames_tried.max(1) as f64,
        first_error: runs.iter().rev().find_map(|r| r.first_error.clone()),
        complete: if runs.iter().any(|r| r.complete == Some(false)) {
            Some(false)
        } else {
            runs[0].complete
        },
        per_run,
        ..runs[0].clone()
    })
}

fn load_run_stats(conn: &Connection, run_id: &str) -> Result<RunStats> {
    let (run_id, model_name, model_version, runtime, clock_mode, video_sha256, hardware_info, config): (
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
    ) = conn.query_row(
        "SELECT run_id, model_name, model_version, runtime, clock_mode, video_sha256, hardware_info, config_json
         FROM runs WHERE run_id = ?1",
        [run_id],
        |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
                r.get(7)?,
            ))
        },
    )?;
    let config: Value = serde_json::from_str(&config).context("invalid config_json in run file")?;

    // Skipped frames have a NULL latency, so COUNT(latency_ms) is the frames that were due.
    let (frames_total, frames_due, frames_dropped, missed_total, p50, p95): (
        i64,
        i64,
        i64,
        i64,
        Option<f64>,
        Option<f64>,
    ) = conn.query_row(
        "SELECT
                COUNT(*),
                COUNT(latency_ms),
                COALESCE(SUM(CASE WHEN dropped THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN deadline_missed THEN 1 ELSE 0 END), 0),
                quantile_cont(latency_ms, 0.50) FILTER (WHERE NOT dropped),
                quantile_cont(latency_ms, 0.95) FILTER (WHERE NOT dropped)
             FROM frame_events WHERE run_id = ?1",
        [&run_id],
        |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
            ))
        },
    )?;

    let detections_total: i64 = conn.query_row(
        "SELECT COUNT(*) FROM detections WHERE run_id = ?1",
        [&run_id],
        |r| r.get(0),
    )?;

    let det_stats = load_detection_stability_stats(conn, &run_id)?;

    let (vlm_events_total, vlm_ttft_p50_ms, vlm_ttft_p95_ms, vlm_total_p95_ms): (
        i64,
        Option<f64>,
        Option<f64>,
        Option<f64>,
    ) = conn.query_row(
        "SELECT
            COUNT(*),
            quantile_cont(ttft_ms, 0.50),
            quantile_cont(ttft_ms, 0.95),
            quantile_cont(total_ms, 0.95)
         FROM vlm_events WHERE run_id = ?1",
        [&run_id],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
    )?;

    // Files from older versions don't have these columns and tables.
    let complete = if has_column(conn, "runs", "status")? {
        let status: Option<String> = conn.query_row(
            "SELECT status FROM runs WHERE run_id = ?1",
            [&run_id],
            |r| r.get(0),
        )?;
        status.map(|s| s == "complete")
    } else {
        None
    };
    let (tool_version, build_profile, model_sha256) = if has_column(conn, "runs", "tool_version")? {
        conn.query_row(
            "SELECT tool_version, build_profile, model_sha256 FROM runs WHERE run_id = ?1",
            [&run_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?
    } else {
        (None, None, None)
    };
    let vlm_cached_token_share = if has_column(conn, "vlm_events", "cached_tokens")? {
        conn.query_row(
            "SELECT SUM(cached_tokens) / NULLIF(SUM(tokens_in), 0)
             FROM vlm_events
             WHERE run_id = ?1 AND cached_tokens IS NOT NULL AND tokens_in IS NOT NULL",
            [&run_id],
            |r| r.get(0),
        )?
    } else {
        None
    };
    let (frames_failed, first_error): (i64, Option<String>) =
        if has_column(conn, "frame_errors", "message")? {
            conn.query_row(
                "SELECT COUNT(*), arg_min(message, frame_idx) FROM frame_errors WHERE run_id = ?1",
                [&run_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?
        } else {
            (0, None)
        };
    // Older versions saved these as they were.
    let first_error = first_error.map(|e| hide_passwords(&e));
    let frames_tried = frames_due - frames_dropped + frames_failed;

    let denom = frames_total.max(1) as f64;
    Ok(RunStats {
        run_id,
        runs: 1,
        per_run: PerRunLatency::default(),
        model_name,
        model_version,
        runtime,
        clock_mode,
        deadline_ms: config["deadline_ms"].as_f64(),
        video_sha256,
        hardware_info,
        frames_total: frames_total as u64,
        frames_dropped: frames_dropped as u64,
        drop_rate: frames_dropped as f64 / denom,
        deadline_miss_rate: missed_total as f64 / frames_due.max(1) as f64,
        latency_p50_ms: p50,
        latency_p95_ms: p95,
        detections_total: detections_total as u64,
        unique_tracks: det_stats.unique_tracks,
        track_frag_rate: det_stats.track_frag_rate,
        mean_track_len_frames: det_stats.mean_track_len_frames,
        det_flicker_rate: det_stats.det_flicker_rate,
        box_iou_jitter: det_stats.box_iou_jitter,
        vlm_events_total: vlm_events_total as u64,
        vlm_ttft_p50_ms,
        vlm_ttft_p95_ms,
        vlm_total_p95_ms,
        vlm_cached_token_share,
        vlm_cached_token_shares: Vec::new(),
        frames_failed: frames_failed as u64,
        frames_tried: frames_tried as u64,
        error_rate: frames_failed as f64 / frames_tried.max(1) as f64,
        first_error,
        complete,
        tool_version,
        build_profile,
        model_sha256,
        config,
    })
}

pub(crate) fn has_column(conn: &Connection, table: &str, column: &str) -> Result<bool> {
    Ok(conn.query_row(
        "SELECT COUNT(*) > 0 FROM information_schema.columns
         WHERE table_name = ?1 AND column_name = ?2",
        [table, column],
        |r| r.get(0),
    )?)
}

/// Per-window `(latency p95, drop rate)` over all of `run_ids`.
fn load_window_stats(
    conn: &Connection,
    run_ids: &[String],
    window_ms: f64,
) -> Result<BTreeMap<i64, (Option<f64>, f64)>> {
    let win = if window_ms > 0.0 { window_ms } else { 1000.0 };
    let mut stmt = conn.prepare(&format!(
        "SELECT
            CAST(FLOOR(stream_ts_ms / ?) AS BIGINT) AS win_idx,
            quantile_cont(latency_ms, 0.95) FILTER (WHERE NOT dropped),
            AVG(CASE WHEN dropped THEN 1.0 ELSE 0.0 END)
         FROM frame_events
         WHERE run_id IN ({})
         GROUP BY win_idx
         ORDER BY win_idx",
        vec!["?"; run_ids.len()].join(", ")
    ))?;
    let args =
        std::iter::once(SqlValue::Double(win)).chain(run_ids.iter().cloned().map(SqlValue::Text));
    let rows = stmt.query_map(params_from_iter(args), |r| {
        Ok((r.get::<_, i64>(0)?, (r.get(1)?, r.get(2)?)))
    })?;

    let mut out = BTreeMap::new();
    for row in rows {
        let (k, v) = row?;
        out.insert(k, v);
    }
    Ok(out)
}

pub(crate) fn metric_delta(
    name: &str,
    baseline: impl Into<Option<f64>>,
    candidate: impl Into<Option<f64>>,
) -> MetricDelta {
    let (baseline, candidate) = (baseline.into(), candidate.into());
    let delta = baseline.zip(candidate).map(|(b, c)| c - b);
    MetricDelta {
        name: name.to_string(),
        baseline,
        candidate,
        delta,
        pct_change: baseline
            .filter(|b| b.abs() > 1e-3)
            .zip(delta)
            .map(|(b, delta)| delta / b * 100.0),
        noise: None,
        candidate_range: None,
    }
}

fn load_vlm_replies(conn: &Connection, run_id: &str) -> Result<BTreeMap<i64, Reply>> {
    let mut stmt = conn.prepare(
        "SELECT frame_start_idx, structured_json, text
         FROM vlm_events
         WHERE run_id = ?1
         ORDER BY frame_start_idx",
    )?;
    let mut rows = stmt.query([run_id])?;
    let mut map = BTreeMap::new();
    while let Some(r) = rows.next()? {
        let (json, text): (Option<String>, String) = (r.get(1)?, r.get(2)?);
        // Older versions didn't find JSON with text around it.
        let json = json
            .or_else(|| extract_structured_json(&text))
            .map(|raw| serde_json::from_str(&raw))
            .transpose()
            .context("invalid structured_json in run file")?;
        map.insert(r.get(0)?, Reply { json, text });
    }
    Ok(map)
}

struct VlmAgreement {
    agreement: Option<f64>,
    aligned: u64,
    fields: Vec<FieldAgreement>,
}

/// Scores each pair of events on the same frame by the share of JSON fields that match, then
/// averages over events. Plain-text events score 1 or 0 on the whole text. A frame that both runs
/// processed but only one answered scores 0.
fn compute_vlm_agreement(
    base_conn: &Connection,
    base_run_id: &str,
    cand_conn: &Connection,
    cand_run_id: &str,
    matching: &VlmMatch,
    both_processed: impl Fn(i64) -> bool,
) -> Result<VlmAgreement> {
    let base_map = load_vlm_replies(base_conn, base_run_id)?;
    let cand_map = load_vlm_replies(cand_conn, cand_run_id)?;

    let mut aligned = 0u64;
    let mut scores: Vec<f64> = Vec::new();
    let mut field_counts: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for (frame_idx, b) in &base_map {
        let Some(c) = cand_map.get(frame_idx) else {
            continue;
        };
        aligned += 1;
        if b.json.is_none() && c.json.is_none() {
            let [b, c] = [b, c].map(|r| Value::from(r.text.trim()));
            scores.push(matching.same(TEXT_FIELD, &b, &c) as u8 as f64);
            continue;
        }

        // If only one side is JSON, the other has no fields and every field mismatches.
        let b_fields = matching.fields(b.json.as_ref());
        let c_fields = matching.fields(c.json.as_ref());
        let names: BTreeSet<&String> = b_fields.keys().chain(c_fields.keys()).collect();
        let mut matched = 0u64;
        for name in &names {
            let same = match (b_fields.get(*name), c_fields.get(*name)) {
                (Some(b), Some(c)) => matching.same(name, b, c),
                _ => false,
            };
            let counts = field_counts.entry(name.to_string()).or_default();
            counts.0 += same as u64;
            counts.1 += 1;
            matched += same as u64;
        }
        if !names.is_empty() {
            scores.push(matched as f64 / names.len() as f64);
        }
    }

    let one_sided = base_map
        .keys()
        .filter(|k| !cand_map.contains_key(k))
        .chain(cand_map.keys().filter(|k| !base_map.contains_key(k)))
        .filter(|k| both_processed(**k))
        .count();
    scores.extend(std::iter::repeat_n(0.0, one_sided));

    Ok(VlmAgreement {
        agreement: (!scores.is_empty()).then(|| scores.iter().sum::<f64>() / scores.len() as f64),
        aligned,
        fields: field_counts
            .into_iter()
            .map(|(field, (matched, compared))| FieldAgreement {
                field,
                agreement: matched as f64 / compared as f64,
                compared,
            })
            .collect(),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum FrameUse {
    Processed,
    /// The model was given the frame but gave no result.
    Failed,
    /// The runner chose not to use the frame, e.g. because of sampling.
    Skipped,
    /// Dropped for being late, so it's unknown whether the runner would have used it.
    Dropped,
}

fn load_frame_use(conn: &Connection, run_id: &str) -> Result<BTreeMap<i64, FrameUse>> {
    // Files from older versions have no table of failed frames.
    let failed = if has_column(conn, "frame_errors", "message")? {
        "EXISTS (SELECT 1 FROM frame_errors e
                 WHERE e.run_id = f.run_id AND e.frame_idx = f.frame_idx)"
    } else {
        "false"
    };
    let mut stmt = conn.prepare(&format!(
        "SELECT f.frame_idx, f.dropped, f.latency_ms IS NOT NULL, {failed}
         FROM frame_events f WHERE f.run_id = ?1"
    ))?;
    let rows = stmt.query_map([run_id], |r| {
        let frame_use = match (r.get(1)?, r.get(2)?, r.get(3)?) {
            (true, _, _) => FrameUse::Dropped,
            (_, _, true) => FrameUse::Failed,
            (_, true, _) => FrameUse::Processed,
            _ => FrameUse::Skipped,
        };
        Ok((r.get(0)?, frame_use))
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}

fn count_mismatched_frames(a: &BTreeMap<i64, FrameUse>, b: &BTreeMap<i64, FrameUse>) -> u64 {
    let frames: BTreeSet<&i64> = a.keys().chain(b.keys()).collect();
    frames
        .into_iter()
        .filter(|idx| match (a.get(idx), b.get(idx)) {
            (Some(FrameUse::Dropped), Some(_)) | (Some(_), Some(FrameUse::Dropped)) => false,
            (Some(a), Some(b)) => (*a == FrameUse::Skipped) != (*b == FrameUse::Skipped),
            _ => true,
        })
        .count() as u64
}

fn processed(frames: &BTreeMap<i64, FrameUse>, idx: i64) -> bool {
    frames.get(&idx) == Some(&FrameUse::Processed)
}

/// Of the frames matching `include` that both runs read and neither skipped, the share that both
/// processed.
fn compared_share(
    a: &BTreeMap<i64, FrameUse>,
    b: &BTreeMap<i64, FrameUse>,
    include: impl Fn(i64) -> bool,
) -> Option<f64> {
    // If a run samples frames, one that both dropped might never have been due.
    let samples = a
        .values()
        .chain(b.values())
        .any(|u| *u == FrameUse::Skipped);
    let mut due = 0u64;
    let mut compared = 0u64;
    for (&idx, &a_use) in a {
        let Some(&b_use) = b.get(&idx) else { continue };
        let pair = [a_use, b_use];
        if !include(idx)
            || pair.contains(&FrameUse::Skipped)
            || (samples && pair == [FrameUse::Dropped; 2])
        {
            continue;
        }
        due += 1;
        compared += (pair == [FrameUse::Processed; 2]) as u64;
    }
    (due > 0).then_some(compared as f64 / due as f64)
}

/// Detections by frame, with an empty entry for processed frames where nothing was found.
fn load_frame_detections(
    conn: &Connection,
    run_id: &str,
) -> Result<BTreeMap<i64, FrameDetections>> {
    let mut stmt = conn.prepare(
        "SELECT f.frame_idx, f.stream_ts_ms, d.class_name, d.x1, d.y1, d.x2, d.y2, d.track_id, d.score
         FROM frame_events f
         LEFT JOIN detections d
           ON f.run_id = d.run_id AND f.frame_idx = d.frame_idx
         WHERE f.run_id = ?1 AND NOT f.dropped AND f.latency_ms IS NOT NULL
         ORDER BY f.frame_idx, d.score DESC, d.x1, d.y1",
    )?;
    let mut rows = stmt.query([run_id])?;
    let mut out: BTreeMap<i64, FrameDetections> = BTreeMap::new();
    while let Some(r) = rows.next()? {
        let frame = out.entry(r.get(0)?).or_default();
        frame.stream_ts_ms = r.get(1)?;
        if let Some(class_name) = r.get::<_, Option<String>>(2)? {
            frame.boxes.push(DetectedBox {
                class_name,
                xyxy: [r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?],
                track_id: r.get(7)?,
                score: r.get(8)?,
            });
        }
    }
    Ok(out)
}

fn class_names(frames: &BTreeMap<i64, FrameDetections>) -> BTreeSet<&str> {
    frames
        .values()
        .flat_map(|f| f.boxes.iter().map(|b| b.class_name.as_str()))
        .collect()
}

struct DetectionStabilityStats {
    unique_tracks: u64,
    track_frag_rate: Option<f64>,
    mean_track_len_frames: Option<f64>,
    det_flicker_rate: Option<f64>,
    box_iou_jitter: Option<f64>,
}

/// `(class_name, track_id, frame_idx, box)`
type TrackPoint = (String, i64, i64, [f32; 4]);

fn load_detection_stability_stats(
    conn: &Connection,
    run_id: &str,
) -> Result<DetectionStabilityStats> {
    let mut frame_counts_stmt = conn.prepare(
        "SELECT f.frame_idx, COUNT(d.frame_idx)
         FROM frame_events f
         LEFT JOIN detections d
           ON f.run_id = d.run_id AND f.frame_idx = d.frame_idx
         WHERE f.run_id = ?1 AND NOT f.dropped AND f.latency_ms IS NOT NULL
         GROUP BY f.frame_idx
         ORDER BY f.frame_idx",
    )?;
    let counts: Vec<i64> = frame_counts_stmt
        .query_map([run_id], |r| r.get::<_, i64>(1))?
        .collect::<Result<Vec<_>, _>>()?;

    let det_flicker_rate = if counts.len() >= 2 {
        let mut sum = 0.0_f64;
        for w in counts.windows(2) {
            let prev = w[0];
            let curr = w[1];
            sum += (curr - prev).abs() as f64 / prev.max(1) as f64;
        }
        Some(sum / (counts.len() - 1) as f64)
    } else {
        None
    };

    let duration_secs: f64 = conn
        .query_row(
            "SELECT COALESCE((MAX(stream_ts_ms) - MIN(stream_ts_ms)) / 1000.0, 0.0)
             FROM frame_events WHERE run_id = ?1",
            [run_id],
            |r| r.get(0),
        )
        .unwrap_or(0.0_f64)
        .max(1e-3);

    let mut track_stmt = conn.prepare(
        "SELECT class_name, track_id, frame_idx, x1, y1, x2, y2
         FROM detections
         WHERE run_id = ?1 AND track_id IS NOT NULL
         ORDER BY class_name, track_id, frame_idx",
    )?;
    let rows = track_stmt.query_map([run_id], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, i64>(2)?,
            [
                r.get::<_, f32>(3)?,
                r.get::<_, f32>(4)?,
                r.get::<_, f32>(5)?,
                r.get::<_, f32>(6)?,
            ],
        ))
    })?;

    let mut track_counts: BTreeMap<(String, i64), u64> = BTreeMap::new();
    // Jitter is how far each box lands from where the previous two frames say it should be, so
    // steady motion scores 0.
    let mut prev: Option<TrackPoint> = None;
    let mut prev2: Option<TrackPoint> = None;
    let mut jitter_sum = 0.0_f64;
    let mut jitter_n = 0u64;

    for row in rows {
        let (class_name, tid, fidx, bbox) = row?;
        *track_counts.entry((class_name.clone(), tid)).or_insert(0) += 1;
        if let (Some((cls1, tid1, fidx1, box1)), Some((cls2, tid2, fidx2, box2))) = (&prev, &prev2)
            && *cls1 == class_name
            && *cls2 == class_name
            && (*tid1, *tid2) == (tid, tid)
            && (*fidx1, *fidx2) == (fidx - 1, fidx - 2)
        {
            let expected = std::array::from_fn(|i| 2.0 * box1[i] - box2[i]);
            jitter_sum += (1.0 - box_iou(expected, bbox)) as f64;
            jitter_n += 1;
        }
        prev2 = prev;
        prev = Some((class_name, tid, fidx, bbox));
    }

    let unique_tracks = track_counts.len() as u64;
    if unique_tracks == 0 {
        return Ok(DetectionStabilityStats {
            unique_tracks: 0,
            track_frag_rate: None,
            mean_track_len_frames: None,
            det_flicker_rate,
            box_iou_jitter: None,
        });
    }

    let short_tracks = track_counts.values().filter(|&&c| c <= 5).count() as f64;
    let total_track_frames: u64 = track_counts.values().sum();

    Ok(DetectionStabilityStats {
        unique_tracks,
        track_frag_rate: Some(short_tracks / duration_secs),
        mean_track_len_frames: Some(total_track_frames as f64 / unique_tracks as f64),
        det_flicker_rate,
        box_iou_jitter: (jitter_n > 0).then_some(jitter_sum / jitter_n as f64),
    })
}

fn short_hash(s: &str) -> &str {
    &s[..s.len().min(12)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{Detection, FrameEvent, RunMeta, VlmEvent};
    use crate::store::StoreWriter;
    use std::path::PathBuf;
    use uuid::Uuid;

    struct TempDb(PathBuf);

    impl TempDb {
        fn new() -> Self {
            Self(std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4())))
        }

        /// Appends a run of 10 frames at `latency_ms`, plus one VLM event per text.
        fn add_run(&self, created_at: &str, video: &str, latency_ms: f64, vlm_texts: &[&str]) {
            self.add_repeat(created_at, created_at, video, latency_ms, vlm_texts);
        }

        fn add_repeat(
            &self,
            group_id: &str,
            created_at: &str,
            video: &str,
            latency_ms: f64,
            vlm_texts: &[&str],
        ) {
            let store = StoreWriter::open(&self.0).unwrap();
            store
                .write_run(RunMeta {
                    run_id: created_at.to_string(),
                    model_name: "m".to_string(),
                    model_version: "v".to_string(),
                    runtime: "test".to_string(),
                    clock_mode: "realtime".to_string(),
                    video_uri: "v.mp4".to_string(),
                    video_sha256: video.to_string(),
                    source_width: 200,
                    source_height: 80,
                    frame_width: 100,
                    frame_height: 40,
                    hardware_info: "hw".to_string(),
                    config_json: "{}".to_string(),
                    created_at: created_at.to_string(),
                    tool_version: "test".to_string(),
                    build_profile: "release".to_string(),
                    model_sha256: None,
                    group_id: group_id.to_string(),
                    clip: None,
                })
                .unwrap();
            for i in 0..10 {
                store
                    .write_frame(FrameEvent {
                        run_id: created_at.to_string(),
                        frame_idx: i,
                        stream_ts_ms: i as f64 * 33.0,
                        start_ts_ms: 0.0,
                        end_ts_ms: latency_ms,
                        latency_ms: latency_ms.into(),
                        dropped: false,
                        deadline_missed: false,
                    })
                    .unwrap();
            }
            let events = vlm_texts
                .iter()
                .enumerate()
                .map(|(i, text)| VlmEvent {
                    run_id: created_at.to_string(),
                    event_id: i.to_string(),
                    frame_start_idx: i as u64,
                    frame_end_idx: i as u64,
                    stream_ts_ms: 0.0,
                    ttft_ms: 1.0,
                    total_ms: 2.0,
                    event_type: "alert".to_string(),
                    text: text.to_string(),
                    structured_json: crate::vlm::extract_structured_json(text),
                    tokens_out: None,
                    tokens_in: None,
                    cached_tokens: None,
                })
                .collect();
            store.write_vlm_events(events).unwrap();
            store.finish().unwrap();
        }
    }

    /// The fixtures reuse run ids, but two real recordings never share one.
    fn compute_diff(
        a: &Path,
        b: &Path,
        window_ms: f64,
        matching: &VlmMatch,
        classes: &[String],
    ) -> Result<DiffReport> {
        if a != b && a.exists() && b.exists() {
            give_new_ids(b);
        }
        super::compute_diff(a, b, window_ms, matching, classes)
    }

    fn give_new_ids(path: &Path) {
        let conn = Connection::open(path).unwrap();
        let id = Uuid::new_v4();
        for table in [
            "runs",
            "frame_events",
            "detections",
            "vlm_events",
            "frame_errors",
        ] {
            if has_column(&conn, table, "run_id").unwrap() {
                conn.execute(
                    &format!("UPDATE {table} SET run_id = '{id}-' || run_id"),
                    [],
                )
                .unwrap();
            }
        }
    }

    impl TempDb {
        /// A run of ten frames with one tracked `class_name` box per given x position.
        fn with_boxes(class_name: &str, xs: &[f32]) -> Self {
            let db = Self::new();
            db.add_run("1", "video", 10.0, &[]);
            db.add_boxes(class_name, xs);
            db
        }

        fn add_boxes(&self, class_name: &str, xs: &[f32]) {
            let store = StoreWriter::open(&self.0).unwrap();
            let dets = xs
                .iter()
                .enumerate()
                .map(|(i, &x)| Detection {
                    run_id: "1".to_string(),
                    frame_idx: i as u64,
                    stream_ts_ms: i as f64 * 33.0,
                    track_id: Some(1),
                    class_id: 0,
                    class_name: class_name.to_string(),
                    score: 0.9,
                    x1: x,
                    y1: 0.0,
                    x2: x + 40.0,
                    y2: 40.0,
                })
                .collect();
            store.write_detections(dets).unwrap();
            store.finish().unwrap();
        }
    }

    fn jitter(xs: &[f32]) -> f64 {
        let db = TempDb::with_boxes("person", xs);
        let report = compute_diff(&db.0, &db.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        report.baseline.box_iou_jitter.unwrap()
    }

    #[test]
    fn a_missing_run_file_is_an_error_and_is_not_created() {
        let (real, missing) = (TempDb::with_boxes("person", &[0.0]), TempDb::new());
        for (a, b) in [(&real, &missing), (&missing, &real)] {
            assert!(compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).is_err());
            assert!(!missing.0.exists());
        }
    }

    #[test]
    fn steady_motion_is_not_jitter() {
        assert!(jitter(&[0.0, 10.0, 20.0, 30.0, 40.0]) < 1e-6);
    }

    #[test]
    fn tracks_with_the_same_id_in_different_classes_stay_separate() {
        let db = TempDb::with_boxes("person", &[0.0, 10.0, 20.0, 30.0, 40.0]);
        db.add_boxes("car", &[100.0, 100.0, 100.0, 100.0, 100.0]);
        let report = compute_diff(&db.0, &db.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert_eq!(report.baseline.unique_tracks, 2);
        assert_eq!(report.baseline.mean_track_len_frames, Some(5.0));
        assert!(report.baseline.box_iou_jitter.unwrap() < 1e-6);
    }

    #[test]
    fn skipped_and_failed_frames_do_not_count_as_flicker() {
        let db = TempDb::with_boxes("person", &[0.0; 10]);
        let conn = Connection::open(&db.0).unwrap();
        // Frame 3 was skipped (no detections, NULL latency); frame 7 failed (same shape).
        conn.execute_batch(
            "DELETE FROM detections WHERE frame_idx IN (3, 7);
             UPDATE frame_events SET latency_ms = NULL WHERE frame_idx IN (3, 7);",
        )
        .unwrap();
        drop(conn);
        let report = compute_diff(&db.0, &db.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert_eq!(report.baseline.det_flicker_rate, Some(0.0));
    }

    #[test]
    fn a_wobbling_box_is_jitter() {
        assert!(jitter(&[0.0, 10.0, 0.0, 10.0, 0.0]) > 0.2);
    }

    #[test]
    fn detection_agreement_reaches_the_report_and_the_gate() {
        let person = TempDb::with_boxes("person", &[0.0, 0.0]);
        let again = TempDb::with_boxes("person", &[0.0, 0.0]);
        let chair = TempDb::with_boxes("chair", &[0.0, 0.0]);
        let rules = "det_agreement_min = 0.9";

        let same = compute_diff(&person.0, &again.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert!(gate(&same, rules));

        let swapped = compute_diff(&person.0, &chair.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert!(!gate(&swapped, rules));
        let delta = swapped.deltas.iter().find(|d| d.name == "det_agreement");
        assert_eq!(delta.and_then(|d| d.candidate), Some(0.0));
        assert!(swapped.warnings.iter().any(|w| w.contains("class names")));
    }

    #[test]
    fn detection_agreement_gate_fails_without_detections() {
        assert!(!gate(
            &diff_runs("video", &[], &[], &[]),
            "det_agreement_min = 0.9"
        ));
    }

    fn diff_classes(base: &TempDb, cand: &TempDb, classes: &[&str]) -> DiffReport {
        let classes: Vec<String> = classes.iter().map(|c| c.to_string()).collect();
        compute_diff(&base.0, &cand.0, 1000.0, &VlmMatch::default(), &classes).unwrap()
    }

    #[test]
    fn det_class_filter_limits_agreement_worst_frames_and_gate() {
        // Both runs see the same person; the candidate also sees a kite in every frame.
        let base = TempDb::with_boxes("person", &[0.0, 0.0]);
        let cand = TempDb::with_boxes("person", &[0.0, 0.0]);
        cand.add_boxes("kite", &[100.0, 100.0]);
        let rules = "det_agreement_min = 0.9";

        let all = diff_classes(&base, &cand, &[]);
        assert_eq!(all.detection_agreement.agreement, Some(0.5));
        assert!(!gate(&all, rules));

        let people = diff_classes(&base, &cand, &["person"]);
        assert_eq!(people.detection_agreement.agreement, Some(1.0));
        assert_eq!(people.detection_agreement.classes.len(), 1);
        assert!(people.detection_agreement.worst_frames.is_empty());
        assert_eq!(people.detection_agreement.frames_compared, 10);
        assert!(gate(&people, rules));
    }

    #[test]
    fn det_class_that_neither_run_found_warns_and_fails_the_gate() {
        let db = TempDb::with_boxes("person", &[0.0]);
        let report = diff_classes(&db, &db, &["persn"]);
        assert!(report.warnings.iter().any(|w| w.contains("persn")));
        assert!(!gate(&report, "det_agreement_min = 0.9"));
    }

    impl Drop for TempDb {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn diff_runs(video_b: &str, base: &[&str], cand: &[&str], ignore: &[&str]) -> DiffReport {
        let (a, b) = (TempDb::new(), TempDb::new());
        a.add_run("1", "video", 10.0, base);
        b.add_run("1", video_b, 10.0, cand);
        let ignore_fields = ignore.iter().map(|s| s.to_string()).collect();
        let matching = VlmMatch {
            ignore_fields,
            ..Default::default()
        };
        compute_diff(&a.0, &b.0, 1000.0, &matching, &[]).unwrap()
    }

    fn vlm_runs(base: &[&str], cand: &[&str]) -> (TempDb, TempDb) {
        let (a, b) = (TempDb::new(), TempDb::new());
        a.add_run("1", "video", 10.0, base);
        b.add_run("1", "video", 10.0, cand);
        (a, b)
    }

    #[test]
    fn equivalent_vlm_answers_agree_when_allowed() {
        let (a, b) = vlm_runs(
            &[
                r#"{"color": "Red", "score": 0.91, "tags": ["a", "b"]}"#,
                "All clear",
            ],
            &[
                r#"Here it is: {"color": "red", "score": 0.92, "tags": ["b", "a"]}"#,
                "all clear",
            ],
        );
        let exact = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert_eq!(exact.vlm_event_agreement, Some(0.0));
        let matching = VlmMatch {
            tolerances: vec![("score".into(), 0.01), ("scor".into(), 0.5)],
            any_order: vec!["tags".into()],
            ignore_case: true,
            ..Default::default()
        };
        let loose = compute_diff(&a.0, &b.0, 1000.0, &matching, &[]).unwrap();
        assert_eq!(loose.vlm_event_agreement, Some(1.0));
        let about: Vec<_> = loose
            .warnings
            .iter()
            .filter(|w| w.contains("--vlm"))
            .collect();
        assert!(about.len() == 1 && about[0].contains("'scor'"), "{about:?}");
    }

    #[test]
    fn json_with_text_around_it_is_found_in_older_files() {
        let (a, b) = vlm_runs(&[r#"{"ok": true}"#], &[r#"Sure: {"ok": true}"#]);
        Connection::open(&b.0)
            .unwrap()
            .execute_batch("UPDATE vlm_events SET structured_json = NULL")
            .unwrap();
        let report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert_eq!(report.vlm_event_agreement, Some(1.0));
    }

    fn answers(frames: &[(i64, Value)]) -> Answers {
        Answers {
            frames: frames.iter().cloned().collect(),
        }
    }

    #[test]
    fn expected_answers_reach_the_report_and_the_gate() {
        let right = r#"{"hazard": true, "count": 2, "summary": "x"}"#;
        let (a, b) = vlm_runs(&[right; 10], &[r#"{"hazard": true, "count": 3}"#; 10]);
        let want = serde_json::json!({"hazard": true, "count": 2});
        let mut report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        for rule in [
            "answer_accuracy_min = 0.0",
            "answer_accuracy_decrease_max = 1.0",
        ] {
            assert_eq!(
                failed_check(&report, rule),
                [rule.split(' ').next().unwrap()]
            );
        }
        report
            .add_answers(
                &a.0,
                &b.0,
                &answers(&[(0, want.clone()), (3, want.clone()), (99, want)]),
            )
            .unwrap();
        let scored = report.answers.as_ref().unwrap();
        assert_eq!((scored.frames_with_answers, scored.frames_scored), (3, 2));
        assert_eq!((scored.baseline, scored.candidate), (Some(1.0), Some(0.5)));
        assert_eq!(report.deltas.last().unwrap().name, "answer_accuracy");
        assert!(gate(
            &report,
            "answer_accuracy_min = 0.5\nanswer_accuracy_decrease_max = 0.5"
        ));
        for rule in [
            "answer_accuracy_min = 0.6",
            "answer_accuracy_decrease_max = 0.4",
        ] {
            assert_eq!(
                failed_check(&report, rule),
                [rule.split(' ').next().unwrap()]
            );
        }
    }

    #[test]
    fn frames_with_answers_that_failed_count_against_coverage_not_accuracy() {
        let (a, b) = vlm_runs(&["yes"; 10], &["yes"; 10]);
        Connection::open(&b.0)
            .unwrap()
            .execute_batch(
                "DELETE FROM vlm_events WHERE frame_start_idx = 0;
                 UPDATE frame_events SET dropped = true WHERE frame_idx = 0;
                 DELETE FROM vlm_events WHERE frame_start_idx = 1;",
            )
            .unwrap();
        let yes = Value::from("yes");
        let mut report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        let frames: Vec<_> = (0..3).map(|i| (i, yes.clone())).collect();
        report.add_answers(&a.0, &b.0, &answers(&frames)).unwrap();
        // Frame 0 was dropped, and the candidate processed frame 1 without answering.
        let scored = report.answers.as_ref().unwrap();
        assert_eq!((scored.frames_scored, scored.candidate), (2, Some(0.5)));
        for rule in ["answer_accuracy_min = 0.5", "answer_value_recall_min = 0.5"] {
            assert_eq!(failed_check(&report, rule), ["compared_frames_min"]);
        }
    }

    #[test]
    fn answers_for_frames_nobody_processed_warn_and_fail_the_gate() {
        let (a, b) = vlm_runs(&["yes"; 10], &["yes"; 10]);
        let mut report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        report
            .add_answers(&a.0, &b.0, &answers(&[(50, Value::from("yes"))]))
            .unwrap();
        assert!(
            report.warnings.iter().any(|w| w.contains("frame_idx")),
            "{:?}",
            report.warnings
        );
        assert!(!gate(&report, "answer_accuracy_min = 0.0"));
    }

    #[test]
    fn windows_only_use_the_latest_run_in_a_reused_file() {
        let (a, b) = (TempDb::new(), TempDb::new());
        a.add_run("1", "video", 10.0, &[]);
        b.add_run("1", "video", 500.0, &[]);
        b.add_run("2", "video", 10.0, &[]);
        let report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert_eq!(report.worst_windows.len(), 1);
        assert_eq!(report.worst_windows[0].delta_p95_ms, Some(0.0));
    }

    #[test]
    fn vlm_agreement_is_scored_per_field() {
        let report = diff_runs(
            "video",
            &[r#"{"hazard": true, "count": 1, "zone": {"id": 4}, "summary": "a"}"#],
            &[r#"{"hazard": true, "count": 1.0, "zone": {"id": 5}, "summary": "b"}"#],
            &[],
        );
        assert_eq!(report.vlm_event_agreement, Some(0.5));
    }

    #[test]
    fn ignored_vlm_fields_do_not_count() {
        let report = diff_runs(
            "video",
            &[r#"{"hazard": true, "summary": "a"}"#],
            &[r#"{"hazard": true, "summary": "b"}"#],
            &["summary"],
        );
        assert_eq!(report.vlm_event_agreement, Some(1.0));
    }

    #[test]
    fn vlm_field_missing_on_one_side_is_a_mismatch() {
        let report = diff_runs(
            "video",
            &[r#"{"hazard": true, "person": true}"#, r#"{"hazard": true}"#],
            &[r#"{"hazard": true}"#, "not json"],
            &[],
        );
        assert_eq!(report.vlm_event_agreement, Some(0.25));
    }

    #[test]
    fn plain_text_vlm_output_still_compares_as_text() {
        let report = diff_runs("video", &["clear", "fire"], &[" clear ", "smoke"], &[]);
        assert_eq!(report.vlm_event_agreement, Some(0.5));
    }

    /// Runs of ten frames with one event each, changed by the given SQL.
    fn diff_after_sql(base_sql: &str, cand_sql: &str) -> DiffReport {
        let (a, b) = (TempDb::new(), TempDb::new());
        for (db, sql) in [(&a, base_sql), (&b, cand_sql)] {
            db.add_run("1", "video", 10.0, &["x"; 10]);
            Connection::open(&db.0).unwrap().execute_batch(sql).unwrap();
        }
        compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap()
    }

    fn failed_check(report: &DiffReport, rules: &str) -> Vec<String> {
        evaluate_gate(report, &rules_for_small_runs(rules))
            .checks
            .into_iter()
            .filter(|c| !c.passed)
            .map(|c| c.rule)
            .collect()
    }

    const ONE_FAILED_FRAME: &str = "
        UPDATE frame_events SET latency_ms = NULL WHERE frame_idx = 3;
        DELETE FROM vlm_events WHERE frame_start_idx = 3;
        INSERT INTO frame_errors VALUES ('1', 3, 99.0, 'http status 500: boom');";

    #[test]
    fn failed_frames_warn_and_fail_the_gate_unless_allowed() {
        let report = diff_after_sql("", ONE_FAILED_FRAME);
        assert_eq!(report.candidate.frames_failed, 1);
        assert_eq!(report.candidate.error_rate, 0.1);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("candidate") && w.contains("boom"))
        );
        assert_eq!(
            failed_check(&report, "drop_rate_max = 0.1"),
            ["error_rate_max"]
        );
        assert!(failed_check(&report, "error_rate_max = 0.1").is_empty());
        assert_eq!(
            failed_check(&report, "error_rate_max = 0.05"),
            ["error_rate_max"]
        );
    }

    #[test]
    fn incomplete_runs_warn_and_fail_the_gate() {
        let stopped = "UPDATE runs SET status = 'running'";
        for (base, cand, side) in [("", stopped, "candidate"), (stopped, "", "baseline")] {
            let report = diff_after_sql(base, cand);
            assert!(
                report
                    .warnings
                    .iter()
                    .any(|w| w.contains(side) && w.contains("didn't finish")),
                "{:?}",
                report.warnings
            );
            assert_eq!(
                failed_check(&report, "drop_rate_max = 0.1"),
                ["complete_runs"]
            );
        }
    }

    const DROP_RULE: &str = "drop_rate_max = 0.5";

    #[test]
    fn runs_that_covered_different_frames_fail_the_gate_unless_allowed() {
        let short = "DELETE FROM frame_events WHERE frame_idx >= 3";
        // Sampled less often: these frames were read, but the model didn't run on them.
        let sparse = "UPDATE frame_events SET latency_ms = NULL WHERE frame_idx % 2 = 1;
                      DELETE FROM vlm_events WHERE frame_start_idx % 2 = 1";
        for (sql, frames) in [(short, "7 frames"), (sparse, "5 frames")] {
            for (base, cand) in [("", sql), (sql, "")] {
                let report = diff_after_sql(base, cand);
                assert!(
                    report.warnings.iter().any(|w| w.contains(frames)),
                    "{:?}",
                    report.warnings
                );
                assert_eq!(failed_check(&report, DROP_RULE), ["same_frames"]);
                assert!(gate(
                    &report,
                    &format!("{DROP_RULE}\nallow_frame_mismatch = true")
                ));
            }
        }
    }

    #[test]
    fn dropped_and_failed_frames_are_not_a_frame_mismatch() {
        // Their own rules cover these.
        let dropped = "UPDATE frame_events SET dropped = true WHERE frame_idx < 4";
        assert!(gate(&diff_after_sql("", dropped), DROP_RULE));
        let rules = format!("{DROP_RULE}\nerror_rate_max = 0.2");
        assert!(gate(&diff_after_sql("", ONE_FAILED_FRAME), &rules));
    }

    /// Drops the frames that match `which`, along with their results.
    fn drop_frames(which: &str) -> String {
        format!(
            "UPDATE frame_events SET dropped = true, deadline_missed = true WHERE {which};
             DELETE FROM vlm_events WHERE frame_start_idx IN (SELECT frame_idx FROM frame_events WHERE dropped);
             DELETE FROM detections WHERE frame_idx IN (SELECT frame_idx FROM frame_events WHERE dropped);"
        )
    }

    #[test]
    fn quality_rules_fail_when_too_few_frames_were_compared() {
        let most = drop_frames("frame_idx >= 4");
        let rule = "vlm_event_agreement_min = 0.9";
        for (base, cand) in [("", most.as_str()), (&most, ""), (&most, &most)] {
            let report = diff_after_sql(base, cand);
            assert_eq!(report.vlm_event_agreement, Some(1.0));
            assert_eq!(failed_check(&report, rule), ["compared_frames_min"]);
            assert!(gate(&report, &format!("{rule}\ncompared_frames_min = 0.4")));
            // Speed rules don't depend on which frames were compared.
            assert!(gate(&report, "latency_p95_pct_increase = 15.0"));
        }
        let few = diff_after_sql("", &drop_frames("frame_idx = 3"));
        assert!(gate(&few, rule));
    }

    #[test]
    fn every_quality_rule_checks_how_many_frames_were_compared() {
        let xs = [0.0; 10];
        let (a, b) = (
            TempDb::with_boxes("person", &xs),
            TempDb::with_boxes("person", &xs),
        );
        Connection::open(&b.0)
            .unwrap()
            .execute_batch(&drop_frames("frame_idx >= 4"))
            .unwrap();
        let report = diff_labeled(&a, &b, &person_labels(&xs));
        for rule in [
            "det_agreement_min = 0.0",
            "recall_min = 0.0",
            "precision_min = 0.0",
            "recall_decrease_max = 1.0",
            "precision_decrease_max = 1.0",
            "class_recall_min = 0.0",
            "class_precision_min = 0.0",
            "class_recall_decrease_max = 1.0",
            "class_precision_decrease_max = 1.0",
            "track_frag_rate_increase = 100.0",
        ] {
            assert_eq!(
                failed_check(&report, rule),
                ["compared_frames_min"],
                "{rule}"
            );
        }
    }

    #[test]
    fn label_rules_need_enough_of_the_labeled_frames() {
        // Only one of ten frames is dropped, but it's one of the two with labels.
        let xs = [0.0; 10];
        let (a, b) = (
            TempDb::with_boxes("person", &xs),
            TempDb::with_boxes("person", &xs),
        );
        Connection::open(&b.0)
            .unwrap()
            .execute_batch(&drop_frames("frame_idx = 1"))
            .unwrap();
        let report = diff_labeled(&a, &b, &person_labels(&[0.0, 0.0]));
        assert_eq!(
            failed_check(&report, "recall_min = 0.9"),
            ["compared_frames_min"]
        );
        assert!(gate(&report, "det_agreement_min = 0.9"));
    }

    #[test]
    fn dropped_frames_that_would_not_have_been_sampled_do_not_count() {
        let sampled = "UPDATE frame_events SET latency_ms = NULL WHERE frame_idx % 5 != 0;
                       DELETE FROM vlm_events WHERE frame_start_idx % 5 != 0;";
        let one_drops = format!("{sampled}{}", drop_frames("frame_idx IN (1, 2, 3)"));
        let rule = "vlm_event_agreement_min = 0.9";
        for (base, cand) in [(sampled, one_drops.as_str()), (&one_drops, &one_drops)] {
            assert!(gate(&diff_after_sql(base, cand), rule));
        }
        let missed_a_sample = format!("{sampled}{}", drop_frames("frame_idx IN (5, 6)"));
        assert_eq!(
            failed_check(&diff_after_sql(sampled, &missed_a_sample), rule),
            ["compared_frames_min"]
        );
    }

    #[test]
    fn answering_a_frame_the_other_run_left_unanswered_is_a_disagreement() {
        let silent = "DELETE FROM vlm_events WHERE frame_start_idx >= 4";
        for (base, cand) in [("", silent), (silent, "")] {
            assert_eq!(diff_after_sql(base, cand).vlm_event_agreement, Some(0.4));
        }
        // A failed frame has its own rule.
        assert_eq!(
            diff_after_sql("", ONE_FAILED_FRAME).vlm_event_agreement,
            Some(1.0)
        );
    }

    #[test]
    fn different_deadlines_warn_and_fail_the_rules_that_depend_on_them() {
        let deadline =
            |ms: u32| format!("UPDATE runs SET config_json = '{{\"deadline_ms\": {ms}}}';");
        let report = diff_after_sql(&deadline(33), &deadline(5000));
        assert!(
            report.warnings.iter().any(|w| w.contains("deadline_ms")),
            "{:?}",
            report.warnings
        );
        // In realtime the deadline also decides which frames are dropped, which affects everything.
        for rule in [
            "deadline_miss_rate_max = 0.1",
            "vlm_event_agreement_min = 0.9",
            DROP_RULE,
        ] {
            assert_eq!(failed_check(&report, rule), ["same_deadline"]);
        }
        assert!(gate(
            &diff_after_sql(&deadline(33), &deadline(33)),
            "deadline_miss_rate_max = 0.1"
        ));

        let fixed = |ms| format!("{}{DETERMINISTIC}", deadline(ms));
        let report = diff_after_sql(&fixed(33), &fixed(5000));
        assert_eq!(
            failed_check(&report, "deadline_miss_rate_max = 0.1"),
            ["same_deadline"]
        );
        assert!(gate(&report, "vlm_event_agreement_min = 0.9"));
    }

    const DETERMINISTIC: &str = "UPDATE runs SET clock_mode = 'deterministic'";

    /// `(setting, baseline, candidate)` for each setup difference in the report.
    fn setup_changes(report: &DiffReport) -> Vec<(String, Value, Value)> {
        let report = serde_json::to_value(report).unwrap();
        report["setup_changes"]
            .as_array()
            .expect("no setup_changes in the report")
            .iter()
            .map(|c| {
                (
                    c["setting"].as_str().unwrap().to_string(),
                    c["baseline"].clone(),
                    c["candidate"].clone(),
                )
            })
            .collect()
    }

    fn change(setting: &str, base: Value, cand: Value) -> (String, Value, Value) {
        (setting.to_string(), base, cand)
    }

    fn with_config(config: Value) -> String {
        format!("UPDATE runs SET config_json = '{config}';")
    }

    #[test]
    fn setup_differences_are_listed() {
        use serde_json::json;
        let config = |conf: f64, extra: Value| {
            with_config(json!({
                "video_uri": format!("{conf}.mp4"), "deadline_ms": 5.0, "target_width": extra,
                "model": {"name": conf.to_string(), "version": "v"}, "runner": {"type": "x", "conf": conf},
            }))
        };
        let tool = |v: &str| format!("UPDATE runs SET tool_version = '{v}', model_sha256 = '{v}';");
        let report = diff_after_sql(
            &format!("{}{}", config(0.25, Value::Null), tool("1")),
            &format!("{}{}", config(0.5, json!(640)), tool("2")),
        );
        // The model name and version are already in the heading, and the video has its own check.
        assert_eq!(
            setup_changes(&report),
            [
                change("streamdiff", json!("1"), json!("2")),
                change("model_file", json!("1"), json!("2")),
                change("runner.conf", json!(0.25), json!(0.5)),
                change("target_width", Value::Null, json!(640)),
            ]
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("versions of streamdiff")),
            "{:?}",
            report.warnings
        );
        assert!(setup_changes(&diff_after_sql("", "")).is_empty());
    }

    #[test]
    fn passwords_in_urls_are_not_shown() {
        use serde_json::json;
        let config = |url: &str| with_config(json!({"runner": {"endpoint": url}}));
        let report = diff_after_sql(
            &config("http://me:secret@a/v1?x=b@c"),
            &config("http://b/v1?x=b@c"),
        );
        assert_eq!(
            setup_changes(&report),
            [change(
                "runner.endpoint",
                json!("http://***@a/v1?x=b@c"),
                json!("http://b/v1?x=b@c")
            )]
        );
        let report = diff_after_sql(&config("http://me:one@a"), &config("http://me:two@a"));
        assert!(setup_changes(&report).is_empty());
    }

    #[test]
    fn different_builds_warn() {
        let build = |b: &str| format!("UPDATE runs SET build_profile = '{b}'");
        let report = diff_after_sql(&build("debug"), &build("release"));
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("baseline=debug candidate=release")),
            "{:?}",
            report.warnings
        );
        assert_eq!(
            setup_changes(&report),
            [change("build", "debug".into(), "release".into())]
        );
    }

    #[test]
    fn different_builds_fail_latency_rules_only() {
        let build = |b: &str| format!("UPDATE runs SET build_profile = {b}");
        let latency_rules = [
            "latency_p95_pct_increase = 15.0",
            "deadline_miss_rate_max = 0.1",
            "vlm_ttft_p95_ms_max = 800.0",
        ];
        for (base, cand) in [("'debug'", "'release'"), ("'release'", "'debug'")] {
            let report = diff_after_sql(&build(base), &build(cand));
            for rule in latency_rules {
                assert_eq!(failed_check(&report, rule), ["same_build"]);
            }
            assert!(gate(&report, "vlm_event_agreement_min = 0.9"));
        }
        // Older files don't say which build they used.
        assert!(gate(&diff_after_sql(&build("NULL"), ""), latency_rules[0]));
    }

    #[test]
    fn different_runtimes_or_hardware_warn_and_fail_latency_rules_unless_allowed() {
        let latency_rules = [
            "latency_p95_pct_increase = 15.0",
            "deadline_miss_rate_max = 0.1",
            "vlm_ttft_p95_ms_max = 800.0",
        ];
        for (column, check, allow) in [
            ("runtime", "same_runtime", "allow_runtime_mismatch"),
            ("hardware_info", "same_hardware", "allow_hardware_mismatch"),
        ] {
            let report = diff_after_sql("", &format!("UPDATE runs SET {column} = 'other'"));
            assert!(
                report
                    .warnings
                    .iter()
                    .any(|w| w.contains("candidate=other")),
                "{:?}",
                report.warnings
            );
            for rule in latency_rules {
                assert_eq!(failed_check(&report, rule), [check]);
                assert!(gate(&report, &format!("{rule}\n{allow} = true")));
            }
            // Agreement doesn't depend on speed.
            assert!(gate(&report, "vlm_event_agreement_min = 0.9"));
        }
    }

    #[test]
    fn comparing_a_run_with_itself_warns() {
        let (a, b) = (TempDb::new(), TempDb::new());
        a.add_run("1", "video", 10.0, &[]);
        b.add_run("2", "video", 10.0, &[]);
        let warns = |a: &TempDb, b: &TempDb| {
            let report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
            report.warnings.iter().any(|w| w.contains("same run"))
        };
        assert!(warns(&a, &a));
        assert!(!warns(&a, &b));
    }

    #[test]
    fn passwords_in_saved_errors_are_not_shown() {
        // Files from older versions have them.
        let sql = "INSERT INTO frame_errors VALUES ('1', 0, 0.0, 'request to http://me:secret@a/v1 failed')";
        let report = diff_after_sql("", sql);
        assert_eq!(
            report.candidate.first_error.as_deref(),
            Some("request to http://***@a/v1 failed")
        );
        assert!(!serde_json::to_string(&report).unwrap().contains("secret"));
    }

    #[test]
    fn metrics_a_run_has_no_data_for_are_missing_rather_than_zero() {
        let tracked = TempDb::with_boxes("person", &[0.0, 0.0, 0.0]);
        let untracked = TempDb::with_boxes("person", &[0.0, 0.0, 0.0]);
        let conn = Connection::open(&untracked.0).unwrap();
        conn.execute_batch("UPDATE detections SET track_id = NULL")
            .unwrap();
        drop(conn);
        let report =
            compute_diff(&tracked.0, &untracked.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        for name in ["track_frag_rate", "mean_track_len_frames", "box_iou_jitter"] {
            let d = report.deltas.iter().find(|d| d.name == name).unwrap();
            assert!(d.baseline.is_some(), "{name}");
            assert_eq!(
                (d.candidate, d.delta, d.pct_change),
                (None, None, None),
                "{name}"
            );
        }

        let report = diff_runs("video", &["a"], &[], &[]);
        let ttft = report
            .deltas
            .iter()
            .find(|d| d.name == "vlm_ttft_p95_ms")
            .unwrap();
        assert_eq!((ttft.baseline, ttft.candidate), (Some(1.0), None));
    }

    #[test]
    fn two_models_with_the_same_file_fail_the_gate_unless_allowed() {
        let run = |version: &str| {
            format!("UPDATE runs SET model_sha256 = 'abc', model_version = '{version}'")
        };
        let report = diff_after_sql(&run("v1"), &run("v2"));
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("same model file"))
        );
        assert_eq!(
            failed_check(&report, "drop_rate_max = 0.1"),
            ["different_model_file"]
        );
        assert!(gate(
            &report,
            "drop_rate_max = 0.1\nallow_same_model_file = true"
        ));

        // The same label says nothing about a new model, so there's no mix-up.
        let report = diff_after_sql(&run("v1"), &run("v1"));
        assert!(
            !report
                .warnings
                .iter()
                .any(|w| w.contains("same model file"))
        );
        assert!(gate(&report, "drop_rate_max = 0.1"));
    }

    #[test]
    fn comparing_a_run_with_itself_fails_the_gate() {
        let (a, b) = (TempDb::new(), TempDb::new());
        a.add_run("1", "video", 10.0, &[]);
        std::fs::copy(&a.0, &b.0).unwrap();
        for other in [&a, &b] {
            let report =
                super::compute_diff(&a.0, &other.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
            assert_eq!(
                failed_check(&report, "drop_rate_max = 0.1"),
                ["different_runs"]
            );
        }

        // A copy that gained another repeat still counts the baseline's run as the candidate's.
        b.add_repeat("1", "2", "video", 10.0, &[]);
        let report = super::compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert!(report.warnings.iter().any(|w| w.contains("same run")));
        assert_eq!(
            failed_check(&report, "drop_rate_max = 0.1"),
            ["different_runs"]
        );
    }

    #[test]
    fn average_precision_decreases_need_the_same_score_cutoffs() {
        let xs = [0.0, 10.0];
        let run = |settings: &str| {
            let db = TempDb::with_boxes("person", &xs);
            let sql = format!(
                "UPDATE detections SET score = 0.9 - frame_idx * 0.1;
                 UPDATE runs SET config_json = '{{\"runner\": {{{settings}}}}}'"
            );
            Connection::open(&db.0)
                .unwrap()
                .execute_batch(&sql)
                .unwrap();
            db
        };
        let base = r#""conf_threshold": 0.25, "enable_tracking": false, "track_low_thresh": 0.1"#;
        let tracked = |low: f64| {
            format!(r#""conf_threshold": 0.25, "enable_tracking": true, "track_low_thresh": {low}"#)
        };
        let labels = person_labels(&xs);
        for (a, b, setting) in [
            (
                base.to_string(),
                base.replace("0.25", "0.001"),
                "conf_threshold",
            ),
            // The tracker throws away weak detections it can't match.
            (base.to_string(), tracked(0.1), "enable_tracking"),
            (tracked(0.1), tracked(0.2), "track_low_thresh"),
        ] {
            let report = diff_labeled(&run(&a), &run(&b), &labels);
            let expected = format!("{setting} mismatch");
            assert!(
                report.warnings.iter().any(|w| w.contains(&expected)),
                "{:?}",
                report.warnings
            );
            for rule in ["map50_decrease_max = 1.0", "map50_95_decrease_max = 1.0"] {
                assert_eq!(
                    failed_check(&report, rule),
                    ["same_score_cutoffs"],
                    "{setting}"
                );
            }
            // These don't compare the runs' average precision.
            assert!(gate(&report, "map50_min = 0.0\nrecall_decrease_max = 1.0"));
        }
        // Tracker settings do nothing while tracking is off.
        let report = diff_labeled(&run(base), &run(&base.replace("0.1", "0.2")), &labels);
        assert!(gate(&report, "map50_decrease_max = 1.0"));
    }

    #[test]
    fn different_clock_modes_fail_the_gate() {
        // Realtime latency includes time spent waiting, so the two can't be compared.
        for (base, cand) in [("", DETERMINISTIC), (DETERMINISTIC, "")] {
            let report = diff_after_sql(base, cand);
            for rule in [
                "latency_p95_pct_increase = 15.0",
                "vlm_event_agreement_min = 0.9",
            ] {
                assert_eq!(failed_check(&report, rule), ["same_clock_mode"]);
            }
        }
    }

    #[test]
    fn a_drop_rule_has_no_data_in_a_deterministic_run() {
        let report = diff_after_sql(DETERMINISTIC, DETERMINISTIC);
        assert_eq!(failed_check(&report, DROP_RULE), ["drop_rate_max"]);
        assert!(gate(&report, "latency_p95_pct_increase = 15.0"));
    }

    #[test]
    fn run_files_from_older_versions_still_open() {
        let old = "
            CREATE TABLE r (run_id TEXT PRIMARY KEY, model_name TEXT, model_version TEXT,
                runtime TEXT, clock_mode TEXT, video_uri TEXT, video_sha256 TEXT,
                hardware_info TEXT, config_json TEXT, created_at TEXT);
            INSERT INTO r SELECT * EXCLUDE (clip, status, tool_version, build_profile, model_sha256, group_id, source_width, source_height, frame_width, frame_height) FROM runs;
            DROP TABLE runs;
            ALTER TABLE r RENAME TO runs;
            ALTER TABLE vlm_events DROP COLUMN tokens_in;
            ALTER TABLE vlm_events DROP COLUMN cached_tokens;
            DROP TABLE frame_errors;";
        let report = diff_after_sql(old, "");
        assert_eq!(report.baseline.complete, None);
        assert_eq!(report.candidate.complete, Some(true));
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert!(gate(&report, "drop_rate_max = 0.1"));

        // Adding a run to an old file must not make the old run look unfinished.
        let db = TempDb::new();
        db.add_run("1", "video", 10.0, &["x"]);
        Connection::open(&db.0).unwrap().execute_batch(old).unwrap();
        db.add_run("2", "video", 10.0, &["x"]);
        let status: Vec<Option<String>> = Connection::open(&db.0)
            .unwrap()
            .prepare("SELECT status FROM runs ORDER BY run_id")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(status, [None, Some("complete".to_string())]);
    }

    /// Labels one person per x position from frame 0, in original pixels (twice the frame size).
    fn person_labels(xs: &[f32]) -> Labels {
        use crate::labels::{Ignore, LabelBox, LabelFrame};
        let frame = |x: &f32| LabelFrame {
            size: None,
            boxes: vec![LabelBox {
                class_name: "person".to_string(),
                xyxy: [x * 2.0, 0.0, (x + 40.0) * 2.0, 80.0],
                ignore: Ignore::No,
                track_id: Some(1),
            }],
        };
        Labels {
            classes: BTreeSet::from(["person".to_string()]),
            frames: xs
                .iter()
                .map(frame)
                .enumerate()
                .map(|(i, f)| (i as i64, f))
                .collect(),
        }
    }

    fn diff_labeled(base: &TempDb, cand: &TempDb, labels: &Labels) -> DiffReport {
        let mut report = compute_diff(&base.0, &cand.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        report.add_labels(&base.0, &cand.0, labels).unwrap();
        report
    }

    #[test]
    fn labels_reach_the_report_and_the_gate() {
        let good = TempDb::with_boxes("person", &[0.0, 10.0, 20.0, 30.0]);
        // Finds half of them and invents two more.
        let bad = TempDb::with_boxes("person", &[0.0, 10.0, 500.0, 500.0]);
        let report = diff_labeled(&good, &bad, &person_labels(&[0.0, 10.0, 20.0, 30.0]));

        let acc = report.accuracy.as_ref().unwrap();
        assert_eq!((acc.frames_labeled, acc.frames_scored), (4, 4));
        assert_eq!(
            (acc.baseline.recall, acc.baseline.precision),
            (Some(1.0), Some(1.0))
        );
        assert_eq!(
            (acc.candidate.recall, acc.candidate.precision),
            (Some(0.5), Some(0.5))
        );
        for name in ["recall", "precision"] {
            assert_eq!(
                report.deltas.iter().find(|d| d.name == name).unwrap().delta,
                Some(-0.5)
            );
        }

        for rule in ["recall_min", "precision_min"] {
            assert!(gate(&report, &format!("{rule} = 0.5")));
            assert_eq!(failed_check(&report, &format!("{rule} = 0.6")), [rule]);
        }
        for rule in ["recall_decrease_max", "precision_decrease_max"] {
            assert!(gate(&report, &format!("{rule} = 0.5")));
            assert_eq!(failed_check(&report, &format!("{rule} = 0.1")), [rule]);
        }
    }

    /// Cars on ten frames, and people on the first two.
    fn car_and_person_labels() -> Labels {
        let mut labels = person_labels(&[0.0; 10]);
        for (idx, frame) in &mut labels.frames {
            let mut person = frame.boxes[0].clone();
            frame.boxes[0].class_name = "car".to_string();
            if *idx < 2 {
                person.xyxy = [200.0, 0.0, 280.0, 80.0];
                frame.boxes.push(person);
            }
        }
        labels.classes.insert("car".to_string());
        labels
    }

    #[test]
    fn class_rules_catch_a_rare_class_that_the_totals_hide() {
        let run = |people: &[f32]| {
            let db = TempDb::with_boxes("car", &[0.0; 10]);
            db.add_boxes("person", people);
            db
        };
        let labels = car_and_person_labels();
        // Misses one of the two people, out of twelve objects.
        let report = diff_labeled(&run(&[100.0; 2]), &run(&[100.0]), &labels);
        assert!(gate(&report, "recall_min = 0.9\nrecall_decrease_max = 0.1"));
        assert!(gate(
            &report,
            "class_recall_min = 0.5\nclass_recall_decrease_max = 0.5"
        ));
        for rule in ["class_recall_min = 0.6", "class_recall_decrease_max = 0.4"] {
            assert_eq!(
                failed_check(&report, rule),
                [rule.split(' ').next().unwrap()]
            );
        }
        let result = evaluate_gate(&report, &toml::from_str("class_recall_min = 0.6").unwrap());
        let check = result
            .checks
            .iter()
            .find(|c| c.rule == "class_recall_min")
            .unwrap();
        assert_eq!(
            (check.actual, check.worst.as_deref()),
            (Some(0.5), Some("person, 2 labeled"))
        );

        // One of its three people isn't there.
        let report = diff_labeled(&run(&[100.0; 2]), &run(&[100.0; 4]), &labels);
        assert!(gate(
            &report,
            "precision_min = 0.8\nclass_precision_min = 0.5\nclass_precision_decrease_max = 0.5"
        ));
        for rule in [
            "class_precision_min = 0.6",
            "class_precision_decrease_max = 0.4",
        ] {
            assert_eq!(
                failed_check(&report, rule),
                [rule.split(' ').next().unwrap()]
            );
        }
    }

    #[test]
    fn a_class_only_the_candidate_invents_is_a_precision_decrease() {
        // Nobody is labeled, and the baseline rightly finds nobody.
        let mut labels = person_labels(&[0.0; 10]);
        labels
            .frames
            .values_mut()
            .for_each(|f| f.boxes[0].class_name = "car".to_string());
        labels.classes.insert("car".to_string());
        let (good, bad) = (
            TempDb::with_boxes("car", &[0.0; 10]),
            TempDb::with_boxes("car", &[0.0; 10]),
        );
        bad.add_boxes("person", &[100.0]);
        let report = diff_labeled(&good, &bad, &labels);
        let rule = "class_precision_decrease_max = 0.5";
        assert_eq!(
            failed_check(&report, rule),
            ["class_precision_decrease_max"]
        );
        assert!(gate(&diff_labeled(&bad, &good, &labels), rule));
        assert!(
            gate(&report, "class_recall_min = 1.0"),
            "a class without labels has no recall"
        );
    }

    #[test]
    fn value_rules_catch_a_rare_answer_that_accuracy_hides() {
        let reply = |hazard: bool| format!(r#"{{"hazard": {hazard}, "count": 1}}"#);
        let (yes, no) = (reply(true), reply(false));
        let right: Vec<&str> = (0..10)
            .map(|i| if i < 2 { yes.as_str() } else { no.as_str() })
            .collect();
        let want: Vec<_> = right
            .iter()
            .enumerate()
            .map(|(i, r)| (i as i64, serde_json::from_str(r).unwrap()))
            .collect();
        let score = |cand: &[&str]| {
            let (a, b) = vlm_runs(&right, cand);
            let mut report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
            report.add_answers(&a.0, &b.0, &answers(&want)).unwrap();
            report
        };
        // Never says there's a hazard, or always does.
        for (cand, worst) in [
            (&no, "hazard = true, 2 frames"),
            (&yes, "hazard = false, 8 frames"),
        ] {
            let report = score(&[cand.as_str(); 10]);
            for rule in [
                "answer_value_recall_min = 0.1",
                "answer_value_recall_decrease_max = 0.9",
            ] {
                let name = rule.split(' ').next().unwrap();
                assert_eq!(failed_check(&report, rule), [name]);
                let result = evaluate_gate(&report, &toml::from_str(rule).unwrap());
                let check = result.checks.iter().find(|c| c.rule == name).unwrap();
                assert_eq!(check.worst.as_deref(), Some(worst));
            }
        }
        assert!(gate(
            &score(&[no.as_str(); 10]),
            "answer_accuracy_min = 0.9"
        ));
        assert!(gate(
            &score(&right),
            "answer_value_recall_min = 1.0\nanswer_value_recall_decrease_max = 0.0"
        ));
        // Without expected answers there's nothing to go by.
        assert!(!gate(
            &diff_runs("video", &[&yes], &[&yes], &[]),
            "answer_value_recall_min = 0.0"
        ));
    }

    #[test]
    fn average_precision_reaches_the_report_and_the_gate() {
        // Both find the first two people and invent the other two. Only the scores differ.
        let xs = [0.0, 10.0, 500.0, 500.0];
        let run = |score: &str, threshold: f64| {
            let db = TempDb::with_boxes("person", &xs);
            let sql = format!(
                "UPDATE detections SET score = {score};
                 UPDATE runs SET config_json = '{{\"runner\": {{\"conf_threshold\": {threshold}}}}}'"
            );
            Connection::open(&db.0)
                .unwrap()
                .execute_batch(&sql)
                .unwrap();
            db
        };
        let labels = person_labels(&[0.0, 10.0, 20.0, 30.0]);
        let good = run("0.9 - frame_idx * 0.1", 0.25);
        let bad = run("0.1 + frame_idx * 0.1", 0.25);
        let report = diff_labeled(&good, &bad, &labels);
        let acc = report.accuracy.as_ref().unwrap();
        assert_eq!(acc.baseline.recall, acc.candidate.recall);
        // Half the objects are found, so 51 of 101 recall levels count.
        let half = 51.0 / 101.0;
        let [b, c] =
            [&acc.baseline, &acc.candidate].map(|a| a.average_precision.as_ref().unwrap().map50);
        assert!(
            (b - half).abs() < 1e-9 && (c - half / 2.0).abs() < 1e-9,
            "{b} {c}"
        );
        assert!(!report.warnings.iter().any(|w| w.contains("conf_threshold")));
        for (rule, pass, fail) in [
            ("map50_min", 0.25, 0.26),
            ("map50_decrease_max", 0.26, 0.25),
            ("map50_95_min", 0.25, 0.26),
            ("map50_95_decrease_max", 0.26, 0.25),
        ] {
            assert!(gate(&report, &format!("{rule} = {pass}")), "{rule}");
            assert_eq!(failed_check(&report, &format!("{rule} = {fail}")), [rule]);
        }

        // A custom model that doesn't report scores has 1.0 everywhere.
        let report = diff_labeled(&good, &run("1.0", 0.25), &labels);
        for rule in [
            "map50_min = 0.0",
            "map50_decrease_max = 1.0",
            "map50_95_min = 0.0",
            "map50_95_decrease_max = 1.0",
        ] {
            assert_eq!(
                failed_check(&report, rule),
                [rule.split(' ').next().unwrap()]
            );
        }
    }

    #[test]
    fn a_changed_track_id_reaches_the_report_and_the_gate() {
        let xs = [0.0, 10.0, 20.0, 30.0];
        let (good, bad) = (
            TempDb::with_boxes("person", &xs),
            TempDb::with_boxes("person", &xs),
        );
        let sql = |s: &str| Connection::open(&bad.0).unwrap().execute_batch(s).unwrap();
        sql("UPDATE detections SET track_id = 2 WHERE frame_idx >= 2");
        let report = diff_labeled(&good, &bad, &person_labels(&xs));
        // The boxes are right, so nothing else can tell.
        assert_eq!(
            report.accuracy.as_ref().unwrap().candidate.recall,
            Some(1.0)
        );
        let delta = |name: &str| report.deltas.iter().find(|d| d.name == name).unwrap().delta;
        assert_eq!(
            (delta("idf1"), delta("id_switches")),
            (Some(-0.5), Some(1.0))
        );
        for (rule, pass, fail) in [
            ("idf1_min", 0.5, 0.6),
            ("idf1_decrease_max", 0.5, 0.4),
            ("id_switches_increase_max", 1.0, 0.0),
        ] {
            assert!(gate(&report, &format!("{rule} = {pass:?}")));
            assert_eq!(failed_check(&report, &format!("{rule} = {fail:?}")), [rule]);
        }

        // A run without track IDs has nothing to score.
        sql("UPDATE detections SET track_id = NULL");
        let report = diff_labeled(&good, &bad, &person_labels(&xs));
        for rule in [
            "idf1_min = 0.0",
            "idf1_decrease_max = 1.0",
            "id_switches_increase_max = 9.0",
        ] {
            assert_eq!(
                failed_check(&report, rule),
                [rule.split(' ').next().unwrap()]
            );
        }
    }

    #[test]
    fn label_rules_fail_without_labels() {
        let [a, b] = [(); 2].map(|_| TempDb::with_boxes("person", &[0.0]));
        let report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        for rule in [
            "recall_min",
            "precision_min",
            "recall_decrease_max",
            "precision_decrease_max",
        ] {
            assert_eq!(failed_check(&report, &format!("{rule} = 0.0")), [rule]);
        }
    }

    #[test]
    fn label_problems_warn() {
        let db = TempDb::with_boxes("human", &[0.0, 10.0]);
        let report = diff_labeled(&db, &db, &person_labels(&[0.0, 10.0]));
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("person") && w.contains("--label-class")),
            "{:?}",
            report.warnings
        );

        let mut late = person_labels(&[0.0]);
        let frame = late.frames.remove(&0).unwrap();
        late.frames.insert(500, frame);
        let report = diff_labeled(&db, &db, &late);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("no labeled frames")),
            "{:?}",
            report.warnings
        );
        assert!(!gate(&report, "recall_min = 0.0"));
    }

    #[test]
    fn the_class_filter_applies_to_labels() {
        let db = TempDb::with_boxes("person", &[0.0]);
        let mut labels = person_labels(&[0.0]);
        labels.classes.insert("car".to_string());
        let mut car = labels.frames[&0].boxes[0].clone();
        car.class_name = "car".to_string();
        labels.frames.get_mut(&0).unwrap().boxes.push(car);
        let only = ["person".to_string()];
        let mut report = compute_diff(&db.0, &db.0, 1000.0, &VlmMatch::default(), &only).unwrap();
        report.add_labels(&db.0, &db.0, &labels).unwrap();
        assert_eq!(report.accuracy.unwrap().candidate.recall, Some(1.0));
    }

    #[test]
    fn det_agreement_allows_for_different_frame_sizes() {
        let xs = [0.0, 10.0, 20.0];
        let agreement = |base_sql: &str, cand_sql: &str| {
            let (a, b) = (
                TempDb::with_boxes("person", &xs),
                TempDb::with_boxes("person", &xs),
            );
            for (db, sql) in [(&a, base_sql), (&b, cand_sql)] {
                Connection::open(&db.0).unwrap().execute_batch(sql).unwrap();
            }
            let report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
            (report.detection_agreement.agreement, report.warnings)
        };
        // Frames are 100x40 from a 200x80 video. These hold the same objects at another size.
        let stretched = "UPDATE runs SET frame_width = 300, frame_height = 80;
            UPDATE detections SET x1 = x1 * 3, x2 = x2 * 3, y1 = y1 * 2, y2 = y2 * 2;";
        let old_full_size = "UPDATE runs SET frame_width = NULL;
            UPDATE detections SET x1 = x1 * 2, x2 = x2 * 2, y1 = y1 * 2, y2 = y2 * 2;";
        for (base, cand) in [("", stretched), (stretched, ""), (old_full_size, stretched)] {
            assert_eq!(
                agreement(base, cand),
                (Some(1.0), vec![]),
                "{base} / {cand}"
            );
        }

        // Older files that resized frames don't say from what, so only equal settings compare.
        let old = |w: u32| {
            format!("UPDATE runs SET frame_width = NULL, config_json = '{{\"target_width\": {w}}}'")
        };
        assert_eq!(agreement(&old(100), &old(100)), (Some(1.0), vec![]));
        for (base, cand) in [(old(100), old(50)), (old(100), String::new())] {
            let (_, warnings) = agreement(&base, &cand);
            assert!(
                warnings.iter().any(|w| w.contains("frame size")),
                "{warnings:?}"
            );
        }
    }

    #[test]
    fn resized_runs_without_a_recorded_size_cant_be_scored() {
        let db = TempDb::with_boxes("person", &[0.0]);
        let sql = |s: &str| Connection::open(&db.0).unwrap().execute_batch(s).unwrap();
        sql("UPDATE runs SET frame_width = NULL, config_json = '{\"target_width\": 100}'");
        let mut report = compute_diff(&db.0, &db.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        let err = report
            .add_labels(&db.0, &db.0, &person_labels(&[0.0]))
            .unwrap_err();
        assert!(err.to_string().contains("record it again"), "{err}");
        // Without resizing, detections are already in original pixels.
        sql(
            "UPDATE runs SET config_json = '{\"target_width\": null}'; UPDATE detections SET x2 = 80, y2 = 80",
        );
        report
            .add_labels(&db.0, &db.0, &person_labels(&[0.0]))
            .unwrap();
        assert_eq!(report.accuracy.unwrap().candidate.recall, Some(1.0));
    }

    /// One run per latency, all in the same group.
    fn repeated(latencies: &[f64]) -> TempDb {
        let db = TempDb::new();
        for (i, ms) in latencies.iter().enumerate() {
            db.add_repeat("g", &i.to_string(), "video", *ms, &["x"]);
        }
        db
    }

    fn diff_repeated(base: &[f64], cand: &[f64]) -> DiffReport {
        compute_diff(
            &repeated(base).0,
            &repeated(cand).0,
            1000.0,
            &VlmMatch::default(),
            &[],
        )
        .unwrap()
    }

    fn latency_check(report: &DiffReport) -> GateCheck {
        let rules = toml::from_str("latency_p95_pct_increase = 15.0").unwrap();
        evaluate_gate(report, &rules).checks.remove(0)
    }

    #[test]
    fn repeated_runs_are_averaged() {
        let report = diff_repeated(&[10.0, 40.0], &[20.0]);
        assert_eq!((report.baseline.runs, report.candidate.runs), (2, 1));
        assert_eq!(report.baseline.per_run.latency_p95_ms, [40.0, 10.0]);
        assert!((report.baseline.latency_p95_ms.unwrap() - 20.0).abs() < 1e-9);
        assert_eq!(report.baseline.frames_total, 10);
        assert!(report.deltas.iter().all(|d| d.noise.is_none()));
    }

    #[test]
    fn only_the_latest_group_in_a_file_is_used() {
        let db = repeated(&[500.0, 500.0, 500.0]);
        db.add_repeat("h", "8", "video", 10.0, &[]);
        db.add_repeat("h", "9", "video", 10.0, &[]);
        let report = compute_diff(&db.0, &db.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert_eq!(report.baseline.runs, 2);
        assert!((report.baseline.latency_p95_ms.unwrap() - 10.0).abs() < 1e-9);
        assert_eq!(report.worst_windows[0].baseline_p95_ms, Some(10.0));
    }

    #[test]
    fn latency_over_the_limit_passes_only_if_it_is_within_noise() {
        // Both are about 20% slower on average.
        let check = latency_check(&diff_repeated(
            &[100.0, 150.0, 100.0],
            &[120.0, 180.0, 120.0],
        ));
        assert!(
            check.passed && check.within_noise && check.actual.unwrap() > 15.0,
            "{check:?}"
        );
        let check = latency_check(&diff_repeated(
            &[100.0, 101.0, 102.0],
            &[120.0, 121.0, 122.0],
        ));
        assert!(!check.passed && !check.within_noise, "{check:?}");
    }

    #[test]
    fn noise_does_not_excuse_more_than_twice_the_limit() {
        // About 46% slower against a limit of 15%.
        let report = diff_repeated(&[100.0, 102.0, 98.0], &[125.0, 130.0, 190.0]);
        let check = latency_check(&report);
        assert!(!check.passed && check.within_noise, "{check:?}");
    }

    #[test]
    fn two_runs_are_too_few_to_excuse_a_slowdown() {
        let check = latency_check(&diff_repeated(&[100.0, 150.0], &[120.0, 180.0]));
        assert!(!check.passed && !check.within_noise, "{check:?}");
    }

    #[test]
    fn a_change_under_the_limit_is_not_marked_as_noise() {
        let check = latency_check(&diff_repeated(
            &[100.0, 101.0, 102.0],
            &[100.0, 101.0, 102.0],
        ));
        assert!(check.passed && !check.within_noise, "{check:?}");
    }

    /// One run of a person on every frame per item, latest first. `false` finds nothing.
    fn person_repeats(finds: &[bool]) -> TempDb {
        let db = TempDb::with_boxes("person", &[0.0; 10]);
        let conn = Connection::open(&db.0).unwrap();
        for (i, finds) in finds.iter().enumerate().skip(1) {
            let copy = |table: &str, change: &str| {
                format!(
                    "INSERT INTO {table} SELECT * REPLACE ('r{i}' AS run_id{change}) FROM {table} WHERE run_id = '1';"
                )
            };
            conn.execute_batch(&copy("runs", &format!(", '0{i}' AS created_at")))
                .unwrap();
            conn.execute_batch(&copy("frame_events", "")).unwrap();
            if *finds {
                conn.execute_batch(&copy("detections", "")).unwrap();
            }
        }
        if !finds[0] {
            conn.execute_batch("DELETE FROM detections WHERE run_id = '1'")
                .unwrap();
        }
        conn.execute_batch("UPDATE runs SET group_id = 'g'")
            .unwrap();
        db
    }

    #[test]
    fn quality_scores_average_every_repeat() {
        let good = person_repeats(&[true, true]);
        // The latest run is fine, but two of four found nothing.
        let flaky = person_repeats(&[true, false, false, true]);
        let report = diff_labeled(&good, &flaky, &person_labels(&[0.0; 10]));
        let delta = |name: &str| report.deltas.iter().find(|d| d.name == name).unwrap();
        for name in ["det_agreement", "recall"] {
            assert_eq!(delta(name).candidate, Some(0.5), "{name}");
            assert_eq!(delta(name).candidate_range, Some((0.0, 1.0)), "{name}");
        }
        assert_eq!(delta("detections_total").candidate, Some(5.0));
        for (rule, pass, fail) in [
            ("det_agreement_min", 0.5, 0.6),
            ("recall_min", 0.5, 0.6),
            ("recall_decrease_max", 0.5, 0.4),
            ("class_recall_min", 0.5, 0.6),
            ("class_recall_decrease_max", 0.5, 0.4),
        ] {
            assert!(gate(&report, &format!("{rule} = {pass}")), "{rule}");
            assert_eq!(failed_check(&report, &format!("{rule} = {fail}")), [rule]);
        }
        // Precision has no data in the runs that found nothing.
        assert_eq!(
            failed_check(&report, "precision_min = 0.0"),
            ["precision_min"]
        );

        let same = diff_labeled(
            &good,
            &person_repeats(&[true, true, true]),
            &person_labels(&[0.0; 10]),
        );
        assert!(gate(
            &same,
            "recall_min = 1.0\ndet_agreement_min = 1.0\nclass_precision_min = 1.0"
        ));
        assert!(same.deltas.iter().all(|d| d.candidate_range.is_none()));
    }

    #[test]
    fn answers_from_every_repeat_count() {
        let (a, b) = (TempDb::new(), TempDb::new());
        a.add_run("1", "video", 10.0, &["yes"; 10]);
        for (i, text) in ["no", "yes"].iter().enumerate() {
            b.add_repeat("g", &(i + 1).to_string(), "video", 10.0, &[*text; 10]);
        }
        let mut report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        let want: Vec<_> = (0..10).map(|i| (i, Value::from("yes"))).collect();
        report.add_answers(&a.0, &b.0, &answers(&want)).unwrap();
        for rule in [
            "vlm_event_agreement_min",
            "answer_accuracy_min",
            "answer_value_recall_min",
        ] {
            assert!(gate(&report, &format!("{rule} = 0.5")), "{rule}");
            assert_eq!(failed_check(&report, &format!("{rule} = 0.6")), [rule]);
        }
    }

    #[test]
    fn frames_missing_from_any_repeat_count() {
        let good = person_repeats(&[true, true]);
        for (sql, failed) in [
            (
                drop_frames("frame_idx >= 4 AND run_id = 'r1'"),
                "compared_frames_min",
            ),
            (
                "DELETE FROM frame_events WHERE frame_idx = 9 AND run_id = 'r1'".to_string(),
                "same_frames",
            ),
        ] {
            let bad = person_repeats(&[true, true]);
            Connection::open(&bad.0)
                .unwrap()
                .execute_batch(&sql)
                .unwrap();
            let report = compute_diff(&good.0, &bad.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
            assert_eq!(failed_check(&report, "det_agreement_min = 0.0"), [failed]);
        }
    }

    #[test]
    fn quality_rules_need_a_minimum_number_of_frames() {
        let failed = |report: &DiffReport, rules: &str| -> Vec<(String, Option<f64>)> {
            let checks = evaluate_gate(report, &toml::from_str(rules).unwrap()).checks;
            checks
                .into_iter()
                .filter(|c| !c.passed)
                .map(|c| (c.rule, c.actual))
                .collect()
        };
        let too_few = |n: f64| vec![("scored_frames_min".to_string(), Some(n))];
        let run = || TempDb::with_boxes("person", &[0.0; 10]);
        // Ten frames were compared, but only two of them have labels.
        let report = diff_labeled(&run(), &run(), &person_labels(&[0.0; 2]));
        assert_eq!(failed(&report, "det_agreement_min = 0.9"), []);
        assert_eq!(failed(&report, "recall_min = 0.9"), too_few(2.0));
        assert_eq!(
            failed(&report, "recall_min = 0.9\nscored_frames_min = 2"),
            []
        );
        assert_eq!(
            failed(&report, "det_agreement_min = 0.9\nscored_frames_min = 11"),
            too_few(10.0)
        );
        assert_eq!(
            failed(&report, "drop_rate_max = 0.1"),
            [],
            "not a quality rule"
        );

        let (a, b) = vlm_runs(&["yes"; 3], &["yes"; 3]);
        let report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        assert_eq!(
            failed(&report, "vlm_event_agreement_min = 0.9"),
            too_few(3.0)
        );
    }

    #[test]
    fn classes_and_values_under_the_minimum_are_named_but_not_judged() {
        let run = |people: &[f32]| {
            let db = TempDb::with_boxes("car", &[0.0; 10]);
            db.add_boxes("person", people);
            db
        };
        let check = |report: &DiffReport, rules: &str| {
            let checks = evaluate_gate(report, &rules_for_small_runs(rules)).checks;
            let rule = rules.split(' ').next().unwrap();
            checks.into_iter().find(|c| c.rule == rule).unwrap()
        };
        let report = diff_labeled(&run(&[100.0; 2]), &run(&[]), &car_and_person_labels());
        assert!(!check(&report, "class_recall_min = 0.9\nclass_objects_min = 2").passed);
        let c = check(&report, "class_recall_min = 0.9\nclass_objects_min = 3");
        assert!(c.passed && c.too_few == ["person, 2 labeled"], "{c:?}");
        // With every class left out, there's nothing to go by.
        assert_eq!(
            check(&report, "class_recall_min = 0.0\nclass_objects_min = 11").actual,
            None
        );

        // An invented class has no labels, so its detections count instead.
        let report = diff_labeled(&run(&[]), &run(&[500.0; 5]), &person_and_no_person_labels());
        let c = check(
            &report,
            "class_precision_decrease_max = 0.1\nclass_objects_min = 5",
        );
        assert!(
            !c.passed && c.worst.as_deref() == Some("person, 5 detected"),
            "{c:?}"
        );

        let (a, b) = vlm_runs(&["yes"; 10], &["yes"; 10]);
        let mut report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        let want: Vec<_> = (0..10)
            .map(|i| (i, Value::from(if i == 0 { "no" } else { "yes" })))
            .collect();
        report.add_answers(&a.0, &b.0, &answers(&want)).unwrap();
        assert!(!check(&report, "answer_value_recall_min = 0.9").passed);
        let c = check(
            &report,
            "answer_value_recall_min = 0.9\nanswer_value_frames_min = 2",
        );
        assert!(
            c.passed && c.too_few == ["(text) = \"no\", 1 frames"],
            "{c:?}"
        );
    }

    /// Cars on ten frames. People were looked for, but there are none.
    fn person_and_no_person_labels() -> Labels {
        let mut labels = car_and_person_labels();
        labels.frames.values_mut().for_each(|f| f.boxes.truncate(1));
        labels
    }

    #[test]
    fn problems_in_any_repeated_run_count() {
        for (sql, rule) in [
            (
                "UPDATE runs SET status = 'running' WHERE run_id = '0'",
                "complete_runs",
            ),
            (
                "UPDATE frame_events SET latency_ms = NULL WHERE run_id = '0' AND frame_idx = 3;
                 INSERT INTO frame_errors VALUES ('0', 3, 99.0, 'boom')",
                "error_rate_max",
            ),
        ] {
            let db = repeated(&[10.0, 10.0]);
            Connection::open(&db.0).unwrap().execute_batch(sql).unwrap();
            let good = repeated(&[10.0, 10.0]);
            let report = compute_diff(&good.0, &db.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
            assert_eq!(failed_check(&report, "drop_rate_max = 0.1"), [rule]);
        }
    }

    #[test]
    fn drops_are_averaged_and_failures_are_pooled() {
        let db = repeated(&[10.0, 10.0]);
        Connection::open(&db.0)
            .unwrap()
            .execute_batch(
                "UPDATE frame_events SET dropped = true, deadline_missed = true
                 WHERE run_id = '0' AND frame_idx < 4;
                 UPDATE frame_events SET latency_ms = NULL WHERE run_id = '1' AND frame_idx = 3;
                 INSERT INTO frame_errors VALUES ('1', 3, 99.0, 'boom')",
            )
            .unwrap();
        let run = compute_diff(&db.0, &db.0, 1000.0, &VlmMatch::default(), &[])
            .unwrap()
            .candidate;
        assert_eq!(run.drop_rate, 0.2);
        assert!((run.deadline_miss_rate - 0.2).abs() < 1e-9);
        assert_eq!((run.frames_failed, run.error_rate), (1, 1.0 / 16.0));
    }

    fn cached(tokens: i64) -> String {
        format!("UPDATE vlm_events SET tokens_in = 1000, cached_tokens = {tokens}")
    }

    #[test]
    fn different_cache_use_warns_and_fails_latency_rules_only() {
        let latency_rules = [
            "latency_p95_pct_increase = 15.0",
            "deadline_miss_rate_max = 0.1",
            "vlm_ttft_p95_ms_max = 800.0",
        ];
        for (base, cand) in [(20, 990), (990, 20)] {
            let report = diff_after_sql(&cached(base), &cached(cand));
            assert!(
                report.warnings.iter().any(|w| w.contains("cache")),
                "{:?}",
                report.warnings
            );
            for rule in latency_rules {
                assert_eq!(failed_check(&report, rule), ["vlm_cache_match"]);
            }
            assert!(gate(&report, "vlm_event_agreement_min = 0.9"));
        }
    }

    #[test]
    fn similar_cache_use_passes_but_mostly_cached_runs_warn() {
        // A long shared system prompt is cached in both runs, which is a fair comparison.
        let report = diff_after_sql(&cached(400), &cached(420));
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert!(gate(&report, "latency_p95_pct_increase = 15.0"));

        let report = diff_after_sql(&cached(990), &cached(990));
        assert!(
            report.warnings.iter().any(|w| w.contains("cache")),
            "{:?}",
            report.warnings
        );
        assert!(gate(&report, "latency_p95_pct_increase = 15.0"));
    }

    /// One run per share of the prompt that was cached, in tokens out of 1000, all in the same group.
    fn repeated_with_cache(tokens: &[i64]) -> TempDb {
        let db = repeated(&vec![10.0; tokens.len()]);
        for (i, n) in tokens.iter().enumerate() {
            let sql = format!("{} WHERE run_id LIKE '%{i}'", cached(*n));
            Connection::open(&db.0)
                .unwrap()
                .execute_batch(&sql)
                .unwrap();
        }
        db
    }

    #[test]
    fn repeats_that_used_the_cache_differently_fail_latency_rules_only() {
        let report = |base: &[i64], cand: &[i64]| {
            let (a, b) = (repeated_with_cache(base), repeated_with_cache(cand));
            compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap()
        };
        // The server saw every frame for the first time in the first run only. Both sides have the
        // same average, so comparing those isn't enough.
        let first_run_cold = report(&[30, 990, 990], &[30, 990, 990]);
        assert_eq!(
            first_run_cold.baseline.vlm_cached_token_shares,
            [0.99, 0.99, 0.03]
        );
        let warning = first_run_cold
            .warnings
            .iter()
            .find(|w| w.contains("cache"))
            .unwrap();
        assert!(
            warning.contains("baseline=3% to 99%") && warning.contains("isn't comparable"),
            "{warning}"
        );
        for rule in [
            "latency_p95_pct_increase = 15.0",
            "vlm_ttft_p95_ms_max = 800.0",
        ] {
            assert_eq!(failed_check(&first_run_cold, rule), ["vlm_cache_match"]);
        }
        assert!(gate(&first_run_cold, "vlm_event_agreement_min = 0.9"));
        // One side is enough.
        assert_eq!(
            failed_check(
                &report(&[30, 30], &[30, 300]),
                "vlm_ttft_p95_ms_max = 800.0"
            ),
            ["vlm_cache_match"]
        );
        // The server was restarted before every run.
        let restarted = report(&[30, 30, 30], &[90, 90, 90]);
        assert!(gate(&restarted, "latency_p95_pct_increase = 15.0"));
        assert!(
            !restarted.warnings.iter().any(|w| w.contains("cache")),
            "{:?}",
            restarted.warnings
        );
    }

    #[test]
    fn score_rules_give_the_baselines_score_too() {
        // The baseline is right on 4 of 10 frames, and the candidate on 6.
        let replies = |n: usize| {
            (0..10)
                .map(|i| if i < n { "yes" } else { "no" })
                .collect::<Vec<_>>()
        };
        let (a, b) = vlm_runs(&replies(4), &replies(6));
        let mut report = compute_diff(&a.0, &b.0, 1000.0, &VlmMatch::default(), &[]).unwrap();
        let want: Vec<_> = (0..10).map(|i| (i, Value::from("yes"))).collect();
        report.add_answers(&a.0, &b.0, &answers(&want)).unwrap();
        let check = |report: &DiffReport, rule: &str| {
            let checks =
                evaluate_gate(report, &rules_for_small_runs(&format!("{rule} = 0.9"))).checks;
            checks.into_iter().find(|c| c.rule == rule).unwrap()
        };
        for rule in ["answer_accuracy_min", "answer_value_recall_min"] {
            let c = check(&report, rule);
            assert_eq!((c.baseline, c.actual), (Some(0.4), Some(0.6)), "{rule}");
        }
        for rule in [
            "answer_accuracy_decrease_max",
            "answer_value_recall_decrease_max",
        ] {
            let c = check(&report, rule);
            assert_eq!(c.baseline, Some(0.4), "{rule}");
            assert!(
                (c.actual.unwrap() - -0.2).abs() < 1e-12,
                "{rule}: {:?}",
                c.actual
            );
        }
        // Agreement compares the two runs with each other, so it has no baseline score.
        assert_eq!(check(&report, "vlm_event_agreement_min").baseline, None);

        let (half, all) = (
            TempDb::with_boxes("person", &[0.0; 5]),
            TempDb::with_boxes("person", &[0.0; 10]),
        );
        let report = diff_labeled(&half, &all, &person_labels(&[0.0; 10]));
        for rule in ["recall_min", "class_recall_min"] {
            let c = check(&report, rule);
            assert_eq!((c.baseline, c.actual), (Some(0.5), Some(1.0)), "{rule}");
        }
        for rule in ["recall_decrease_max", "class_recall_decrease_max"] {
            let c = check(&report, rule);
            assert_eq!((c.baseline, c.actual), (Some(0.5), Some(-0.5)), "{rule}");
        }
    }

    #[test]
    fn checks_that_arent_in_the_rules_file_are_marked() {
        let report = diff_after_sql(&cached(20), &cached(20));
        let own = |rules: &str| -> Vec<String> {
            let checks = evaluate_gate(&report, &toml::from_str(rules).unwrap()).checks;
            assert!(
                checks
                    .iter()
                    .any(|c| c.built_in && c.rule == "complete_runs")
            );
            checks
                .into_iter()
                .filter(|c| !c.built_in)
                .map(|c| c.rule)
                .collect()
        };
        assert_eq!(
            own("latency_p95_pct_increase = 15.0"),
            ["latency_p95_pct_increase"]
        );
        assert_eq!(
            own("vlm_event_agreement_min = 0.9"),
            ["vlm_event_agreement_min"]
        );
        let all = "error_rate_max = 0.1\ncompared_frames_min = 0.5\nscored_frames_min = 5\nvlm_event_agreement_min = 0.9";
        assert_eq!(own(all).len(), 4);
        // Failed frames are checked even without a rule.
        let failed = diff_after_sql("", ONE_FAILED_FRAME);
        let checks = evaluate_gate(
            &failed,
            &toml::from_str("latency_p95_pct_increase = 15.0").unwrap(),
        )
        .checks;
        assert!(
            checks
                .iter()
                .find(|c| c.rule == "error_rate_max")
                .unwrap()
                .built_in
        );
    }

    /// The fixtures are too short for the default minimum.
    fn rules_for_small_runs(rules: &str) -> GateThresholds {
        let mut rules: GateThresholds = toml::from_str(rules).unwrap();
        rules.scored_frames_min.get_or_insert(0);
        rules
    }

    fn gate(report: &DiffReport, toml_rules: &str) -> bool {
        evaluate_gate(report, &rules_for_small_runs(toml_rules)).passed
    }

    #[test]
    fn gate_fails_when_a_configured_metric_is_missing() {
        let report = diff_runs("video", &["clear"], &[], &[]);
        assert!(!gate(&report, "vlm_ttft_p95_ms_max = 800.0"));
        assert!(!gate(&report, "vlm_event_agreement_min = 0.8"));
        assert!(!gate(&report, "track_frag_rate_increase = 0.1"));
    }

    #[test]
    fn the_gate_says_whether_any_rule_judges_quality() {
        let report = diff_runs("video", &["clear"], &["clear"], &[]);
        let checked =
            |rules: &str| evaluate_gate(&report, &toml::from_str(rules).unwrap()).quality_checked;
        assert!(!checked(""));
        // These settings only support other rules, so they don't judge anything themselves.
        assert!(!checked(
            "latency_p95_pct_increase = 15.0\ndrop_rate_max = 0.1\nerror_rate_max = 0.1\ncompared_frames_min = 0.9\nscored_frames_min = 5"
        ));
        for rule in [
            "det_agreement_min = 0.9",
            "class_recall_min = 0.5",
            "answer_accuracy_min = 0.9",
            "vlm_event_agreement_min = 0.9",
        ] {
            assert!(checked(rule), "{rule}");
        }
    }

    #[test]
    fn gate_fails_when_no_rules_are_configured() {
        assert!(!gate(&diff_runs("video", &[], &[], &[]), ""));
    }

    #[test]
    fn gate_fails_on_video_mismatch_unless_allowed() {
        let report = diff_runs("other", &[], &[], &[]);
        assert!(!gate(&report, "drop_rate_max = 0.1"));
        assert!(gate(
            &report,
            "drop_rate_max = 0.1\nallow_video_mismatch = true"
        ));
    }

    #[test]
    fn live_streams_never_count_as_the_same_video() {
        let live = "UPDATE runs SET video_sha256 = 'rtsp-live'";
        let report = diff_after_sql(live, live);
        assert!(
            report.warnings.iter().any(|w| w.contains("live stream")),
            "{:?}",
            report.warnings
        );
        let rule = "vlm_event_agreement_min = 0.9";
        assert_eq!(failed_check(&report, rule), ["same_video"]);
        assert!(gate(
            &report,
            &format!("{rule}\nallow_video_mismatch = true")
        ));
        assert!(gate(&diff_after_sql("", ""), rule));
    }

    #[test]
    fn hardware_from_older_files_is_compared_without_the_cpu() {
        let hardware = |name: &str| format!("UPDATE runs SET hardware_info = '{name}'");
        let failed = |a: &str, b: &str| {
            failed_check(
                &diff_after_sql(&hardware(a), &hardware(b)),
                "latency_p95_pct_increase = 15.0",
            )
        };
        assert!(failed("macos-aarch64", "macos-aarch64, Apple M3 Pro").is_empty());
        assert_eq!(
            failed("macos-aarch64, Apple M4", "macos-aarch64, Apple M3 Pro"),
            ["same_hardware"]
        );
    }

    #[test]
    fn gate_passes_when_every_rule_is_met() {
        let report = diff_runs("video", &["clear"], &["clear"], &[]);
        assert!(gate(
            &report,
            "latency_p95_pct_increase = 15.0\nvlm_event_agreement_min = 0.8"
        ));
    }

    #[test]
    fn misspelled_gate_rules_are_rejected() {
        assert!(toml::from_str::<GateThresholds>("drop_rate_maximum = 0.1").is_err());
    }
}
