use crate::clock::{ClockController, FrameAction};
use crate::config::{Clip, ClockMode, EvalConfig, RunnerConfig};
use crate::redact::hide_passwords;
use crate::runner::{Runner, build_runner};
use crate::schema::{FrameError, FrameEvent, RunMeta, WindowMetric};
use crate::store::{StoreWriter, latest_run};
use crate::video::{FfmpegVideoSource, VideoSource, sha256_file};
use anyhow::{Result, bail};
use chrono::Utc;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use uuid::Uuid;

/// A run gives up after this many failed frames in a row, since the server is probably down.
const MAX_CONSECUTIVE_FAILURES: u64 = 5;

/// The crate version, plus the git commit when built from a checkout.
pub const TOOL_VERSION: &str = env!("STREAMDIFF_VERSION");

pub const BUILD_PROFILE: &str = if cfg!(debug_assertions) {
    "debug"
} else {
    "release"
};

#[derive(Debug, Clone, Serialize)]
pub struct RunSummary {
    pub run_id: String,
    pub output_path: String,
    pub warmup_frames: u64,
    pub frames_total: u64,
    pub frames_processed: u64,
    /// Frames the runner chose not to run inference on (e.g. VLM frame sampling).
    pub frames_skipped: u64,
    pub frames_dropped: u64,
    /// Frames that failed, e.g. because the VLM request timed out.
    pub frames_failed: u64,
    pub first_error: Option<String>,
    pub deadline_misses: u64,
    pub latency_p50_ms: f64,
    pub latency_p95_ms: f64,
    pub detections_total: u64,
    pub vlm_events_total: u64,
}

#[derive(Default)]
struct WindowAcc {
    latencies: Vec<f64>,
    vlm_ttfts: Vec<f64>,
    vlm_totals: Vec<f64>,
    total: u64,
    dropped: u64,
    skipped: u64,
    failed: u64,
    missed: u64,
    detections: u64,
    vlm_events: u64,
}

/// `append` adds this run to the latest group in the file, as another run of the same setup.
///
/// If the config has clips, call this for each of them, with `append` for all but the first.
/// Every clip gets a freshly loaded model, so nothing carries over from the one before.
pub fn run_eval(
    cfg: &EvalConfig,
    clip: Option<&Clip>,
    out_path: &Path,
    append: bool,
) -> Result<RunSummary> {
    cfg.validate()?;
    if clip.is_none() && !cfg.clips.is_empty() {
        bail!("the config has several clips; say which one to run");
    }
    let uri = clip.map_or(&cfg.video_uri, |c| &c.video_uri);
    let mut source = FfmpegVideoSource::open(uri, cfg.target_width, cfg.target_height)?;
    let mut runner = build_runner(&cfg.runner)?;
    run_loop(cfg, clip, &mut source, runner.as_mut(), out_path, append)
}

fn redact_config(cfg: &EvalConfig) -> EvalConfig {
    let mut out = cfg.clone();
    out.video_uri = hide_passwords(&out.video_uri);
    for clip in &mut out.clips {
        clip.video_uri = hide_passwords(&clip.video_uri);
    }
    if let RunnerConfig::OpenaiVlm { endpoint, .. } = &mut out.runner {
        *endpoint = hide_passwords(endpoint);
    }
    out
}

pub(crate) fn run_loop(
    cfg: &EvalConfig,
    clip: Option<&Clip>,
    source: &mut dyn VideoSource,
    runner: &mut dyn Runner,
    out_path: &Path,
    append: bool,
) -> Result<RunSummary> {
    let run_id = Uuid::new_v4().to_string();
    let config_json = serde_json::to_string(&redact_config(cfg))?;
    let hardware_info = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let model_sha256 = cfg.runner.model_file().map(hash_model).transpose()?;
    let group_id = match latest_run(out_path, clip.map(|c| c.name.as_str()))?.filter(|_| append) {
        Some(last) => {
            for (what, same) in [
                ("config", last.config_json == config_json),
                (
                    "video",
                    last.video_sha256
                        .as_ref()
                        .is_none_or(|v| *v == source.meta().sha256),
                ),
                ("runtime", last.runtime == runner.runtime_name()),
                ("hardware", last.hardware_info == hardware_info),
                (
                    "streamdiff version",
                    last.tool_version.as_deref() == Some(TOOL_VERSION),
                ),
                (
                    "build",
                    last.build_profile.as_deref() == Some(BUILD_PROFILE),
                ),
                ("model file", last.model_sha256 == model_sha256),
            ] {
                if !same {
                    bail!(
                        "can't append to {}: its latest run used a different {what}",
                        out_path.display()
                    );
                }
            }
            last.group_id
        }
        None => run_id.clone(),
    };
    let store = StoreWriter::open(out_path)?;

    let meta = RunMeta {
        run_id: run_id.clone(),
        model_name: cfg.model.name.clone(),
        model_version: cfg.model.version.clone(),
        runtime: runner.runtime_name().to_string(),
        clock_mode: cfg.clock_mode.as_str().to_string(),
        video_uri: hide_passwords(clip.map_or(&cfg.video_uri, |c| &c.video_uri)),
        video_sha256: source.meta().sha256.clone(),
        source_width: source.meta().source_width,
        source_height: source.meta().source_height,
        frame_width: source.meta().width,
        frame_height: source.meta().height,
        hardware_info,
        config_json,
        created_at: Utc::now().to_rfc3339(),
        tool_version: TOOL_VERSION.to_string(),
        build_profile: BUILD_PROFILE.to_string(),
        model_sha256,
        group_id,
        clip: clip.map(|c| c.name.clone()),
    };
    store.write_run(meta)?;

    let mut clock = ClockController::new(cfg.clock_mode, cfg.deadline_ms);
    let mut rt_ts_offset_ms: Option<f64> = None;
    let mut windows: BTreeMap<u64, WindowAcc> = BTreeMap::new();
    let mut all_latencies: Vec<f64> = Vec::new();

    let mut warmup_done = 0u64;
    let mut frames_total = 0u64;
    let mut frames_processed = 0u64;
    let mut frames_skipped = 0u64;
    let mut frames_dropped = 0u64;
    let mut frames_failed = 0u64;
    let mut consecutive_failures = 0u64;
    let mut first_error: Option<String> = None;
    let mut deadline_misses = 0u64;
    let mut detections_total = 0u64;
    let mut vlm_events_total = 0u64;

    while let Some(frame) = source.next_frame()? {
        if warmup_done < cfg.warmup_frames {
            // Execute through the runner to warm weights, kernels, and connections
            // without recording timing or outputs.
            if let Some(err) = runner.run_frame(&run_id, &frame)?.error {
                bail!("warmup failed: {err}");
            }
            warmup_done += 1;
            continue;
        }
        if let Some(cap) = cfg.max_frames
            && frames_total >= cap
        {
            break;
        }
        let clock_ts_ms = {
            let offset = *rt_ts_offset_ms.get_or_insert(frame.stream_ts_ms);
            (frame.stream_ts_ms - offset).max(0.0)
        };
        frames_total += 1;
        let win_idx = if cfg.window_ms > 0.0 {
            (frame.stream_ts_ms / cfg.window_ms).floor() as u64
        } else {
            0
        };
        let acc = windows.entry(win_idx).or_default();
        acc.total += 1;

        // Saving results uses CPU that the model needs. A realtime run can't stop to wait for it.
        if cfg.clock_mode == ClockMode::Deterministic {
            store.wait_until_idle()?;
        }
        match clock.begin_frame(clock_ts_ms) {
            FrameAction::Drop { observed_ts_ms } => {
                frames_dropped += 1;
                deadline_misses += 1;
                acc.dropped += 1;
                acc.missed += 1;
                store.write_frame(FrameEvent {
                    run_id: run_id.clone(),
                    frame_idx: frame.index,
                    stream_ts_ms: frame.stream_ts_ms,
                    start_ts_ms: observed_ts_ms,
                    end_ts_ms: observed_ts_ms,
                    latency_ms: Some((observed_ts_ms - clock_ts_ms).max(0.0)),
                    dropped: true,
                    deadline_missed: true,
                })?;
            }
            FrameAction::Process { start_ts_ms } => {
                let output = runner.run_frame(&run_id, &frame)?;
                let (end_ts_ms, latency_ms, deadline_missed) =
                    clock.finish_frame(clock_ts_ms, start_ts_ms);
                // Skipped and failed frames have no result to time.
                let timed = !output.skipped && output.error.is_none();
                let deadline_missed = deadline_missed && timed;

                if output.skipped {
                    frames_skipped += 1;
                    acc.skipped += 1;
                } else if output.error.is_some() {
                    frames_failed += 1;
                    consecutive_failures += 1;
                    acc.failed += 1;
                } else {
                    consecutive_failures = 0;
                    frames_processed += 1;
                    all_latencies.push(latency_ms);
                    acc.latencies.push(latency_ms);
                }
                if deadline_missed {
                    deadline_misses += 1;
                    acc.missed += 1;
                }

                let det_count = output.detections.len() as u64;
                let vlm_count = output.vlm_events.len() as u64;
                detections_total += det_count;
                vlm_events_total += vlm_count;
                acc.detections += det_count;
                acc.vlm_events += vlm_count;
                for ev in &output.vlm_events {
                    acc.vlm_ttfts.push(ev.ttft_ms);
                    acc.vlm_totals.push(ev.total_ms);
                }

                store.write_frame(FrameEvent {
                    run_id: run_id.clone(),
                    frame_idx: frame.index,
                    stream_ts_ms: frame.stream_ts_ms,
                    start_ts_ms,
                    end_ts_ms,
                    latency_ms: timed.then_some(latency_ms),
                    dropped: false,
                    deadline_missed,
                })?;
                store.write_detections(output.detections)?;
                store.write_vlm_events(output.vlm_events)?;
                if let Some(message) = output.error {
                    let message = hide_passwords(&message);
                    store.write_frame_error(FrameError {
                        run_id: run_id.clone(),
                        frame_idx: frame.index,
                        stream_ts_ms: frame.stream_ts_ms,
                        message: message.clone(),
                    })?;
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES {
                        bail!(
                            "stopped after {consecutive_failures} frames in a row failed: {message}"
                        );
                    }
                    first_error.get_or_insert(message);
                }
            }
        }
    }

    if frames_total == 0 {
        if cfg.warmup_frames > 0 {
            bail!(
                "no frames left after warmup (read {warmup_done} of {} warmup_frames); lower warmup_frames",
                cfg.warmup_frames
            );
        }
        bail!("the video has no frames");
    }
    if frames_processed == 0
        && let Some(err) = &first_error
    {
        bail!("every frame failed: {err}");
    }

    let mut window_metrics = Vec::with_capacity(windows.len() * 5);
    for (win_idx, acc) in windows {
        let start_ms = win_idx as f64 * cfg.window_ms;
        let end_ms = start_ms + cfg.window_ms;
        let denom = acc.total.max(1) as f64;
        let timed = (acc.total - acc.skipped - acc.failed).max(1) as f64;

        if !acc.latencies.is_empty() {
            let avg = acc.latencies.iter().sum::<f64>() / acc.latencies.len() as f64;
            for (name, val) in [
                ("latency_avg_ms", avg),
                ("latency_p95_ms", percentile(&acc.latencies, 0.95)),
            ] {
                window_metrics.push(WindowMetric {
                    run_id: run_id.clone(),
                    window_start_ms: start_ms,
                    window_end_ms: end_ms,
                    metric_name: name.to_string(),
                    metric_value: val,
                    meta_json: None,
                });
            }
        }

        for (name, val) in [
            ("drop_rate", acc.dropped as f64 / denom),
            ("deadline_miss_rate", acc.missed as f64 / timed),
            ("detections_per_frame", acc.detections as f64 / denom),
        ] {
            window_metrics.push(WindowMetric {
                run_id: run_id.clone(),
                window_start_ms: start_ms,
                window_end_ms: end_ms,
                metric_name: name.to_string(),
                metric_value: val,
                meta_json: None,
            });
        }
        if acc.vlm_events > 0 {
            let vlm_ttft_p95 = percentile(&acc.vlm_ttfts, 0.95);
            let vlm_total_avg = acc.vlm_totals.iter().sum::<f64>() / acc.vlm_totals.len() as f64;
            for (name, val) in [
                ("vlm_events", acc.vlm_events as f64),
                ("vlm_ttft_p95_ms", vlm_ttft_p95),
                ("vlm_total_avg_ms", vlm_total_avg),
            ] {
                window_metrics.push(WindowMetric {
                    run_id: run_id.clone(),
                    window_start_ms: start_ms,
                    window_end_ms: end_ms,
                    metric_name: name.to_string(),
                    metric_value: val,
                    meta_json: None,
                });
            }
        }
    }
    store.write_window_metrics(window_metrics)?;
    store.finish()?;

    Ok(RunSummary {
        run_id,
        output_path: out_path.display().to_string(),
        warmup_frames: warmup_done,
        frames_total,
        frames_processed,
        frames_skipped,
        frames_dropped,
        frames_failed,
        first_error,
        deadline_misses,
        latency_p50_ms: percentile(&all_latencies, 0.50),
        latency_p95_ms: percentile(&all_latencies, 0.95),
        detections_total,
        vlm_events_total,
    })
}

/// Covers the weights too when a large ONNX export keeps them in `<model>.data`.
fn hash_model(path: &Path) -> Result<String> {
    let model = sha256_file(path)?;
    let mut weights = path.as_os_str().to_owned();
    weights.push(".data");
    let weights = Path::new(&weights);
    if !weights.exists() {
        return Ok(model);
    }
    let both = format!("{model}{}", sha256_file(weights)?);
    Ok(hex::encode(Sha256::digest(both)))
}

pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (sorted.len() - 1) as f64 * p.clamp(0.0, 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ModelConfig, RunnerConfig};
    use crate::diff::{DiffReport, compute_diff};
    use crate::runner::RunnerOutput;
    use crate::store::mark_starting;
    use crate::video::{Frame, VideoMeta};
    use std::time::Duration;

    struct FakeSource {
        meta: VideoMeta,
        next: u64,
        frames: u64,
    }

    impl VideoSource for FakeSource {
        fn meta(&self) -> &VideoMeta {
            &self.meta
        }

        fn next_frame(&mut self) -> Result<Option<Frame>> {
            if self.next == self.frames {
                return Ok(None);
            }
            let index = self.next;
            self.next += 1;
            Ok(Some(Frame {
                index,
                stream_ts_ms: index as f64 * 100.0,
                width: 1,
                height: 1,
                rgb: vec![0; 3],
            }))
        }
    }

    /// Does 20ms of work on every tenth frame and skips the rest.
    struct SamplingRunner;

    impl Runner for SamplingRunner {
        fn runtime_name(&self) -> &'static str {
            "sampling"
        }

        fn run_frame(&mut self, _run_id: &str, frame: &Frame) -> Result<RunnerOutput> {
            let skipped = !frame.index.is_multiple_of(10);
            if !skipped {
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(RunnerOutput {
                skipped,
                ..Default::default()
            })
        }
    }

    fn test_config() -> EvalConfig {
        EvalConfig {
            video_uri: "fake".to_string(),
            clips: Vec::new(),
            clock_mode: ClockMode::Deterministic,
            deadline_ms: 5.0,
            max_frames: None,
            warmup_frames: 0,
            window_ms: 1000.0,
            target_width: None,
            target_height: None,
            model: ModelConfig {
                name: "m".to_string(),
                version: "v".to_string(),
            },
            runner: RunnerConfig::Stub {
                simulated_latency_ms: 0.0,
                detections_per_frame: 0,
            },
        }
    }

    fn fake_source() -> FakeSource {
        FakeSource {
            meta: VideoMeta {
                width: 1,
                height: 1,
                source_width: 1,
                source_height: 1,
                fps: 10.0,
                sha256: "video".to_string(),
            },
            next: 0,
            frames: 30,
        }
    }

    /// Runs `runner` over 30 fake frames, then diffs the file against itself.
    fn run_fake(cfg: &EvalConfig, runner: &mut dyn Runner) -> (Result<RunSummary>, DiffReport) {
        let mut source = fake_source();
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let summary = run_loop(cfg, None, &mut source, runner, &path, false);
        let report = compute_diff(
            &path,
            &path,
            1000.0,
            &crate::answers::VlmMatch::default(),
            &[],
        )
        .unwrap();
        std::fs::remove_file(&path).unwrap();
        (summary, report)
    }

    #[test]
    fn appended_runs_share_a_group_only_if_the_setup_matches() {
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let run = |cfg: &EvalConfig, video: &str, append: bool| {
            let mut source = fake_source();
            source.meta.sha256 = video.to_string();
            run_loop(
                cfg,
                None,
                &mut source,
                &mut FailingRunner(vec![]),
                &path,
                append,
            )
        };
        let runs = || {
            compute_diff(
                &path,
                &path,
                1000.0,
                &crate::answers::VlmMatch::default(),
                &[],
            )
            .unwrap()
            .baseline
            .runs
        };

        let cfg = test_config();
        run(&cfg, "a", true).unwrap(); // Nothing to append to yet, so it starts a group.
        run(&cfg, "a", true).unwrap();
        assert_eq!(runs(), 2);

        let mut other = test_config();
        other.model.version = "v2".to_string();
        let err = run(&other, "a", true).unwrap_err().to_string();
        assert!(err.contains("different config"), "{err}");
        let err = run(&cfg, "b", true).unwrap_err().to_string();
        assert!(err.contains("different video"), "{err}");
        assert_eq!(runs(), 2);

        run(&cfg, "a", false).unwrap();
        assert_eq!(runs(), 1);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_run_that_never_starts_hides_older_results() {
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let run = |append| {
            run_loop(
                &test_config(),
                None,
                &mut fake_source(),
                &mut FailingRunner(vec![]),
                &path,
                append,
            )
            .unwrap()
        };
        let diff = || {
            compute_diff(
                &path,
                &path,
                1000.0,
                &crate::answers::VlmMatch::default(),
                &[],
            )
        };

        mark_starting(&path).unwrap();
        assert!(!path.exists(), "there are no older results to hide");

        run(false);
        mark_starting(&path).unwrap();
        let err = diff().unwrap_err().to_string();
        assert!(
            err.contains("didn't start") && err.contains(path.to_str().unwrap()),
            "{err}"
        );
        // Trying again and failing changes nothing.
        mark_starting(&path).unwrap();
        assert!(diff().is_err());

        // A run that does start replaces the mark.
        run(false);
        assert_eq!(diff().unwrap().baseline.runs, 1);
        mark_starting(&path).unwrap();
        run(true);
        assert_eq!(diff().unwrap().baseline.runs, 2);
        assert_eq!(sql(&path, "SELECT COUNT(*) FROM runs"), [["3"]]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn clips_and_their_repeats_share_a_group() {
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let clip = |name: &str| Clip {
            name: name.to_string(),
            video_uri: format!("{name}.mp4"),
        };
        let mut cfg = test_config();
        cfg.video_uri.clear();
        cfg.clips = vec![clip("a"), clip("b")];
        let run = |cfg: &EvalConfig, i: usize, video: &str, append| {
            let mut source = fake_source();
            source.meta.sha256 = video.to_string();
            run_loop(
                cfg,
                Some(&cfg.clips[i]),
                &mut source,
                &mut FailingRunner(vec![]),
                &path,
                append,
            )
        };
        run(&cfg, 0, "a", false).unwrap();
        run(&cfg, 1, "b", true).unwrap();
        run(&cfg, 0, "a", true).unwrap();
        // Each clip is checked against its own video, not the one that ran last.
        let err = run(&cfg, 1, "a", true).unwrap_err().to_string();
        assert!(err.contains("different video"), "{err}");
        let mut other = cfg.clone();
        other.clips.pop();
        let err = run(&other, 0, "a", true).unwrap_err().to_string();
        assert!(err.contains("different config"), "{err}");
        assert!(run_eval(&cfg, None, &path, false).is_err());

        let saved = sql(
            &path,
            "SELECT clip, video_uri, COUNT(*), COUNT(DISTINCT group_id) FROM runs GROUP BY ALL ORDER BY clip",
        );
        let groups = sql(&path, "SELECT COUNT(DISTINCT group_id) FROM runs");
        std::fs::remove_file(&path).unwrap();
        assert_eq!(saved, [["a", "a.mp4", "2", "1"], ["b", "b.mp4", "1", "1"]]);
        assert_eq!(groups, [["1"]]);
    }

    #[test]
    fn a_run_is_not_appended_to_one_from_another_runtime() {
        // E.g. CPU and CoreML builds of the same commit.
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let run = |runner: &mut dyn Runner, append| {
            run_loop(
                &test_config(),
                None,
                &mut fake_source(),
                runner,
                &path,
                append,
            )
        };
        run(&mut FailingRunner(vec![]), false).unwrap();
        let err = run(&mut SamplingRunner, true).unwrap_err().to_string();
        std::fs::remove_file(&path).unwrap();
        assert!(err.contains("different runtime"), "{err}");
    }

    #[test]
    fn passwords_in_errors_are_not_saved_or_reported() {
        struct Leaky;
        impl Runner for Leaky {
            fn runtime_name(&self) -> &'static str {
                "leaky"
            }
            fn run_frame(&mut self, _run_id: &str, frame: &Frame) -> Result<RunnerOutput> {
                let error = (frame.index == 3).then(|| "http://me:secret@a/v1 is down".to_string());
                Ok(RunnerOutput {
                    error,
                    ..Default::default()
                })
            }
        }
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let summary = run_loop(
            &test_config(),
            None,
            &mut fake_source(),
            &mut Leaky,
            &path,
            false,
        )
        .unwrap();
        let saved = sql(&path, "SELECT message FROM frame_errors");
        std::fs::remove_file(&path).unwrap();
        assert_eq!(
            summary.first_error.as_deref(),
            Some("http://***@a/v1 is down")
        );
        assert_eq!(saved, [["http://***@a/v1 is down"]]);
    }

    fn sql(path: &Path, sql: &str) -> Vec<Vec<String>> {
        crate::store::run_query(path, sql).unwrap().rows
    }

    #[test]
    fn a_run_records_what_produced_it() {
        let dir = std::env::temp_dir().join(format!("streamdiff-{}", Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let (db, model) = (dir.join("run.duckdb"), dir.join("m.onnx"));
        std::fs::write(&model, "weights").unwrap();
        let mut cfg = test_config();
        cfg.runner = toml::from_str(&format!(
            "type = 'onnx_yolo'\nmodel_path = '{}'",
            model.display()
        ))
        .unwrap();
        let run = |append| {
            run_loop(
                &cfg,
                None,
                &mut fake_source(),
                &mut FailingRunner(vec![]),
                &db,
                append,
            )
        };
        let recorded = || {
            sql(&db, "SELECT tool_version, build_profile, model_sha256 FROM runs ORDER BY created_at DESC LIMIT 1").remove(0)
        };

        run(false).unwrap();
        let first = recorded();
        assert!(first[0].starts_with(env!("CARGO_PKG_VERSION")), "{first:?}");
        assert_eq!(
            first[1],
            if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            }
        );
        assert_eq!(first[2].len(), 64, "{first:?}");
        run(true).unwrap();
        assert_eq!(recorded(), first);

        // Large ONNX exports keep their weights in a second file.
        for changed in ["m.onnx.data", "m.onnx"] {
            std::fs::write(dir.join(changed), "new weights").unwrap();
            let err = run(true).unwrap_err().to_string();
            assert!(err.contains("different model file"), "{err}");
            let before = recorded();
            run(false).unwrap();
            assert_ne!(recorded()[2], before[2], "{changed}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_run_is_not_appended_to_one_from_another_version_or_build() {
        for (change, what) in [
            ("tool_version = '0.0.1'", "streamdiff version"),
            ("tool_version = NULL", "streamdiff version"),
            ("build_profile = 'other'", "build"),
        ] {
            let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
            let run = |append| {
                run_loop(
                    &test_config(),
                    None,
                    &mut fake_source(),
                    &mut FailingRunner(vec![]),
                    &path,
                    append,
                )
            };
            run(false).unwrap();
            duckdb::Connection::open(&path)
                .unwrap()
                .execute_batch(&format!("UPDATE runs SET {change}"))
                .unwrap();
            let err = run(true).unwrap_err().to_string();
            std::fs::remove_file(&path).unwrap();
            assert!(err.contains(&format!("different {what}")), "{err}");
        }
    }

    #[test]
    fn sampled_out_frames_do_not_dilute_latency_or_deadline_misses() {
        let (summary, report) = run_fake(&test_config(), &mut SamplingRunner);
        let summary = summary.unwrap();

        assert_eq!(summary.frames_total, 30);
        assert!(summary.latency_p50_ms >= 20.0, "{}", summary.latency_p50_ms);
        let metric = |name: &str| {
            report
                .deltas
                .iter()
                .find(|d| d.name == name)
                .unwrap()
                .baseline
                .unwrap()
        };
        assert!(metric("latency_p50_ms") >= 20.0);
        assert_eq!(metric("deadline_miss_rate"), 1.0);
    }

    /// Reports an error on the listed frames and does 2ms of work on the others.
    struct FailingRunner(Vec<u64>);

    impl Runner for FailingRunner {
        fn runtime_name(&self) -> &'static str {
            "failing"
        }

        fn run_frame(&mut self, _run_id: &str, frame: &Frame) -> Result<RunnerOutput> {
            let failed = self.0.contains(&frame.index);
            if !failed {
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(RunnerOutput {
                error: failed.then(|| format!("boom {}", frame.index)),
                ..Default::default()
            })
        }
    }

    #[test]
    fn a_failed_frame_is_recorded_and_the_run_continues() {
        let (summary, report) = run_fake(&test_config(), &mut FailingRunner(vec![3, 9, 10]));
        let summary = summary.unwrap();
        assert_eq!((summary.frames_total, summary.frames_processed), (30, 27));
        assert_eq!(summary.frames_failed, 3);
        assert_eq!(summary.first_error.as_deref(), Some("boom 3"));

        let run = &report.baseline;
        assert_eq!(run.frames_failed, 3);
        assert_eq!(run.error_rate, 0.1);
        assert_eq!(run.first_error.as_deref(), Some("boom 3"));
        assert_eq!(run.complete, Some(true));
        // A request that fails instantly must not make the run look faster.
        assert!(run.latency_p50_ms.unwrap() >= 2.0);
    }

    #[test]
    fn a_run_stops_after_repeated_failures_and_is_marked_incomplete() {
        let (summary, report) = run_fake(&test_config(), &mut FailingRunner((10..30).collect()));
        let err = summary.unwrap_err().to_string();
        assert!(
            err.contains("5 frames in a row") && err.contains("boom 14"),
            "{err}"
        );
        assert_eq!(report.baseline.complete, Some(false));
        assert_eq!(report.baseline.frames_failed, 5);
    }

    #[test]
    fn a_run_where_every_frame_fails_is_an_error() {
        let mut cfg = test_config();
        cfg.max_frames = Some(3);
        let (summary, report) = run_fake(&cfg, &mut FailingRunner((0..30).collect()));
        assert!(summary.unwrap_err().to_string().contains("boom"));
        assert_eq!(report.baseline.complete, Some(false));
    }

    #[test]
    fn a_failure_during_warmup_is_an_error() {
        let mut cfg = test_config();
        cfg.warmup_frames = 1;
        let (summary, _) = run_fake(&cfg, &mut FailingRunner(vec![0]));
        assert!(summary.unwrap_err().to_string().contains("boom 0"));
    }

    /// Copies the run file on frame 64, when the first batch of 64 frames should be saved.
    struct CopyingRunner {
        db: std::path::PathBuf,
        copy: std::path::PathBuf,
    }

    impl Runner for CopyingRunner {
        fn runtime_name(&self) -> &'static str {
            "copying"
        }

        fn run_frame(&mut self, _run_id: &str, frame: &Frame) -> Result<RunnerOutput> {
            if frame.index == 64 {
                for ext in ["duckdb", "duckdb.wal"] {
                    let from = self.db.with_extension(ext);
                    if from.exists() {
                        std::fs::copy(from, self.copy.with_extension(ext))?;
                    }
                }
            }
            Ok(RunnerOutput::default())
        }
    }

    #[test]
    fn earlier_results_are_saved_before_a_frame_is_timed() {
        // Otherwise the writer competes with the model for the CPU.
        let path = || std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let (db, copy) = (path(), path());
        let mut runner = CopyingRunner {
            db: db.clone(),
            copy: copy.clone(),
        };
        let mut source = FakeSource {
            frames: 65,
            ..fake_source()
        };
        run_loop(&test_config(), None, &mut source, &mut runner, &db, false).unwrap();

        let saved: i64 = duckdb::Connection::open(&copy)
            .unwrap()
            .query_row("SELECT COUNT(*) FROM frame_events", [], |r| r.get(0))
            .unwrap();
        for p in [db, copy.clone(), copy.with_extension("duckdb.wal")] {
            let _ = std::fs::remove_file(p);
        }
        assert_eq!(saved, 64);
    }

    #[test]
    fn passwords_in_uris_and_endpoints_are_not_saved() {
        let mut cfg = test_config();
        cfg.video_uri = "rtsp://user:camsecret@cam/stream".to_string();
        cfg.runner = RunnerConfig::OpenaiVlm {
            endpoint: "http://me:apisecret@host/v1/chat/completions".to_string(),
            model: "m".to_string(),
            prompt: "p".to_string(),
            api_key_env: None,
            sample_every_n_frames: 1,
            stream: false,
            max_tokens: Some(16),
            temperature: Some(0.0),
            jpeg_quality: 80,
            timeout_secs: 10,
            event_type: "caption".to_string(),
            json_mode: false,
            report_usage: true,
            avoid_prompt_cache: false,
        };
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        run_loop(
            &cfg,
            None,
            &mut fake_source(),
            &mut FailingRunner(vec![]),
            &path,
            false,
        )
        .unwrap();
        let rows = sql(&path, "SELECT video_uri, config_json FROM runs");
        std::fs::remove_file(&path).unwrap();
        assert_eq!(rows[0][0], "rtsp://***@cam/stream");
        assert!(
            !rows[0][1].contains("camsecret") && !rows[0][1].contains("apisecret"),
            "{:?}",
            rows[0][1]
        );
        assert!(
            rows[0][1].contains("rtsp://***@cam/stream") && rows[0][1].contains("http://***@host/")
        );
    }

    #[test]
    fn warmup_consuming_the_whole_video_is_an_error() {
        let mut cfg = test_config();
        cfg.warmup_frames = 30;
        let (summary, report) = run_fake(&cfg, &mut FailingRunner(vec![]));
        let err = summary.unwrap_err().to_string();
        assert!(
            err.contains("no frames left after warmup") && err.contains("30 of 30"),
            "{err}"
        );
        assert_eq!(report.baseline.complete, Some(false));
    }

    #[test]
    fn percentile_handles_empty_and_sorted() {
        assert_eq!(percentile(&[], 0.95), 0.0);
        let vals = vec![10.0, 2.0, 5.0, 20.0, 1.0];
        assert_eq!(percentile(&vals, 0.50), 5.0);
        assert!((percentile(&vals, 0.95) - 18.0).abs() < 1e-9);
    }
}
