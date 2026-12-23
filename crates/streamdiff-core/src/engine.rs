use crate::clock::{ClockController, FrameAction};
use crate::config::EvalConfig;
use crate::runner::build_runner;
use crate::schema::{FrameEvent, RunMeta, WindowMetric};
use crate::store::StoreWriter;
use crate::video::{FfmpegVideoSource, VideoSource};
use anyhow::Result;
use chrono::Utc;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize)]
pub struct RunSummary {
    pub run_id: String,
    pub output_path: String,
    pub warmup_frames: u64,
    pub frames_total: u64,
    pub frames_processed: u64,
    pub frames_dropped: u64,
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
    missed: u64,
    detections: u64,
    vlm_events: u64,
}

pub fn run_eval(cfg: &EvalConfig, out_path: &Path) -> Result<RunSummary> {
    let mut source =
        FfmpegVideoSource::open(&cfg.video_uri, cfg.target_width, cfg.target_height)?;
    let mut runner = build_runner(&cfg.runner)?;
    let store = StoreWriter::open(out_path)?;

    let run_id = Uuid::new_v4().to_string();
    let meta = RunMeta {
        run_id: run_id.clone(),
        model_name: cfg.model.name.clone(),
        model_version: cfg.model.version.clone(),
        runtime: runner.runtime_name().to_string(),
        clock_mode: cfg.clock_mode.as_str().to_string(),
        video_uri: cfg.video_uri.clone(),
        video_sha256: source.meta().sha256.clone(),
        hardware_info: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        config_json: serde_json::to_string(cfg)?,
        created_at: Utc::now().to_rfc3339(),
    };
    store.write_run(meta)?;

    let mut clock = ClockController::new(cfg.clock_mode, cfg.deadline_ms);
    let mut rt_ts_offset_ms: Option<f64> = None;
    let mut windows: BTreeMap<u64, WindowAcc> = BTreeMap::new();
    let mut all_latencies: Vec<f64> = Vec::new();

    let mut warmup_done = 0u64;
    let mut frames_total = 0u64;
    let mut frames_processed = 0u64;
    let mut frames_dropped = 0u64;
    let mut deadline_misses = 0u64;
    let mut detections_total = 0u64;
    let mut vlm_events_total = 0u64;

    while let Some(frame) = source.next_frame()? {
        if warmup_done < cfg.warmup_frames {
            // Execute through the runner to warm weights, kernels, and connections
            // without recording timing or outputs.
            let _ = runner.run_frame(&run_id, &frame)?;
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
                    latency_ms: (observed_ts_ms - clock_ts_ms).max(0.0),
                    dropped: true,
                    deadline_missed: true,
                })?;
            }
            FrameAction::Process { start_ts_ms } => {
                let output = runner.run_frame(&run_id, &frame)?;
                let (end_ts_ms, latency_ms, deadline_missed) =
                    clock.finish_frame(clock_ts_ms, start_ts_ms);

                frames_processed += 1;
                if deadline_missed {
                    deadline_misses += 1;
                    acc.missed += 1;
                }
                all_latencies.push(latency_ms);
                acc.latencies.push(latency_ms);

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
                    latency_ms,
                    dropped: false,
                    deadline_missed,
                })?;
                store.write_detections(output.detections)?;
                store.write_vlm_events(output.vlm_events)?;
            }
        }
    }

    let mut window_metrics = Vec::with_capacity(windows.len() * 5);
    for (win_idx, acc) in windows {
        let start_ms = win_idx as f64 * cfg.window_ms;
        let end_ms = start_ms + cfg.window_ms;
        let denom = acc.total.max(1) as f64;
        let p95 = percentile(&acc.latencies, 0.95);
        let avg = if acc.latencies.is_empty() {
            0.0
        } else {
            acc.latencies.iter().sum::<f64>() / acc.latencies.len() as f64
        };

        for (name, val) in [
            ("latency_avg_ms", avg),
            ("latency_p95_ms", p95),
            ("drop_rate", acc.dropped as f64 / denom),
            ("deadline_miss_rate", acc.missed as f64 / denom),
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
        frames_dropped,
        deadline_misses,
        latency_p50_ms: percentile(&all_latencies, 0.50),
        latency_p95_ms: percentile(&all_latencies, 0.95),
        detections_total,
        vlm_events_total,
    })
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
    use super::percentile;

    #[test]
    fn percentile_handles_empty_and_sorted() {
        assert_eq!(percentile(&[], 0.95), 0.0);
        let vals = vec![10.0, 2.0, 5.0, 20.0, 1.0];
        assert_eq!(percentile(&vals, 0.50), 5.0);
        assert!((percentile(&vals, 0.95) - 18.0).abs() < 1e-9);
    }
}
