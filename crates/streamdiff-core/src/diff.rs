use crate::config::GateThresholds;
use crate::tracker::box_iou;
use anyhow::{Context, Result};
use duckdb::Connection;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct RunStats {
    pub run_id: String,
    pub model_name: String,
    pub model_version: String,
    pub runtime: String,
    pub clock_mode: String,
    pub video_sha256: String,
    pub hardware_info: String,
    pub frames_total: u64,
    pub frames_dropped: u64,
    pub drop_rate: f64,
    pub deadline_miss_rate: f64,
    pub latency_p50_ms: f64,
    pub latency_p95_ms: f64,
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
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricDelta {
    pub name: String,
    pub baseline: f64,
    pub candidate: f64,
    pub delta: f64,
    pub pct_change: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WindowDelta {
    pub window_start_ms: f64,
    pub window_end_ms: f64,
    pub baseline_p95_ms: f64,
    pub candidate_p95_ms: f64,
    pub delta_p95_ms: f64,
    pub baseline_drop_rate: f64,
    pub candidate_drop_rate: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffReport {
    pub warnings: Vec<String>,
    pub baseline: RunStats,
    pub candidate: RunStats,
    pub vlm_event_agreement: Option<f64>,
    pub vlm_aligned_events: u64,
    pub deltas: Vec<MetricDelta>,
    pub worst_windows: Vec<WindowDelta>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GateCheck {
    pub rule: String,
    pub limit: f64,
    pub actual: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GateResult {
    pub passed: bool,
    pub checks: Vec<GateCheck>,
}

pub fn compute_diff(baseline_db: &Path, candidate_db: &Path, window_ms: f64) -> Result<DiffReport> {
    let base_conn = open_ro(baseline_db)?;
    let cand_conn = open_ro(candidate_db)?;

    let baseline = load_run_stats(&base_conn)?;
    let candidate = load_run_stats(&cand_conn)?;

    let mut warnings = Vec::new();
    if baseline.video_sha256 != candidate.video_sha256 {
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
    if baseline.hardware_info != candidate.hardware_info {
        warnings.push(format!(
            "hardware mismatch: baseline={} candidate={}",
            baseline.hardware_info, candidate.hardware_info
        ));
    }

    let (vlm_event_agreement, vlm_aligned_events) = compute_vlm_agreement(
        &base_conn,
        &baseline.run_id,
        &cand_conn,
        &candidate.run_id,
    )?;

    let mut deltas = vec![
        metric_delta(
            "latency_p50_ms",
            baseline.latency_p50_ms,
            candidate.latency_p50_ms,
        ),
        metric_delta(
            "latency_p95_ms",
            baseline.latency_p95_ms,
            candidate.latency_p95_ms,
        ),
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
    ];

    if baseline.detections_total > 0 || candidate.detections_total > 0 {
        deltas.push(metric_delta(
            "det_flicker_rate",
            baseline.det_flicker_rate.unwrap_or(0.0),
            candidate.det_flicker_rate.unwrap_or(0.0),
        ));
        if baseline.unique_tracks > 0 || candidate.unique_tracks > 0 {
            deltas.push(metric_delta(
                "unique_tracks",
                baseline.unique_tracks as f64,
                candidate.unique_tracks as f64,
            ));
            deltas.push(metric_delta(
                "track_frag_rate",
                baseline.track_frag_rate.unwrap_or(0.0),
                candidate.track_frag_rate.unwrap_or(0.0),
            ));
            deltas.push(metric_delta(
                "mean_track_len_frames",
                baseline.mean_track_len_frames.unwrap_or(0.0),
                candidate.mean_track_len_frames.unwrap_or(0.0),
            ));
            deltas.push(metric_delta(
                "box_iou_jitter",
                baseline.box_iou_jitter.unwrap_or(0.0),
                candidate.box_iou_jitter.unwrap_or(0.0),
            ));
        }
    }

    if baseline.vlm_events_total > 0 || candidate.vlm_events_total > 0 {
        deltas.push(metric_delta(
            "vlm_ttft_p50_ms",
            baseline.vlm_ttft_p50_ms.unwrap_or(0.0),
            candidate.vlm_ttft_p50_ms.unwrap_or(0.0),
        ));
        deltas.push(metric_delta(
            "vlm_ttft_p95_ms",
            baseline.vlm_ttft_p95_ms.unwrap_or(0.0),
            candidate.vlm_ttft_p95_ms.unwrap_or(0.0),
        ));
        deltas.push(metric_delta(
            "vlm_total_p95_ms",
            baseline.vlm_total_p95_ms.unwrap_or(0.0),
            candidate.vlm_total_p95_ms.unwrap_or(0.0),
        ));
        if let Some(agree) = vlm_event_agreement {
            deltas.push(metric_delta("vlm_event_agreement", 1.0, agree));
        }
    }

    let base_win = load_window_stats(&base_conn, window_ms)?;
    let cand_win = load_window_stats(&cand_conn, window_ms)?;
    let mut keys: Vec<i64> = base_win
        .keys()
        .chain(cand_win.keys())
        .copied()
        .collect();
    keys.sort();
    keys.dedup();

    let mut worst_windows = Vec::new();
    for k in keys {
        let (b_p95, b_drop) = base_win.get(&k).copied().unwrap_or((0.0, 0.0));
        let (c_p95, c_drop) = cand_win.get(&k).copied().unwrap_or((0.0, 0.0));
        worst_windows.push(WindowDelta {
            window_start_ms: k as f64 * window_ms,
            window_end_ms: (k as f64 + 1.0) * window_ms,
            baseline_p95_ms: b_p95,
            candidate_p95_ms: c_p95,
            delta_p95_ms: c_p95 - b_p95,
            baseline_drop_rate: b_drop,
            candidate_drop_rate: c_drop,
        });
    }
    worst_windows.sort_by(|a, b| b.delta_p95_ms.total_cmp(&a.delta_p95_ms));
    worst_windows.truncate(10);

    Ok(DiffReport {
        warnings,
        baseline,
        candidate,
        vlm_event_agreement,
        vlm_aligned_events,
        deltas,
        worst_windows,
    })
}

pub fn evaluate_gate(report: &DiffReport, thresholds: &GateThresholds) -> GateResult {
    let mut checks = Vec::new();

    if let Some(limit) = thresholds.latency_p95_pct_increase {
        let pct = if report.baseline.latency_p95_ms > 0.0 {
            ((report.candidate.latency_p95_ms - report.baseline.latency_p95_ms)
                / report.baseline.latency_p95_ms)
                * 100.0
        } else {
            0.0
        };
        checks.push(GateCheck {
            rule: "latency_p95_pct_increase".to_string(),
            limit,
            actual: pct,
            passed: pct <= limit,
        });
    }

    if let Some(limit) = thresholds.drop_rate_max {
        checks.push(GateCheck {
            rule: "drop_rate_max".to_string(),
            limit,
            actual: report.candidate.drop_rate,
            passed: report.candidate.drop_rate <= limit,
        });
    }

    if let Some(limit) = thresholds.deadline_miss_rate_max {
        checks.push(GateCheck {
            rule: "deadline_miss_rate_max".to_string(),
            limit,
            actual: report.candidate.deadline_miss_rate,
            passed: report.candidate.deadline_miss_rate <= limit,
        });
    }

    if let Some(limit) = thresholds.track_frag_rate_increase
        && let (Some(base_frag), Some(cand_frag)) =
            (report.baseline.track_frag_rate, report.candidate.track_frag_rate)
    {
        let increase = cand_frag - base_frag;
        checks.push(GateCheck {
            rule: "track_frag_rate_increase".to_string(),
            limit,
            actual: increase,
            passed: increase <= limit,
        });
    }

    if let Some(limit) = thresholds.vlm_ttft_p95_ms_max
        && let Some(actual) = report.candidate.vlm_ttft_p95_ms
    {
        checks.push(GateCheck {
            rule: "vlm_ttft_p95_ms_max".to_string(),
            limit,
            actual,
            passed: actual <= limit,
        });
    }

    if let Some(limit) = thresholds.vlm_event_agreement_min
        && let Some(actual) = report.vlm_event_agreement
    {
        checks.push(GateCheck {
            rule: "vlm_event_agreement_min".to_string(),
            limit,
            actual,
            passed: actual >= limit,
        });
    }

    let passed = checks.iter().all(|c| c.passed);
    GateResult { passed, checks }
}

fn open_ro(path: &Path) -> Result<Connection> {
    Connection::open(path).with_context(|| format!("failed to open duckdb file {}", path.display()))
}

fn load_run_stats(conn: &Connection) -> Result<RunStats> {
    let (run_id, model_name, model_version, runtime, clock_mode, video_sha256, hardware_info): (
        String,
        String,
        String,
        String,
        String,
        String,
        String,
    ) = conn.query_row(
        "SELECT run_id, model_name, model_version, runtime, clock_mode, video_sha256, hardware_info
         FROM runs ORDER BY created_at DESC LIMIT 1",
        [],
        |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
            ))
        },
    )?;

    let (frames_total, frames_dropped, missed_total, p50, p95): (i64, i64, i64, f64, f64) = conn
        .query_row(
            "SELECT
                COUNT(*),
                COALESCE(SUM(CASE WHEN dropped THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN deadline_missed THEN 1 ELSE 0 END), 0),
                COALESCE(quantile_cont(latency_ms, 0.50) FILTER (WHERE NOT dropped), 0.0),
                COALESCE(quantile_cont(latency_ms, 0.95) FILTER (WHERE NOT dropped), 0.0)
             FROM frame_events WHERE run_id = ?1",
            [&run_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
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

    let denom = frames_total.max(1) as f64;
    Ok(RunStats {
        run_id,
        model_name,
        model_version,
        runtime,
        clock_mode,
        video_sha256,
        hardware_info,
        frames_total: frames_total as u64,
        frames_dropped: frames_dropped as u64,
        drop_rate: frames_dropped as f64 / denom,
        deadline_miss_rate: missed_total as f64 / denom,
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
    })
}

fn load_window_stats(conn: &Connection, window_ms: f64) -> Result<BTreeMap<i64, (f64, f64)>> {
    let win = if window_ms > 0.0 { window_ms } else { 1000.0 };
    let mut stmt = conn.prepare(
        "SELECT
            CAST(FLOOR(stream_ts_ms / ?1) AS BIGINT) AS win_idx,
            COALESCE(quantile_cont(latency_ms, 0.95) FILTER (WHERE NOT dropped), 0.0),
            AVG(CASE WHEN dropped THEN 1.0 ELSE 0.0 END)
         FROM frame_events
         GROUP BY win_idx
         ORDER BY win_idx",
    )?;
    let rows = stmt.query_map([win], |r| {
        Ok((r.get::<_, i64>(0)?, (r.get::<_, f64>(1)?, r.get::<_, f64>(2)?)))
    })?;

    let mut out = BTreeMap::new();
    for row in rows {
        let (k, v) = row?;
        out.insert(k, v);
    }
    Ok(out)
}

fn metric_delta(name: &str, baseline: f64, candidate: f64) -> MetricDelta {
    let delta = candidate - baseline;
    let pct_change = if baseline.abs() > 1e-3 {
        Some((delta / baseline) * 100.0)
    } else {
        None
    };
    MetricDelta {
        name: name.to_string(),
        baseline,
        candidate,
        delta,
        pct_change,
    }
}

fn load_vlm_event_map(
    conn: &Connection,
    run_id: &str,
) -> Result<BTreeMap<i64, (Option<String>, String)>> {
    let mut stmt = conn.prepare(
        "SELECT frame_start_idx, structured_json, text
         FROM vlm_events
         WHERE run_id = ?1
         ORDER BY frame_start_idx",
    )?;
    let rows = stmt.query_map([run_id], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            (r.get::<_, Option<String>>(1)?, r.get::<_, String>(2)?),
        ))
    })?;
    let mut map = BTreeMap::new();
    for row in rows {
        let (k, v) = row?;
        map.insert(k, v);
    }
    Ok(map)
}

fn compute_vlm_agreement(
    base_conn: &Connection,
    base_run_id: &str,
    cand_conn: &Connection,
    cand_run_id: &str,
) -> Result<(Option<f64>, u64)> {
    let base_map = load_vlm_event_map(base_conn, base_run_id)?;
    let cand_map = load_vlm_event_map(cand_conn, cand_run_id)?;
    if base_map.is_empty() || cand_map.is_empty() {
        return Ok((None, 0));
    }

    let mut aligned = 0u64;
    let mut matches = 0u64;
    for (frame_idx, (b_json, b_text)) in &base_map {
        let Some((c_json, c_text)) = cand_map.get(frame_idx) else {
            continue;
        };
        aligned += 1;
        let same = match (b_json, c_json) {
            (Some(bj), Some(cj)) => bj == cj,
            _ => b_text.trim() == c_text.trim(),
        };
        if same {
            matches += 1;
        }
    }

    if aligned == 0 {
        Ok((None, 0))
    } else {
        Ok((Some(matches as f64 / aligned as f64), aligned))
    }
}

struct DetectionStabilityStats {
    unique_tracks: u64,
    track_frag_rate: Option<f64>,
    mean_track_len_frames: Option<f64>,
    det_flicker_rate: Option<f64>,
    box_iou_jitter: Option<f64>,
}

fn load_detection_stability_stats(
    conn: &Connection,
    run_id: &str,
) -> Result<DetectionStabilityStats> {
    let mut frame_counts_stmt = conn.prepare(
        "SELECT f.frame_idx, COUNT(d.frame_idx)
         FROM frame_events f
         LEFT JOIN detections d
           ON f.run_id = d.run_id AND f.frame_idx = d.frame_idx
         WHERE f.run_id = ?1 AND NOT f.dropped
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
        "SELECT track_id, frame_idx, x1, y1, x2, y2
         FROM detections
         WHERE run_id = ?1 AND track_id IS NOT NULL
         ORDER BY track_id, frame_idx",
    )?;
    let rows = track_stmt.query_map([run_id], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, i64>(1)?,
            [
                r.get::<_, f32>(2)?,
                r.get::<_, f32>(3)?,
                r.get::<_, f32>(4)?,
                r.get::<_, f32>(5)?,
            ],
        ))
    })?;

    let mut track_counts: BTreeMap<i64, u64> = BTreeMap::new();
    let mut prev_by_track: Option<(i64, i64, [f32; 4])> = None;
    let mut jitter_sum = 0.0_f64;
    let mut jitter_n = 0u64;

    for row in rows {
        let (tid, fidx, bbox) = row?;
        *track_counts.entry(tid).or_insert(0) += 1;
        if let Some((prev_tid, prev_fidx, prev_bbox)) = prev_by_track
            && prev_tid == tid
            && fidx == prev_fidx + 1
        {
            jitter_sum += (1.0 - box_iou(prev_bbox, bbox)) as f64;
            jitter_n += 1;
        }
        prev_by_track = Some((tid, fidx, bbox));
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
