use crate::schema::{Detection, FrameError, FrameEvent, RunMeta, VlmEvent, WindowMetric};
use anyhow::{Context, Result};
use crossbeam_channel::{Sender, bounded};
use duckdb::types::ValueRef;
use duckdb::{Connection, params};
use serde::Serialize;
use std::path::Path;
use std::thread::{self, JoinHandle};

pub const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    model_name      TEXT,
    model_version   TEXT,
    runtime         TEXT,
    clock_mode      TEXT,
    video_uri       TEXT,
    video_sha256    TEXT,
    hardware_info   TEXT,
    config_json     TEXT,
    created_at      TEXT,
    source_width    BIGINT,
    source_height   BIGINT,
    frame_width     BIGINT,
    frame_height    BIGINT,
    group_id        TEXT, -- shared by repeated runs of one setup
    status          TEXT -- 'running' until the run finishes, then 'complete'
);

CREATE TABLE IF NOT EXISTS frame_events (
    run_id          TEXT,
    frame_idx       BIGINT,
    stream_ts_ms    DOUBLE,
    start_ts_ms     DOUBLE,
    end_ts_ms       DOUBLE,
    latency_ms      DOUBLE,
    dropped         BOOLEAN,
    deadline_missed BOOLEAN
);

CREATE TABLE IF NOT EXISTS detections (
    run_id          TEXT,
    frame_idx       BIGINT,
    stream_ts_ms    DOUBLE,
    track_id        BIGINT,
    class_id        INTEGER,
    class_name      TEXT,
    score           REAL,
    x1              REAL,
    y1              REAL,
    x2              REAL,
    y2              REAL
);

CREATE TABLE IF NOT EXISTS vlm_events (
    run_id          TEXT,
    event_id        TEXT,
    frame_start_idx BIGINT,
    frame_end_idx   BIGINT,
    stream_ts_ms    DOUBLE,
    ttft_ms         DOUBLE,
    total_ms        DOUBLE,
    event_type      TEXT,
    text            TEXT,
    structured_json TEXT,
    tokens_out      BIGINT,
    tokens_in       BIGINT,
    cached_tokens   BIGINT
);

CREATE TABLE IF NOT EXISTS frame_errors (
    run_id          TEXT,
    frame_idx       BIGINT,
    stream_ts_ms    DOUBLE,
    message         TEXT
);

CREATE TABLE IF NOT EXISTS window_metrics (
    run_id          TEXT,
    window_start_ms DOUBLE,
    window_end_ms   DOUBLE,
    metric_name     TEXT,
    metric_value    DOUBLE,
    meta_json       TEXT
);

-- Files written by older versions lack these columns.
ALTER TABLE runs ADD COLUMN IF NOT EXISTS group_id TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS source_width BIGINT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS source_height BIGINT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS frame_width BIGINT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS frame_height BIGINT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS status TEXT;
ALTER TABLE vlm_events ADD COLUMN IF NOT EXISTS tokens_in BIGINT;
ALTER TABLE vlm_events ADD COLUMN IF NOT EXISTS cached_tokens BIGINT;
"#;

enum StoreMsg {
    Run(RunMeta),
    Frame(FrameEvent),
    Detections(Vec<Detection>),
    VlmEvents(Vec<VlmEvent>),
    WindowMetrics(Vec<WindowMetric>),
    FrameError(FrameError),
    /// Mark the run complete once everything is written.
    Complete,
    FlushAndClose,
}

/// Asynchronous DuckDB writer that keeps disk/SQL work off the inference thread.
pub struct StoreWriter {
    tx: Option<Sender<StoreMsg>>,
    handle: Option<JoinHandle<Result<()>>>,
}

impl StoreWriter {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory {}", parent.display())
            })?;
        }

        let conn = Connection::open(path)
            .with_context(|| format!("failed to open duckdb file {}", path.display()))?;
        conn.execute_batch(SCHEMA_SQL)
            .context("failed to initialize duckdb schema")?;

        let (tx, rx) = bounded::<StoreMsg>(512);
        let handle = thread::Builder::new()
            .name("streamdiff-db-writer".to_string())
            .spawn(move || writer_loop(conn, rx))
            .context("failed to spawn duckdb writer thread")?;

        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }

    pub fn write_run(&self, meta: RunMeta) -> Result<()> {
        self.send(StoreMsg::Run(meta))
    }

    pub fn write_frame(&self, ev: FrameEvent) -> Result<()> {
        self.send(StoreMsg::Frame(ev))
    }

    pub fn write_detections(&self, dets: Vec<Detection>) -> Result<()> {
        if dets.is_empty() {
            return Ok(());
        }
        self.send(StoreMsg::Detections(dets))
    }

    pub fn write_vlm_events(&self, events: Vec<VlmEvent>) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        self.send(StoreMsg::VlmEvents(events))
    }

    pub fn write_window_metrics(&self, metrics: Vec<WindowMetric>) -> Result<()> {
        if metrics.is_empty() {
            return Ok(());
        }
        self.send(StoreMsg::WindowMetrics(metrics))
    }

    pub fn write_frame_error(&self, err: FrameError) -> Result<()> {
        self.send(StoreMsg::FrameError(err))
    }

    /// Writes everything out and marks the run complete. Dropping the writer instead leaves the
    /// run marked as unfinished.
    pub fn finish(mut self) -> Result<()> {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(StoreMsg::Complete);
            let _ = tx.send(StoreMsg::FlushAndClose);
        }
        if let Some(handle) = self.handle.take() {
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("duckdb writer thread panicked"))??;
        }
        Ok(())
    }

    fn send(&self, msg: StoreMsg) -> Result<()> {
        self.tx
            .as_ref()
            .context("store writer already closed")?
            .send(msg)
            .context("duckdb writer thread disconnected")
    }
}

impl Drop for StoreWriter {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(StoreMsg::FlushAndClose);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn writer_loop(mut conn: Connection, rx: crossbeam_channel::Receiver<StoreMsg>) -> Result<()> {
    let mut frames: Vec<FrameEvent> = Vec::with_capacity(64);
    let mut dets: Vec<Detection> = Vec::with_capacity(256);
    let mut vlms: Vec<VlmEvent> = Vec::with_capacity(32);
    let mut metrics: Vec<WindowMetric> = Vec::with_capacity(64);
    let mut run_id: Option<String> = None;
    let mut complete = false;

    while let Ok(msg) = rx.recv() {
        match msg {
            StoreMsg::Run(r) => {
                run_id = Some(r.run_id.clone());
                conn.execute(
                    "INSERT OR REPLACE INTO runs (run_id, model_name, model_version, runtime, clock_mode, video_uri, video_sha256, hardware_info, config_json, created_at, group_id, source_width, source_height, frame_width, frame_height, status)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, 'running')",
                    params![
                        r.run_id,
                        r.model_name,
                        r.model_version,
                        r.runtime,
                        r.clock_mode,
                        r.video_uri,
                        r.video_sha256,
                        r.hardware_info,
                        r.config_json,
                        r.created_at,
                        r.group_id,
                        r.source_width,
                        r.source_height,
                        r.frame_width,
                        r.frame_height,
                    ],
                )?;
            }
            StoreMsg::Frame(f) => {
                frames.push(f);
                if frames.len() >= 64 {
                    flush_batches(&mut conn, &mut frames, &mut dets, &mut vlms, &mut metrics)?;
                }
            }
            StoreMsg::Detections(mut d) => dets.append(&mut d),
            StoreMsg::VlmEvents(mut v) => vlms.append(&mut v),
            StoreMsg::WindowMetrics(mut m) => metrics.append(&mut m),
            // Rare, so these skip the batching.
            StoreMsg::FrameError(e) => {
                conn.execute(
                    "INSERT INTO frame_errors (run_id, frame_idx, stream_ts_ms, message)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![e.run_id, e.frame_idx as i64, e.stream_ts_ms, e.message],
                )?;
            }
            StoreMsg::Complete => complete = true,
            StoreMsg::FlushAndClose => break,
        }
    }

    flush_batches(&mut conn, &mut frames, &mut dets, &mut vlms, &mut metrics)?;
    if complete && let Some(run_id) = run_id {
        conn.execute("UPDATE runs SET status = 'complete' WHERE run_id = ?1", [run_id])?;
    }
    Ok(())
}

fn flush_batches(
    conn: &mut Connection,
    frames: &mut Vec<FrameEvent>,
    dets: &mut Vec<Detection>,
    vlms: &mut Vec<VlmEvent>,
    metrics: &mut Vec<WindowMetric>,
) -> Result<()> {
    if frames.is_empty() && dets.is_empty() && vlms.is_empty() && metrics.is_empty() {
        return Ok(());
    }

    let tx = conn.transaction()?;

    if !frames.is_empty() {
        let mut stmt = tx.prepare(
            "INSERT INTO frame_events (run_id, frame_idx, stream_ts_ms, start_ts_ms, end_ts_ms, latency_ms, dropped, deadline_missed)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        )?;
        for f in frames.drain(..) {
            stmt.execute(params![
                f.run_id,
                f.frame_idx as i64,
                f.stream_ts_ms,
                f.start_ts_ms,
                f.end_ts_ms,
                f.latency_ms,
                f.dropped,
                f.deadline_missed,
            ])?;
        }
    }

    if !dets.is_empty() {
        let mut stmt = tx.prepare(
            "INSERT INTO detections (run_id, frame_idx, stream_ts_ms, track_id, class_id, class_name, score, x1, y1, x2, y2)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        )?;
        for d in dets.drain(..) {
            stmt.execute(params![
                d.run_id,
                d.frame_idx as i64,
                d.stream_ts_ms,
                d.track_id,
                d.class_id,
                d.class_name,
                d.score,
                d.x1,
                d.y1,
                d.x2,
                d.y2,
            ])?;
        }
    }

    if !vlms.is_empty() {
        let mut stmt = tx.prepare(
            "INSERT INTO vlm_events (run_id, event_id, frame_start_idx, frame_end_idx, stream_ts_ms, ttft_ms, total_ms, event_type, text, structured_json, tokens_out, tokens_in, cached_tokens)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
        )?;
        for v in vlms.drain(..) {
            stmt.execute(params![
                v.run_id,
                v.event_id,
                v.frame_start_idx as i64,
                v.frame_end_idx as i64,
                v.stream_ts_ms,
                v.ttft_ms,
                v.total_ms,
                v.event_type,
                v.text,
                v.structured_json,
                v.tokens_out,
                v.tokens_in,
                v.cached_tokens,
            ])?;
        }
    }

    if !metrics.is_empty() {
        let mut stmt = tx.prepare(
            "INSERT INTO window_metrics (run_id, window_start_ms, window_end_ms, metric_name, metric_value, meta_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )?;
        for m in metrics.drain(..) {
            stmt.execute(params![
                m.run_id,
                m.window_start_ms,
                m.window_end_ms,
                m.metric_name,
                m.metric_value,
                m.meta_json,
            ])?;
        }
    }

    tx.commit()?;
    Ok(())
}

/// The setup of the latest run in a file, to check that another run can join its group.
pub struct LatestRun {
    pub group_id: String,
    pub config_json: String,
    pub video_sha256: String,
    pub hardware_info: String,
}

/// `None` if the file doesn't exist or has no runs.
pub fn latest_run(path: &Path) -> Result<Option<LatestRun>> {
    if !path.exists() {
        return Ok(None);
    }
    let conn = Connection::open(path)
        .with_context(|| format!("failed to open duckdb file {}", path.display()))?;
    // Also adds the columns that files from older versions lack.
    conn.execute_batch(SCHEMA_SQL)
        .context("failed to initialize duckdb schema")?;
    let mut stmt = conn.prepare(
        "SELECT COALESCE(group_id, run_id), config_json, video_sha256, hardware_info
         FROM runs ORDER BY created_at DESC LIMIT 1",
    )?;
    let mut rows = stmt.query([])?;
    Ok(match rows.next()? {
        Some(r) => Some(LatestRun {
            group_id: r.get(0)?,
            config_json: r.get(1)?,
            video_sha256: r.get(2)?,
            hardware_info: r.get(3)?,
        }),
        None => None,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct QueryTable {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

pub fn run_query(db_path: &Path, sql: &str) -> Result<QueryTable> {
    let conn = Connection::open(db_path)
        .with_context(|| format!("failed to open duckdb file {}", db_path.display()))?;
    let mut stmt = conn.prepare(sql)?;
    let mut rows_iter = stmt.query([])?;

    let col_count = rows_iter
        .as_ref()
        .map(|s| s.column_count())
        .unwrap_or(0);
    let columns = (0..col_count)
        .map(|i| {
            rows_iter
                .as_ref()
                .and_then(|s| s.column_name(i).ok().cloned())
                .unwrap_or_else(|| format!("col_{i}"))
        })
        .collect::<Vec<_>>();

    let mut rows = Vec::new();
    while let Some(row) = rows_iter.next()? {
        let mut vals = Vec::with_capacity(col_count);
        for i in 0..col_count {
            let v = row.get_ref(i)?;
            vals.push(format_value_ref(v));
        }
        rows.push(vals);
    }

    Ok(QueryTable { columns, rows })
}

fn format_value_ref(v: ValueRef<'_>) -> String {
    match v {
        ValueRef::Null => "NULL".to_string(),
        ValueRef::Boolean(b) => b.to_string(),
        ValueRef::TinyInt(n) => n.to_string(),
        ValueRef::SmallInt(n) => n.to_string(),
        ValueRef::Int(n) => n.to_string(),
        ValueRef::BigInt(n) => n.to_string(),
        ValueRef::HugeInt(n) => n.to_string(),
        ValueRef::UTinyInt(n) => n.to_string(),
        ValueRef::USmallInt(n) => n.to_string(),
        ValueRef::UInt(n) => n.to_string(),
        ValueRef::UBigInt(n) => n.to_string(),
        ValueRef::Float(f) => format!("{f:.4}"),
        ValueRef::Double(f) => format!("{f:.4}"),
        ValueRef::Text(bytes) => String::from_utf8_lossy(bytes).into_owned(),
        ValueRef::Blob(bytes) => format!("<blob {}B>", bytes.len()),
        other => format!("{other:?}"),
    }
}
