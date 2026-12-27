use crate::schema::{Detection, FrameError, FrameEvent, RunMeta, VlmEvent, WindowMetric};
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Sender, bounded};
use duckdb::types::ValueRef;
use duckdb::{AccessMode, Config, Connection, params};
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
    group_id        TEXT, -- shared by repeated runs of one setup, over all its clips
    tool_version    TEXT,
    build_profile   TEXT, -- 'debug' or 'release'
    model_sha256    TEXT, -- NULL if the runner doesn't load a model file itself
    status          TEXT, -- 'running' until the run finishes, then 'complete'. 'starting' isn't a run; see mark_starting
    clip            TEXT -- NULL if the config has a single video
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
ALTER TABLE runs ADD COLUMN IF NOT EXISTS tool_version TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS build_profile TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS model_sha256 TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS clip TEXT;
ALTER TABLE vlm_events ADD COLUMN IF NOT EXISTS tokens_in BIGINT;
ALTER TABLE vlm_events ADD COLUMN IF NOT EXISTS cached_tokens BIGINT;
"#;

enum StoreMsg {
    Run(Box<RunMeta>),
    Frame(FrameEvent),
    Detections(Vec<Detection>),
    VlmEvents(Vec<VlmEvent>),
    WindowMetrics(Vec<WindowMetric>),
    FrameError(FrameError),
    /// Reply once everything before this is dealt with.
    Sync(Sender<()>),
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
        self.send(StoreMsg::Run(Box::new(meta)))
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

    /// Waits until the writer has nothing left to do. Partly filled batches stay in memory.
    pub fn wait_until_idle(&self) -> Result<()> {
        let (done, idle) = bounded(1);
        self.send(StoreMsg::Sync(done))?;
        idle.recv().context("duckdb writer thread disconnected")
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
                    "INSERT OR REPLACE INTO runs (run_id, model_name, model_version, runtime, clock_mode, video_uri, video_sha256, hardware_info, config_json, created_at, group_id, source_width, source_height, frame_width, frame_height, tool_version, build_profile, model_sha256, clip, status)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, 'running')",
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
                        r.tool_version,
                        r.build_profile,
                        r.model_sha256,
                        r.clip,
                    ],
                )?;
                conn.execute("DELETE FROM runs WHERE status = ?1", [STARTING])?;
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
            StoreMsg::Sync(done) => {
                let _ = done.send(());
            }
            StoreMsg::Complete => complete = true,
            StoreMsg::FlushAndClose => break,
        }
    }

    flush_batches(&mut conn, &mut frames, &mut dets, &mut vlms, &mut metrics)?;
    if complete && let Some(run_id) = run_id {
        conn.execute(
            "UPDATE runs SET status = 'complete' WHERE run_id = ?1",
            [run_id],
        )?;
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

    // Appenders are much faster than INSERT. They fill columns in order, which is safe for these
    // two tables because no version has added columns to them.
    if !frames.is_empty() {
        let mut rows = tx.appender("frame_events")?;
        for f in frames.drain(..) {
            rows.append_row(params![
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
        rows.flush()?;
    }

    if !dets.is_empty() {
        let mut rows = tx.appender("detections")?;
        for d in dets.drain(..) {
            rows.append_row(params![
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
        rows.flush()?;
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

/// `runs.status` of the mark left by `mark_starting`.
pub(crate) const STARTING: &str = "starting";

/// Notes that a new set of runs is about to be recorded in `path`, so that if it never starts, the
/// older results can't be mistaken for it. The first run that starts removes the note.
///
/// Does nothing if the file doesn't exist or has no runs.
pub fn mark_starting(path: &Path) -> Result<()> {
    if latest_run(path, None)?.is_none() {
        return Ok(());
    }
    let conn = Connection::open(path)
        .with_context(|| format!("failed to open duckdb file {}", path.display()))?;
    conn.execute(
        "INSERT OR REPLACE INTO runs (run_id, created_at, status) VALUES (?1, ?2, ?1)",
        params![STARTING, chrono::Utc::now().to_rfc3339()],
    )?;
    Ok(())
}

/// The setup of the latest run in a file, to check that another run can join its group.
pub struct LatestRun {
    pub group_id: String,
    pub config_json: String,
    /// The video last used for the clip being added. `None` if the group doesn't have it yet.
    pub video_sha256: Option<String>,
    pub runtime: String,
    pub hardware_info: String,
    /// These are `None` in files from older versions. `model_sha256` can also be `None` because
    /// the runner has no model file.
    pub tool_version: Option<String>,
    pub build_profile: Option<String>,
    pub model_sha256: Option<String>,
}

/// `None` if the file doesn't exist or has no runs. `clip` is the one about to be recorded.
pub fn latest_run(path: &Path, clip: Option<&str>) -> Result<Option<LatestRun>> {
    if !path.exists() {
        return Ok(None);
    }
    let conn = Connection::open(path)
        .with_context(|| format!("failed to open duckdb file {}", path.display()))?;
    // Also adds the columns that files from older versions lack.
    conn.execute_batch(SCHEMA_SQL)
        .context("failed to initialize duckdb schema")?;
    let mut stmt = conn.prepare(
        "SELECT COALESCE(group_id, run_id), config_json,
                (SELECT video_sha256 FROM runs v
                 WHERE COALESCE(v.group_id, v.run_id) = COALESCE(r.group_id, r.run_id)
                   AND v.clip IS NOT DISTINCT FROM ?1
                 ORDER BY v.created_at DESC LIMIT 1),
                hardware_info, tool_version, build_profile, model_sha256, runtime
         FROM runs r WHERE status IS DISTINCT FROM ?2 ORDER BY created_at DESC LIMIT 1",
    )?;
    let mut rows = stmt.query(params![clip, STARTING])?;
    Ok(match rows.next()? {
        Some(r) => Some(LatestRun {
            group_id: r.get(0)?,
            config_json: r.get(1)?,
            video_sha256: r.get(2)?,
            hardware_info: r.get(3)?,
            tool_version: r.get(4)?,
            build_profile: r.get(5)?,
            model_sha256: r.get(6)?,
            runtime: r.get(7)?,
        }),
        None => None,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct QueryTable {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

/// Opens an existing run file. Plain `Connection::open` would create a missing one.
pub(crate) fn open_read_only(path: &Path) -> Result<Connection> {
    if !path.exists() {
        bail!("run file not found: {}", path.display());
    }
    let config = Config::default().access_mode(AccessMode::ReadOnly)?;
    Connection::open_with_flags(path, config)
        .with_context(|| format!("failed to open duckdb file {}", path.display()))
}

/// Runs SQL against a run file. Numbers keep their full precision, so other tools can use them.
pub fn run_query(db_path: &Path, sql: &str) -> Result<QueryTable> {
    query(db_path, sql, None)
}

/// Like `run_query`, with floating-point numbers rounded to `decimals` places for reading.
pub fn run_query_rounded(db_path: &Path, sql: &str, decimals: usize) -> Result<QueryTable> {
    query(db_path, sql, Some(decimals))
}

fn query(db_path: &Path, sql: &str, decimals: Option<usize>) -> Result<QueryTable> {
    let conn = open_read_only(db_path)?;
    let mut stmt = conn.prepare(sql)?;
    let mut rows_iter = stmt.query([])?;

    let col_count = rows_iter.as_ref().map(|s| s.column_count()).unwrap_or(0);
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
            vals.push(format_value_ref(v, decimals));
        }
        rows.push(vals);
    }

    Ok(QueryTable { columns, rows })
}

fn format_value_ref(v: ValueRef<'_>, decimals: Option<usize>) -> String {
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
        // Without a precision, Rust prints the shortest number that reads back as the same value.
        ValueRef::Float(f) => decimals.map_or_else(|| f.to_string(), |n| format!("{f:.n$}")),
        ValueRef::Double(f) => decimals.map_or_else(|| f.to_string(), |n| format!("{f:.n$}")),
        ValueRef::Decimal(d) => d.to_string(),
        ValueRef::Text(bytes) => String::from_utf8_lossy(bytes).into_owned(),
        ValueRef::Blob(bytes) => format!("<blob {}B>", bytes.len()),
        other => format!("{other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn a_missing_file_is_an_error_and_is_not_created() {
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let result = run_query(&path, "SELECT 1");
        let created = path.exists();
        let _ = std::fs::remove_file(&path);
        assert!(!created);
        let err = format!("{:#}", result.unwrap_err());
        assert!(err.contains(path.to_str().unwrap()), "{err}");
    }

    #[test]
    fn queries_keep_full_precision_unless_asked_to_round() {
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE t AS SELECT 0.00123456::FLOAT AS f, 1::DOUBLE / 3 AS d, 1.50 AS n, 7 AS i").unwrap();
        drop(conn);
        let exact = run_query(&path, "SELECT * FROM t").unwrap().rows.remove(0);
        let rounded = run_query_rounded(&path, "SELECT * FROM t", 4).unwrap().rows;
        std::fs::remove_file(&path).unwrap();
        assert_eq!(exact[0].parse::<f32>().unwrap(), 0.00123456);
        assert_eq!(exact[1].parse::<f64>().unwrap(), 1.0 / 3.0);
        assert_eq!(exact[2..], ["1.50", "7"]);
        assert_eq!(rounded, [["0.0012", "0.3333", "1.50", "7"]]);
    }

    #[test]
    fn queries_cannot_change_a_run_file() {
        let path = std::env::temp_dir().join(format!("streamdiff-{}.duckdb", Uuid::new_v4()));
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE t AS SELECT 7 AS n")
            .unwrap();
        drop(conn);
        let deleted = run_query(&path, "DELETE FROM t");
        let left = run_query(&path, "SELECT n FROM t").unwrap().rows;
        std::fs::remove_file(&path).unwrap();
        assert_eq!(left, [["7"]]);
        let err = format!("{:#}", deleted.unwrap_err());
        assert!(err.contains("read-only"), "{err}");
    }
}
