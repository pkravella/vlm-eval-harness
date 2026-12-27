//! Runs any program as a model. The program is started once, reads frames on stdin and writes one
//! JSON reply per frame on stdout. Each frame is a JSON header line followed by raw RGB bytes.

use crate::runner::{Runner, RunnerOutput};
use crate::schema::{Detection, VlmEvent};
use crate::video::Frame;
use crate::vlm::extract_structured_json;
use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use uuid::Uuid;

/// How long a program gets to exit by itself after its input closes.
const EXIT_GRACE: Duration = Duration::from_secs(2);

#[derive(Serialize)]
struct FrameHeader {
    frame_idx: u64,
    stream_ts_ms: f64,
    width: u32,
    height: u32,
    format: &'static str,
    bytes: usize,
}

/// Unknown fields are rejected, so a misspelled `detections` doesn't read as "nothing found".
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    frame_idx: u64,
    #[serde(default)]
    detections: Vec<ReplyDetection>,
    text: Option<String>,
    ttft_ms: Option<f64>,
    tokens_out: Option<i64>,
    #[serde(default)]
    skipped: bool,
    error: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplyDetection {
    class_name: String,
    /// `x1, y1, x2, y2` in pixels of the frame that was sent.
    #[serde(rename = "box")]
    xyxy: [f32; 4],
    #[serde(default = "default_score")]
    score: f32,
    #[serde(default)]
    class_id: i32,
    track_id: Option<i64>,
}

fn default_score() -> f32 {
    1.0
}

pub struct StdioRunner {
    program: String,
    child: Child,
    /// `None` once the input is closed.
    frames: Option<Sender<Vec<u8>>>,
    replies: Receiver<std::io::Result<String>>,
    timeout: Duration,
}

impl StdioRunner {
    pub fn new(command: &[String], timeout: Duration) -> Result<Self> {
        let Some((program, args)) = command.split_first() else {
            bail!("stdio_jsonl needs a command, e.g. command = [\"python3\", \"my_model.py\"]");
        };
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("failed to start '{program}'"))?;
        let stdin = child.stdin.take().context("program has no stdin")?;
        let stdout = child.stdout.take().context("program has no stdout")?;

        // Reading and writing happen on their own threads so a stuck program can't block us.
        let (frames, frames_rx) = unbounded::<Vec<u8>>();
        let (replies_tx, replies) = unbounded();
        thread::spawn(move || write_frames(stdin, frames_rx));
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if replies_tx.send(line).is_err() {
                    break;
                }
            }
        });

        Ok(Self {
            program: program.clone(),
            child,
            frames: Some(frames),
            replies,
            timeout,
        })
    }

    fn read_reply(&mut self) -> Result<Reply> {
        let line = match self.replies.recv_timeout(self.timeout) {
            Ok(line) => line.with_context(|| format!("failed to read from '{}'", self.program))?,
            Err(RecvTimeoutError::Timeout) => {
                let _ = self.child.kill();
                bail!(
                    "'{}' sent no reply within {}s (timeout_secs)",
                    self.program,
                    self.timeout.as_secs_f64()
                );
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(match self.wait_for_exit(EXIT_GRACE) {
                    Some(status) => anyhow!("'{}' stopped early ({status})", self.program),
                    None => anyhow!("'{}' closed its output", self.program),
                });
            }
        };
        serde_json::from_str(&line).with_context(|| {
            let shown: String = line.chars().take(200).collect();
            format!(
                "bad reply from '{}': {shown:?} (stdout is for JSON replies only; print logs to stderr)",
                self.program
            )
        })
    }

    fn wait_for_exit(&mut self, limit: Duration) -> Option<ExitStatus> {
        let start = Instant::now();
        loop {
            if let Ok(Some(status)) = self.child.try_wait() {
                return Some(status);
            }
            if start.elapsed() >= limit {
                return None;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}

fn write_frames(mut stdin: ChildStdin, frames: Receiver<Vec<u8>>) {
    for message in frames {
        // If the program has exited, the reading side reports it.
        if stdin
            .write_all(&message)
            .and_then(|()| stdin.flush())
            .is_err()
        {
            break;
        }
    }
}

impl Runner for StdioRunner {
    fn runtime_name(&self) -> &'static str {
        "stdio-jsonl"
    }

    fn run_frame(&mut self, run_id: &str, frame: &Frame) -> Result<RunnerOutput> {
        let mut message = serde_json::to_vec(&FrameHeader {
            frame_idx: frame.index,
            stream_ts_ms: frame.stream_ts_ms,
            width: frame.width,
            height: frame.height,
            format: "rgb24",
            bytes: frame.rgb.len(),
        })?;
        message.push(b'\n');
        message.extend_from_slice(&frame.rgb);

        let start = Instant::now();
        if let Some(frames) = &self.frames {
            // Only fails if the program has gone away, which read_reply reports.
            let _ = frames.send(message);
        }
        let reply = self.read_reply()?;
        let total_ms = start.elapsed().as_secs_f64() * 1000.0;

        if reply.frame_idx != frame.index {
            bail!(
                "'{}' replied for frame {} when it was sent frame {}; it must send exactly one reply per frame, in order",
                self.program,
                reply.frame_idx,
                frame.index
            );
        }
        if reply.skipped || reply.error.is_some() {
            return Ok(RunnerOutput {
                skipped: reply.skipped && reply.error.is_none(),
                error: reply.error,
                ..Default::default()
            });
        }

        let mut detections = Vec::with_capacity(reply.detections.len());
        let mut tracks = BTreeSet::new();
        for d in reply.detections {
            // Two objects can't be the same track, and scoring them would give a number that means nothing.
            // Trackers that run per class may each count from 1, though.
            if let Some(id) = d.track_id
                && !tracks.insert((d.class_name.clone(), id))
            {
                bail!(
                    "'{}' used track_id {id} for more than one '{}' on frame {}; each object needs its own, or none",
                    self.program,
                    d.class_name,
                    frame.index
                );
            }
            let [x1, y1, x2, y2] = d.xyxy;
            if x2 < x1 || y2 < y1 || !d.xyxy.iter().all(|v| v.is_finite()) {
                bail!(
                    "'{}' sent box {:?} for '{}' on frame {}; boxes must be [x1, y1, x2, y2] in pixels",
                    self.program,
                    d.xyxy,
                    d.class_name,
                    frame.index
                );
            }
            detections.push(Detection {
                run_id: run_id.to_string(),
                frame_idx: frame.index,
                stream_ts_ms: frame.stream_ts_ms,
                track_id: d.track_id,
                class_id: d.class_id,
                class_name: d.class_name,
                score: d.score,
                x1,
                y1,
                x2,
                y2,
            });
        }
        let vlm_events = reply
            .text
            .map(|text| VlmEvent {
                run_id: run_id.to_string(),
                event_id: Uuid::new_v4().to_string(),
                frame_start_idx: frame.index,
                frame_end_idx: frame.index,
                stream_ts_ms: frame.stream_ts_ms,
                ttft_ms: reply.ttft_ms.unwrap_or(total_ms),
                total_ms,
                event_type: "caption".to_string(),
                structured_json: extract_structured_json(&text),
                text,
                tokens_out: reply.tokens_out,
                tokens_in: None,
                cached_tokens: None,
            })
            .into_iter()
            .collect();

        Ok(RunnerOutput {
            detections,
            vlm_events,
            ..Default::default()
        })
    }
}

impl Drop for StdioRunner {
    fn drop(&mut self) {
        // Closing its input tells the program to finish.
        self.frames = None;
        if self.wait_for_exit(EXIT_GRACE).is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Starts a shell script that runs `body` for each frame, with the header line in `$h`, the
    /// pixels in `$px` and the frame number in `$i`.
    fn runner(body: &str) -> StdioRunner {
        let script = format!(
            "i=0; while read -r h; do px=$(dd bs=1 count=12 2>/dev/null | od -An -v -tu1 | tr -s ' \n' ' '); {body}
             i=$((i+1)); done"
        );
        start(&["sh", "-c", &script], Duration::from_secs(10)).unwrap()
    }

    fn start(command: &[&str], timeout: Duration) -> Result<StdioRunner> {
        let command: Vec<String> = command.iter().map(|s| s.to_string()).collect();
        StdioRunner::new(&command, timeout)
    }

    /// A 2x2 frame whose bytes include newlines, which must not be read as line breaks.
    fn frame(index: u64) -> Frame {
        Frame {
            index,
            stream_ts_ms: index as f64 * 40.0,
            width: 2,
            height: 2,
            rgb: vec![10, 10, 13, 0, 255, 34, 10, 1, 2, 3, 4, 10],
        }
    }

    fn error_for(body: &str) -> String {
        let err = runner(body).run_frame("r", &frame(0)).unwrap_err();
        format!("{err:#}")
    }

    #[test]
    fn detections_come_back_for_each_frame() {
        let mut r = runner(
            r#"echo "{\"frame_idx\":$i,\"detections\":[{\"class_name\":\"cat\",\"box\":[1,2,3.5,4],\"score\":0.5,\"track_id\":7,\"class_id\":3},{\"class_name\":\"dog\",\"box\":[0,0,1,1]}]}""#,
        );
        for i in 0..3 {
            let out = r.run_frame("run-1", &frame(i)).unwrap();
            assert_eq!(out.detections.len(), 2);
            let d = &out.detections[0];
            assert_eq!(
                (d.run_id.as_str(), d.frame_idx, d.stream_ts_ms),
                ("run-1", i, i as f64 * 40.0)
            );
            assert_eq!(
                (d.class_name.as_str(), d.class_id, d.track_id),
                ("cat", 3, Some(7))
            );
            assert_eq!(
                (d.score, [d.x1, d.y1, d.x2, d.y2]),
                (0.5, [1.0, 2.0, 3.5, 4.0])
            );
            let d = &out.detections[1];
            assert_eq!((d.score, d.track_id), (1.0, None));
            assert!(!out.skipped && out.error.is_none() && out.vlm_events.is_empty());
        }
    }

    #[test]
    fn the_program_gets_the_header_and_exact_pixels() {
        let mut r = runner(
            r#"t=$(printf '%s |%s' "$h" "$px" | sed 's/"/\\"/g'); printf '{"frame_idx":%s,"text":"%s"}\n' "$i" "$t""#,
        );
        r.run_frame("r", &frame(0)).unwrap();
        let out = r.run_frame("r", &frame(1)).unwrap();
        let (header, pixels) = out.vlm_events[0].text.split_once('|').unwrap();
        let header: serde_json::Value = serde_json::from_str(header).unwrap();
        assert_eq!(
            header,
            serde_json::json!({
                "frame_idx": 1, "stream_ts_ms": 40.0, "width": 2, "height": 2,
                "format": "rgb24", "bytes": 12
            })
        );
        assert_eq!(pixels.trim(), "10 10 13 0 255 34 10 1 2 3 4 10");
    }

    #[test]
    fn text_replies_become_vlm_events() {
        let mut r = runner(
            r#"echo '{"frame_idx":0,"text":"{\"hazard\": true}","ttft_ms":1.5,"tokens_out":9}'"#,
        );
        let out = r.run_frame("run-1", &frame(0)).unwrap();
        let ev = &out.vlm_events[0];
        assert_eq!(ev.structured_json.as_deref(), Some(r#"{"hazard":true}"#));
        assert_eq!((ev.ttft_ms, ev.tokens_out), (1.5, Some(9)));
        assert!(ev.total_ms > 0.0);
    }

    #[test]
    fn a_program_can_skip_a_frame_or_report_an_error_and_continue() {
        let mut r = runner(
            r#"case $i in 0) echo '{"frame_idx":0,"skipped":true}';; 1) echo '{"frame_idx":1,"error":"out of memory"}';; *) echo "{\"frame_idx\":$i}";; esac"#,
        );
        assert!(r.run_frame("r", &frame(0)).unwrap().skipped);
        assert_eq!(
            r.run_frame("r", &frame(1)).unwrap().error.as_deref(),
            Some("out of memory")
        );
        assert!(r.run_frame("r", &frame(2)).unwrap().error.is_none());
    }

    #[test]
    fn track_ids_can_repeat_across_classes_and_frames_or_be_missing() {
        let mut r = runner(
            r#"echo "{\"frame_idx\":$i,\"detections\":[{\"class_name\":\"a\",\"box\":[0,0,1,1],\"track_id\":1},{\"class_name\":\"b\",\"box\":[0,0,1,1],\"track_id\":1},{\"class_name\":\"a\",\"box\":[0,0,1,1]},{\"class_name\":\"a\",\"box\":[0,0,1,1]}]}""#,
        );
        for i in 0..2 {
            assert_eq!(r.run_frame("r", &frame(i)).unwrap().detections.len(), 4);
        }
    }

    #[test]
    fn bad_replies_are_clear_errors() {
        let stray = error_for("echo Loading model...");
        assert!(
            stray.contains("Loading model...") && stray.contains("stderr"),
            "{stray}"
        );
        // A typo must not look like "nothing detected".
        assert!(error_for(r#"echo '{"frame_idx":0,"detection":[]}'"#).contains("detection"));
        let wrong = error_for(r#"echo '{"frame_idx":4}'"#);
        assert!(
            wrong.contains("frame 4") && wrong.contains("frame 0"),
            "{wrong}"
        );
        let boxed = error_for(
            r#"echo '{"frame_idx":0,"detections":[{"class_name":"a","box":[5,5,2,2]}]}'"#,
        );
        assert!(boxed.contains("x1, y1, x2, y2"), "{boxed}");
        let repeated = error_for(
            r#"echo '{"frame_idx":0,"detections":[{"class_name":"a","box":[0,0,1,1],"track_id":4},{"class_name":"a","box":[5,5,9,9],"track_id":4}]}'"#,
        );
        assert!(
            repeated.contains("track_id 4") && repeated.contains("frame 0"),
            "{repeated}"
        );
    }

    #[test]
    fn a_program_that_exits_is_reported_with_its_status() {
        assert!(error_for("exit 3").contains('3'));
        let err = start(&["/no/such/program"], Duration::from_secs(1))
            .err()
            .unwrap();
        assert!(format!("{err:#}").contains("/no/such/program"));
        assert!(start(&[], Duration::from_secs(1)).is_err());
    }

    #[test]
    fn a_hung_program_times_out_even_if_it_never_reads() {
        let mut big = frame(0);
        big.rgb = vec![0; 4_000_000]; // more than a pipe holds
        let started = Instant::now();
        let mut r = start(&["sleep", "30"], Duration::from_millis(300)).unwrap();
        let err = format!("{:#}", r.run_frame("r", &big).unwrap_err());
        drop(r);
        assert!(err.contains("0.3"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn the_program_gets_to_clean_up_when_the_run_ends() {
        let path = std::env::temp_dir().join(format!("streamdiff-{}", uuid::Uuid::new_v4()));
        let script = format!("cat >/dev/null; echo done > '{}'", path.display());
        drop(start(&["sh", "-c", &script], Duration::from_secs(5)).unwrap());
        let written = std::fs::read_to_string(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(written.unwrap(), "done\n");
    }
}
