use crate::redact::hide_passwords;
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, unbounded};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread;

/// Stands in for the hash of a live stream. It says nothing about what the stream showed.
pub(crate) const LIVE_VIDEO: &str = "rtsp-live";

#[derive(Debug, Clone)]
pub struct Frame {
    pub index: u64,
    pub stream_ts_ms: f64,
    pub width: u32,
    pub height: u32,
    /// Packed RGB24 bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct VideoMeta {
    pub width: u32,
    pub height: u32,
    /// Size before any resizing.
    pub source_width: u32,
    pub source_height: u32,
    pub fps: f64,
    pub sha256: String,
}

pub trait VideoSource {
    fn meta(&self) -> &VideoMeta;
    fn next_frame(&mut self) -> Result<Option<Frame>>;
}

pub struct FfmpegVideoSource {
    meta: VideoMeta,
    decoder: Decoder,
    /// Read while opening the video, to learn the frame size.
    first: Option<FrameInfo>,
    /// Timestamp of the first frame, which counts as 0.
    start_ms: Option<f64>,
    frame_idx: u64,
    frame_bytes: usize,
}

impl FfmpegVideoSource {
    pub fn open(uri: &str, target_width: Option<u32>, target_height: Option<u32>) -> Result<Self> {
        check_exists(uri)?;
        let is_rtsp = is_rtsp(uri);

        let fps = probe_fps(uri)?;
        let sha256 = if is_rtsp {
            LIVE_VIDEO.to_string()
        } else {
            sha256_file(Path::new(uri))?
        };

        // showinfo reports each frame's time and size, after ffmpeg has applied any rotation.
        let mut filter = "showinfo=checksum=0".to_string();
        filter += &match (target_width, target_height) {
            (Some(w), Some(h)) => format!(",scale={w}:{h}"),
            // Keeps the shape. `other_side` below must round the same way.
            (Some(w), None) => format!(",scale={w}:max(1\\,round({w}*ih/iw))"),
            (None, Some(h)) => format!(",scale=max(1\\,round({h}*iw/ih)):{h}"),
            (None, None) => String::new(),
        };
        let mut decoder = Decoder::start(uri, is_rtsp, &filter)?;
        let first = decoder.next_info()?;
        let (out_w, out_h) = match (target_width, target_height) {
            (Some(w), Some(h)) => (w, h),
            (Some(w), None) => (w, other_side(w, first.height, first.width)),
            (None, Some(h)) => (other_side(h, first.width, first.height), h),
            (None, None) => (first.width, first.height),
        };

        Ok(Self {
            meta: VideoMeta {
                width: out_w,
                height: out_h,
                source_width: first.width,
                source_height: first.height,
                fps,
                sha256,
            },
            decoder,
            first: Some(first),
            start_ms: None,
            frame_idx: 0,
            frame_bytes: (out_w as usize) * (out_h as usize) * 3,
        })
    }
}

fn is_rtsp(uri: &str) -> bool {
    uri.starts_with("rtsp://") || uri.starts_with("rtsps://")
}

/// Streams aren't contacted, so they always pass.
pub(crate) fn check_exists(uri: &str) -> Result<()> {
    if !is_rtsp(uri) && !Path::new(uri).exists() {
        bail!("video file not found: {uri}");
    }
    Ok(())
}

/// The length that goes with `target` when a frame's sides are `other` and `side`.
fn other_side(target: u32, other: u32, side: u32) -> u32 {
    (target as f64 * other as f64 / side as f64)
        .round()
        .max(1.0) as u32
}

impl VideoSource for FfmpegVideoSource {
    fn meta(&self) -> &VideoMeta {
        &self.meta
    }

    fn next_frame(&mut self) -> Result<Option<Frame>> {
        let mut buf = vec![0u8; self.frame_bytes];
        let mut read = 0usize;
        while read < self.frame_bytes {
            let n = self
                .decoder
                .stdout
                .read(&mut buf[read..])
                .context("failed reading raw frame from ffmpeg")?;
            if n == 0 {
                self.decoder.finish()?;
                if read == 0 {
                    return Ok(None);
                }
                bail!(
                    "truncated frame from ffmpeg: expected {} bytes, got {}",
                    self.frame_bytes,
                    read
                );
            }
            read += n;
        }

        let info = match self.first.take() {
            Some(info) => info,
            None => self.decoder.next_info()?,
        };
        let index = self.frame_idx;
        self.frame_idx += 1;
        let stream_ts_ms = match info.ts_ms {
            Some(ts) => (ts - *self.start_ms.get_or_insert(ts)).max(0.0),
            // Some formats, such as raw H.264, don't store times.
            None => index as f64 / self.meta.fps * 1000.0,
        };

        Ok(Some(Frame {
            index,
            stream_ts_ms,
            width: self.meta.width,
            height: self.meta.height,
            rgb: buf,
        }))
    }
}

/// A running ffmpeg that writes raw frames to stdout and describes them on stderr.
struct Decoder {
    child: Child,
    stdout: BufReader<ChildStdout>,
    log: Receiver<LogLine>,
    /// Live streams can lose packets, so their decoding errors are only shown.
    live: bool,
    /// Length of one timestamp unit in seconds.
    time_base: Option<f64>,
}

#[derive(Debug, PartialEq)]
struct FrameInfo {
    ts_ms: Option<f64>,
    /// Size before any resizing.
    width: u32,
    height: u32,
}

#[derive(Debug, PartialEq)]
enum LogLine {
    TimeBase(f64),
    Frame {
        pts: Option<i64>,
        width: u32,
        height: u32,
    },
    Error(String),
}

impl Decoder {
    fn start(uri: &str, live: bool, filter: &str) -> Result<Self> {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-nostats", "-loglevel", "level+info"]);
        if live {
            cmd.args(["-rtsp_transport", "tcp"]);
        }
        // Without passthrough, ffmpeg repeats or drops frames to get a constant frame rate.
        cmd.args(["-i", uri, "-vf", filter, "-fps_mode", "passthrough"])
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd
            .spawn()
            .context("failed to spawn ffmpeg (is ffmpeg on PATH?)")?;
        let stdout = child
            .stdout
            .take()
            .context("failed to capture ffmpeg stdout")?;
        let stderr = child
            .stderr
            .take()
            .context("failed to capture ffmpeg stderr")?;

        // On its own thread, so ffmpeg never blocks on a full stderr pipe.
        let (tx, log) = unbounded();
        thread::spawn(move || {
            for line in BufReader::new(stderr).split(b'\n').map_while(Result::ok) {
                if let Some(line) = parse_log_line(&String::from_utf8_lossy(&line))
                    && tx.send(line).is_err()
                {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            stdout: BufReader::with_capacity(4 * 1024 * 1024, stdout),
            log,
            live,
            time_base: None,
        })
    }

    /// Describes the next frame. ffmpeg logs this before it writes the frame itself.
    fn next_info(&mut self) -> Result<FrameInfo> {
        while let Ok(line) = self.log.recv() {
            match line {
                LogLine::TimeBase(seconds) => self.time_base = Some(seconds),
                LogLine::Frame { pts, width, height } => {
                    let ts_ms = pts
                        .zip(self.time_base)
                        .map(|(pts, tb)| pts as f64 * tb * 1000.0);
                    return Ok(FrameInfo {
                        ts_ms,
                        width,
                        height,
                    });
                }
                LogLine::Error(message) => self.decoding_error(&message)?,
            }
        }
        self.finish()?;
        bail!("ffmpeg found no more video frames")
    }

    /// Call once stdout ends, to tell the end of the video from a failure.
    fn finish(&mut self) -> Result<()> {
        while let Ok(line) = self.log.recv() {
            if let LogLine::Error(message) = line {
                self.decoding_error(&message)?;
            }
        }
        let status = self.child.wait().context("failed waiting for ffmpeg")?;
        if !status.success() {
            bail!("ffmpeg failed ({status})");
        }
        Ok(())
    }

    fn decoding_error(&self, message: &str) -> Result<()> {
        if !self.live {
            bail!("ffmpeg couldn't decode the video cleanly: {message}");
        }
        eprintln!("warning: ffmpeg: {}", hide_passwords(message));
        Ok(())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Lines look like `[source @ 0x123] [level] message`, where the source is optional.
fn parse_log_line(line: &str) -> Option<LogLine> {
    let line = line.trim();
    let (source, rest) = match line.split_once("] [") {
        Some((source, rest)) if source.contains(" @ 0x") => (source, rest),
        _ => ("", line.strip_prefix('[')?),
    };
    let (level, message) = rest.split_once("] ")?;
    if matches!(level, "error" | "fatal" | "panic") {
        return Some(LogLine::Error(message.trim().to_string()));
    }
    if !source.contains("showinfo") {
        return None;
    }
    if let Some(rest) = message.strip_prefix("config in time_base: ") {
        return parse_rate(rest.split(',').next()?).map(LogLine::TimeBase);
    }
    if !message.starts_with("n:") {
        return None;
    }
    let (_, pts) = message.split_once(" pts:")?;
    let (width, height) = message
        .split_whitespace()
        .find_map(|field| field.strip_prefix("s:"))?
        .split_once('x')?;
    Some(LogLine::Frame {
        pts: pts.split_whitespace().next()?.parse().ok(), // `NOPTS` when the file has no times
        width: width.parse().ok()?,
        height: height.parse().ok()?,
    })
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    streams: Vec<FfprobeStream>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
}

fn probe_fps(uri: &str) -> Result<f64> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate",
            "-of",
            "json",
            uri,
        ])
        .output()
        .context("failed to run ffprobe (is ffprobe on PATH?)")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffprobe failed for {uri}: {}", stderr.trim());
    }

    let parsed: FfprobeOutput =
        serde_json::from_slice(&output.stdout).context("failed to parse ffprobe JSON output")?;
    let stream = parsed
        .streams
        .into_iter()
        .next()
        .context("no video stream found")?;

    Ok(stream
        .avg_frame_rate
        .as_deref()
        .and_then(parse_rate)
        .filter(|v| *v > 0.0)
        .or_else(|| stream.r_frame_rate.as_deref().and_then(parse_rate))
        .filter(|v| *v > 0.0)
        .unwrap_or(30.0))
}

fn parse_rate(raw: &str) -> Option<f64> {
    let (num, den) = raw.split_once('/')?;
    let n: f64 = num.parse().ok()?;
    let d: f64 = den.parse().ok()?;
    if d == 0.0 { None } else { Some(n / d) }
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open {} for hashing", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A folder for generated clips, removed when the test ends.
    struct Clips(PathBuf);

    impl Clips {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!("streamdiff-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        /// Runs ffmpeg with `args`, writing `name`.
        fn make(&self, name: &str, args: &[&str]) -> String {
            let path = self.0.join(name).to_str().unwrap().to_string();
            let status = Command::new("ffmpeg")
                .args(["-loglevel", "error", "-nostdin"])
                .args(args)
                .arg(&path)
                .status()
                .unwrap();
            assert!(status.success());
            path
        }

        /// 64x32, red on top and blue below, tagged to be shown rotated by 90 degrees.
        fn rotated(&self) -> String {
            let flat = self.make(
                "flat.mp4",
                &[
                    "-f",
                    "lavfi",
                    "-i",
                    "color=red:s=64x16:r=10:d=0.5,pad=64:32:0:0:blue",
                    "-pix_fmt",
                    "yuv420p",
                ],
            );
            self.make(
                "rotated.mp4",
                &["-display_rotation", "90", "-i", &flat, "-c", "copy"],
            )
        }
    }

    impl Drop for Clips {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn read_all(source: &mut FfmpegVideoSource) -> Result<Vec<Frame>> {
        std::iter::from_fn(|| source.next_frame().transpose()).collect()
    }

    #[test]
    fn rotated_video_is_decoded_upright() {
        let clips = Clips::new();
        let mut source = FfmpegVideoSource::open(&clips.rotated(), None, None).unwrap();
        let frame = source.next_frame().unwrap().unwrap();
        assert_eq!((frame.width, frame.height), (32, 64));
        // Red and blue now sit side by side, so every row looks the same.
        let is_red = |x: usize, y: usize| {
            let p = (y * 32 + x) * 3;
            frame.rgb[p] > frame.rgb[p + 2]
        };
        for y in 0..64 {
            assert_eq!(
                (is_red(4, y), is_red(28, y)),
                (is_red(4, 0), !is_red(4, 0)),
                "row {y}"
            );
        }
    }

    #[test]
    fn resizing_a_rotated_video_keeps_its_upright_source_size() {
        let clips = Clips::new();
        let source = FfmpegVideoSource::open(&clips.rotated(), Some(20), Some(40)).unwrap();
        let m = source.meta();
        assert_eq!((m.source_width, m.source_height), (32, 64));
        assert_eq!((m.width, m.height), (20, 40));
    }

    #[test]
    fn setting_one_side_keeps_the_shape() {
        let clips = Clips::new();
        let path = clips.make(
            "wide.mp4",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc=s=320x180:r=10:d=0.3",
                "-pix_fmt",
                "yuv420p",
            ],
        );
        // The upright size of the rotated clip is 32x64. 101 / 320 * 180 is 56.8.
        for (path, w, h, expected) in [
            (path.clone(), Some(160), None, (160, 90)),
            (path.clone(), None, Some(90), (160, 90)),
            (path.clone(), Some(101), None, (101, 57)),
            (path.clone(), Some(1), None, (1, 1)),
            (path, Some(160), Some(160), (160, 160)),
            (clips.rotated(), Some(16), None, (16, 32)),
        ] {
            let mut source = FfmpegVideoSource::open(&path, w, h).unwrap();
            assert_eq!((source.meta().width, source.meta().height), expected);
            // Frames would come out torn or cut short if ffmpeg used another size.
            let frames = read_all(&mut source).unwrap();
            assert!(frames.len() >= 3, "{}", frames.len());
        }
    }

    #[test]
    fn variable_frame_rate_video_keeps_its_own_frames_and_times() {
        let clips = Clips::new();
        // 30 fps for a second, then every third frame.
        let path = clips.make(
            "vfr.mp4",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc=s=64x32:r=30:d=2",
                "-vf",
                "select='lt(n,30)+not(mod(n,3))'",
                "-fps_mode",
                "vfr",
                "-pix_fmt",
                "yuv420p",
            ],
        );
        let mut source = FfmpegVideoSource::open(&path, None, None).unwrap();
        let times: Vec<f64> = read_all(&mut source)
            .unwrap()
            .iter()
            .map(|f| f.stream_ts_ms)
            .collect();
        let expected: Vec<f64> = (0..60)
            .filter(|n| *n < 30 || n % 3 == 0)
            .map(|n| n as f64 * 1000.0 / 30.0)
            .collect();
        assert_eq!(times.len(), expected.len());
        for (got, want) in times.iter().zip(&expected) {
            assert!((got - want).abs() < 1.0, "{got} vs {want}");
        }
    }

    #[test]
    fn times_count_from_the_first_frame() {
        let clips = Clips::new();
        let path = clips.make(
            "late.mkv",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc=s=64x32:r=10:d=0.5",
                "-output_ts_offset",
                "5",
            ],
        );
        let mut source = FfmpegVideoSource::open(&path, None, None).unwrap();
        let times: Vec<f64> = read_all(&mut source)
            .unwrap()
            .iter()
            .map(|f| f.stream_ts_ms)
            .collect();
        assert_eq!(times, [0.0, 100.0, 200.0, 300.0, 400.0]);
    }

    #[test]
    fn damaged_video_is_an_error() {
        let clips = Clips::new();
        let path = clips.make(
            "damaged.ts",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc=s=320x240:r=30:d=3",
                "-c:v",
                "mpeg4",
                "-pix_fmt",
                "yuv420p",
            ],
        );
        let mut bytes = std::fs::read(&path).unwrap();
        let third = bytes.len() / 3;
        bytes[third..].fill(0);
        std::fs::write(&path, bytes).unwrap();

        let result = FfmpegVideoSource::open(&path, None, None)
            .and_then(|mut s| read_all(&mut s))
            .map(|f| f.len());
        let err = format!(
            "{:#}",
            result.expect_err("a damaged file must not look complete")
        );
        assert!(err.contains("ffmpeg"), "{err}");
    }

    #[test]
    fn reads_ffmpeg_log_lines() {
        let frame = |pts: &str| {
            parse_log_line(&format!(
                "[Parsed_showinfo_0 @ 0x14f0] [info] n:   1 pts: {pts} pts_time:0.03 fmt:yuv420p sar:1/1 s:240x320 i:P"
            ))
        };
        let info = |pts| {
            Some(LogLine::Frame {
                pts,
                width: 240,
                height: 320,
            })
        };
        assert_eq!(frame("   512"), info(Some(512)));
        assert_eq!(frame("NOPTS"), info(None));
        assert_eq!(
            parse_log_line(
                "[Parsed_showinfo_0 @ 0x14f0] [info] config in time_base: 1/50, frame_rate: 25/1"
            ),
            Some(LogLine::TimeBase(0.02))
        );
        let error = |m: &str| Some(LogLine::Error(m.to_string()));
        assert_eq!(
            parse_log_line("[mpeg4 @ 0x12] [error] Error at MB: 243"),
            error("Error at MB: 243")
        );
        assert_eq!(
            parse_log_line("[fatal] no such filter"),
            error("no such filter")
        );
        // A title that looks like an error isn't one.
        assert_eq!(
            parse_log_line("[info]     title           : [error] x"),
            None
        );
    }

    #[test]
    fn parses_rational_frame_rates() {
        assert!((parse_rate("30000/1001").unwrap() - 29.97002997).abs() < 1e-4);
        assert_eq!(parse_rate("30/1"), Some(30.0));
        assert_eq!(parse_rate("0/0"), None);
    }
}
