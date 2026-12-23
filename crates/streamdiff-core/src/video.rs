use anyhow::{Context, Result, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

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
    child: Child,
    stdout: BufReader<ChildStdout>,
    frame_idx: u64,
    frame_bytes: usize,
}

impl FfmpegVideoSource {
    pub fn open(uri: &str, target_width: Option<u32>, target_height: Option<u32>) -> Result<Self> {
        let is_rtsp = uri.starts_with("rtsp://") || uri.starts_with("rtsps://");
        if !is_rtsp && !Path::new(uri).exists() {
            bail!("video file not found: {uri}");
        }

        let probed = probe_video(uri)?;
        let out_w = target_width.unwrap_or(probed.width);
        let out_h = target_height.unwrap_or(probed.height);
        let sha256 = if is_rtsp {
            "rtsp-live".to_string()
        } else {
            sha256_file(Path::new(uri))?
        };

        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-loglevel", "error"]);
        if is_rtsp {
            cmd.args(["-rtsp_transport", "tcp"]);
        }
        cmd.args(["-i", uri]);
        if target_width.is_some() || target_height.is_some() {
            cmd.args(["-vf", &format!("scale={out_w}:{out_h}")]);
        }
        cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        let mut child = cmd
            .spawn()
            .context("failed to spawn ffmpeg (is ffmpeg on PATH?)")?;
        let stdout = child
            .stdout
            .take()
            .context("failed to capture ffmpeg stdout")?;

        let frame_bytes = (out_w as usize) * (out_h as usize) * 3;

        Ok(Self {
            meta: VideoMeta {
                width: out_w,
                height: out_h,
                source_width: probed.width,
                source_height: probed.height,
                fps: probed.fps,
                sha256,
            },
            child,
            stdout: BufReader::with_capacity(frame_bytes.min(4 * 1024 * 1024), stdout),
            frame_idx: 0,
            frame_bytes,
        })
    }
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
                .stdout
                .read(&mut buf[read..])
                .context("failed reading raw frame from ffmpeg")?;
            if n == 0 {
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

        let index = self.frame_idx;
        self.frame_idx += 1;
        let stream_ts_ms = if self.meta.fps > 0.0 {
            (index as f64 / self.meta.fps) * 1000.0
        } else {
            0.0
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

impl Drop for FfmpegVideoSource {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    streams: Vec<FfprobeStream>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
}

struct ProbedVideo {
    width: u32,
    height: u32,
    fps: f64,
}

fn probe_video(uri: &str) -> Result<ProbedVideo> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate",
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

    let width = stream.width.context("video stream missing width")?;
    let height = stream.height.context("video stream missing height")?;
    let fps = stream
        .avg_frame_rate
        .as_deref()
        .and_then(parse_rate)
        .filter(|v| *v > 0.0)
        .or_else(|| stream.r_frame_rate.as_deref().and_then(parse_rate))
        .unwrap_or(30.0);

    Ok(ProbedVideo { width, height, fps })
}

fn parse_rate(raw: &str) -> Option<f64> {
    let (num, den) = raw.split_once('/')?;
    let n: f64 = num.parse().ok()?;
    let d: f64 = den.parse().ok()?;
    if d == 0.0 {
        None
    } else {
        Some(n / d)
    }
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
    use super::parse_rate;

    #[test]
    fn parses_rational_frame_rates() {
        assert!((parse_rate("30000/1001").unwrap() - 29.97002997).abs() < 1e-4);
        assert_eq!(parse_rate("30/1"), Some(30.0));
        assert_eq!(parse_rate("0/0"), None);
    }
}
