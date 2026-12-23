use crate::runner::{Runner, RunnerOutput};
use crate::schema::VlmEvent;
use crate::video::Frame;
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use jpeg_encoder::{ColorType, Encoder};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};
use ureq::Agent;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct OpenaiVlmOptions {
    pub endpoint: String,
    pub model: String,
    pub prompt: String,
    pub api_key_env: Option<String>,
    pub sample_every_n_frames: u64,
    pub stream: bool,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub jpeg_quality: u8,
    pub timeout_secs: u64,
    pub event_type: String,
    pub json_mode: bool,
}

pub struct OpenaiVlmRunner {
    opts: OpenaiVlmOptions,
    api_key: Option<String>,
    agent: Agent,
}

impl OpenaiVlmRunner {
    pub fn new(opts: OpenaiVlmOptions) -> Result<Self> {
        if opts.sample_every_n_frames == 0 {
            bail!("sample_every_n_frames must be >= 1");
        }
        if opts.jpeg_quality == 0 || opts.jpeg_quality > 100 {
            bail!("jpeg_quality must be between 1 and 100");
        }
        let api_key = match &opts.api_key_env {
            Some(env_name) => {
                let val = std::env::var(env_name).with_context(|| {
                    format!("api_key_env '{env_name}' is set in config but missing from environment")
                })?;
                Some(val)
            }
            None => None,
        };

        let config = Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(opts.timeout_secs.max(1))))
            .build();
        let agent: Agent = config.into();

        Ok(Self {
            opts,
            api_key,
            agent,
        })
    }

    fn build_request_body(&self, jpeg_b64: &str) -> Value {
        let mut body = json!({
            "model": self.opts.model,
            "stream": self.opts.stream,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": self.opts.prompt },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": format!("data:image/jpeg;base64,{jpeg_b64}")
                            }
                        }
                    ]
                }
            ]
        });

        let obj = body.as_object_mut().expect("json object");
        if let Some(max_tokens) = self.opts.max_tokens {
            obj.insert("max_tokens".to_string(), json!(max_tokens));
        }
        if let Some(temp) = self.opts.temperature {
            obj.insert("temperature".to_string(), json!(temp));
        }
        if self.opts.json_mode {
            obj.insert(
                "response_format".to_string(),
                json!({ "type": "json_object" }),
            );
        }
        body
    }

    fn call_endpoint(&self, frame: &Frame) -> Result<(String, f64, f64, Option<i64>)> {
        let jpeg = encode_rgb_jpeg(&frame.rgb, frame.width, frame.height, self.opts.jpeg_quality)?;
        let jpeg_b64 = BASE64.encode(&jpeg);
        let payload = serde_json::to_vec(&self.build_request_body(&jpeg_b64))?;

        let mut req = self
            .agent
            .post(&self.opts.endpoint)
            .header("Content-Type", "application/json");
        if self.opts.stream {
            req = req.header("Accept", "text/event-stream");
        }
        if let Some(key) = &self.api_key {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }

        let start = Instant::now();
        let resp = req
            .send(payload.as_slice())
            .with_context(|| format!("VLM request failed to {}", self.opts.endpoint))?;

        if self.opts.stream {
            parse_sse_response(resp.into_body().into_reader(), start)
        } else {
            let raw = resp
                .into_body()
                .read_to_string()
                .context("failed to read non-streaming VLM response")?;
            let total_ms = start.elapsed().as_secs_f64() * 1000.0;
            parse_json_response(&raw, total_ms)
        }
    }
}

impl Runner for OpenaiVlmRunner {
    fn runtime_name(&self) -> &'static str {
        "openai-vlm"
    }

    fn run_frame(&mut self, run_id: &str, frame: &Frame) -> Result<RunnerOutput> {
        if frame.index % self.opts.sample_every_n_frames != 0 {
            return Ok(RunnerOutput {
                skipped: true,
                ..Default::default()
            });
        }

        let (text, ttft_ms, total_ms, tokens_out) = self.call_endpoint(frame)?;
        let structured_json = extract_structured_json(&text);

        let event = VlmEvent {
            run_id: run_id.to_string(),
            event_id: Uuid::new_v4().to_string(),
            frame_start_idx: frame.index,
            frame_end_idx: frame.index,
            stream_ts_ms: frame.stream_ts_ms,
            ttft_ms,
            total_ms,
            event_type: self.opts.event_type.clone(),
            text,
            structured_json,
            tokens_out,
        };

        Ok(RunnerOutput {
            skipped: false,
            detections: Vec::new(),
            vlm_events: vec![event],
        })
    }
}

pub fn encode_rgb_jpeg(rgb: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>> {
    let w = u16::try_from(width).context("frame width exceeds JPEG u16 limit")?;
    let h = u16::try_from(height).context("frame height exceeds JPEG u16 limit")?;
    let expected = (width as usize) * (height as usize) * 3;
    if rgb.len() != expected {
        bail!(
            "RGB buffer size mismatch: expected {expected} bytes for {width}x{height}, got {}",
            rgb.len()
        );
    }

    let mut out = Vec::with_capacity((expected / 10).max(4096));
    let encoder = Encoder::new(&mut out, quality);
    encoder
        .encode(rgb, w, h, ColorType::Rgb)
        .context("failed to encode RGB frame as JPEG")?;
    Ok(out)
}

fn parse_sse_response<R: std::io::Read>(
    reader: R,
    start: Instant,
) -> Result<(String, f64, f64, Option<i64>)> {
    let mut buf = BufReader::new(reader);
    let mut line = String::new();
    let mut text = String::new();
    let mut ttft_ms: Option<f64> = None;
    let mut usage_tokens: Option<i64> = None;
    let mut chunk_count = 0i64;

    loop {
        line.clear();
        let n = buf
            .read_line(&mut line)
            .context("failed reading SSE stream from VLM endpoint")?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = data.trim();
        if payload.is_empty() {
            continue;
        }
        if payload == "[DONE]" {
            break;
        }

        let val: Value = serde_json::from_str(payload)
            .with_context(|| format!("invalid SSE JSON chunk: {payload}"))?;

        if let Some(tokens) = val
            .pointer("/usage/completion_tokens")
            .and_then(|v| v.as_i64())
        {
            usage_tokens = Some(tokens);
        }

        if let Some(delta) = val
            .pointer("/choices/0/delta/content")
            .and_then(|v| v.as_str())
            && !delta.is_empty()
        {
            if ttft_ms.is_none() {
                ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
            }
            text.push_str(delta);
            chunk_count += 1;
        }
    }

    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    let ttft = ttft_ms.unwrap_or(total_ms);
    let tokens_out = usage_tokens.or_else(|| (chunk_count > 0).then_some(chunk_count));
    Ok((text, ttft, total_ms, tokens_out))
}

fn parse_json_response(raw: &str, total_ms: f64) -> Result<(String, f64, f64, Option<i64>)> {
    let val: Value =
        serde_json::from_str(raw).with_context(|| format!("invalid VLM JSON response: {raw}"))?;
    let text = val
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    let tokens_out = val
        .pointer("/usage/completion_tokens")
        .and_then(|v| v.as_i64());
    Ok((text, total_ms, total_ms, tokens_out))
}

/// Extract compact canonical JSON if the output is raw JSON or wrapped in a ```json fence.
pub fn extract_structured_json(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && (val.is_object() || val.is_array())
    {
        return serde_json::to_string(&val).ok();
    }

    let start_fence = trimmed.find("```json").or_else(|| trimmed.find("```"))?;
    let after_open = &trimmed[start_fence..];
    let body_start = after_open.find('\n')? + 1;
    let rest = &after_open[body_start..];
    let end_fence = rest.find("```")?;
    let candidate = rest[..end_fence].trim();
    let val: Value = serde_json::from_str(candidate).ok()?;
    if val.is_object() || val.is_array() {
        serde_json::to_string(&val).ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    fn test_frame() -> Frame {
        let width = 16u32;
        let height = 16u32;
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                rgb.push((x * 16) as u8);
                rgb.push((y * 16) as u8);
                rgb.push(128);
            }
        }
        Frame {
            index: 0,
            stream_ts_ms: 0.0,
            width,
            height,
            rgb,
        }
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> String {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let mut header_end = None;
        let mut content_len = 0usize;

        loop {
            let n = stream.read(&mut tmp).unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            if header_end.is_none()
                && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
            {
                header_end = Some(pos + 4);
                let headers = String::from_utf8_lossy(&buf[..pos]);
                for line in headers.lines() {
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            if let Some(end) = header_end
                && buf.len() >= end + content_len
            {
                break;
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn encodes_rgb_frame_to_jpeg() {
        let frame = test_frame();
        let jpeg = encode_rgb_jpeg(&frame.rgb, frame.width, frame.height, 80).unwrap();
        assert!(jpeg.starts_with(&[0xFF, 0xD8]));
        assert!(jpeg.ends_with(&[0xFF, 0xD9]));
    }

    #[test]
    fn extracts_raw_and_fenced_json() {
        assert_eq!(
            extract_structured_json(r#"{"hazard": true, "count": 2}"#).as_deref(),
            Some(r#"{"count":2,"hazard":true}"#)
        );
        assert_eq!(
            extract_structured_json("Here you go:\n```json\n{\"ok\": true}\n```\nDone").as_deref(),
            Some(r#"{"ok":true}"#)
        );
        assert_eq!(extract_structured_json("plain caption text"), None);
    }

    #[test]
    fn sse_streaming_measures_ttft_and_parses_content() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let req = read_http_request(&mut stream);
            assert!(req.contains("data:image/jpeg;base64,"));
            assert!(req.contains("\"stream\":true"));

            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                )
                .unwrap();
            stream.flush().unwrap();

            thread::sleep(Duration::from_millis(40));
            stream
                .write_all(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"```json\\n{\\\"hazard\\\": \"}}]}\n\n",
                )
                .unwrap();
            stream.flush().unwrap();

            thread::sleep(Duration::from_millis(60));
            stream
                .write_all(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"true}\\n```\"}}],\"usage\":{\"completion_tokens\":6}}\n\n",
                )
                .unwrap();
            stream.write_all(b"data: [DONE]\n\n").unwrap();
            stream.flush().unwrap();
        });

        let mut runner = OpenaiVlmRunner::new(OpenaiVlmOptions {
            endpoint: format!("http://{addr}/v1/chat/completions"),
            model: "mock-vlm".to_string(),
            prompt: "Detect hazards".to_string(),
            api_key_env: None,
            sample_every_n_frames: 2,
            stream: true,
            max_tokens: Some(64),
            temperature: Some(0.0),
            jpeg_quality: 80,
            timeout_secs: 5,
            event_type: "alert".to_string(),
            json_mode: true,
        })
        .unwrap();

        let out = runner.run_frame("run-1", &test_frame()).unwrap();
        assert_eq!(out.vlm_events.len(), 1);
        let ev = &out.vlm_events[0];
        assert_eq!(ev.event_type, "alert");
        assert_eq!(ev.structured_json.as_deref(), Some(r#"{"hazard":true}"#));
        assert_eq!(ev.tokens_out, Some(6));
        assert!(ev.ttft_ms >= 30.0, "ttft_ms too low: {}", ev.ttft_ms);
        assert!(
            ev.total_ms >= ev.ttft_ms + 40.0,
            "expected total_ms ({}) > ttft_ms ({}) + 40ms",
            ev.total_ms,
            ev.ttft_ms
        );

        // Non-sampled frame should emit nothing without making an HTTP call.
        let mut frame1 = test_frame();
        frame1.index = 1;
        let skipped = runner.run_frame("run-1", &frame1).unwrap();
        assert!(skipped.vlm_events.is_empty());
        assert!(skipped.skipped);

        server.join().unwrap();
    }

    #[test]
    fn non_streaming_json_response_works() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let req = read_http_request(&mut stream);
            assert!(req.contains("\"stream\":false"));
            let body = r#"{"choices":[{"message":{"content":"clear hallway"}}],"usage":{"completion_tokens":2}}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.flush().unwrap();
        });

        let mut runner = OpenaiVlmRunner::new(OpenaiVlmOptions {
            endpoint: format!("http://{addr}/v1/chat/completions"),
            model: "mock-vlm".to_string(),
            prompt: "Describe scene".to_string(),
            api_key_env: None,
            sample_every_n_frames: 1,
            stream: false,
            max_tokens: Some(32),
            temperature: Some(0.0),
            jpeg_quality: 80,
            timeout_secs: 5,
            event_type: "caption".to_string(),
            json_mode: false,
        })
        .unwrap();

        let out = runner.run_frame("run-1", &test_frame()).unwrap();
        assert_eq!(out.vlm_events.len(), 1);
        let ev = &out.vlm_events[0];
        assert_eq!(ev.text, "clear hallway");
        assert_eq!(ev.tokens_out, Some(2));
        assert_eq!(ev.ttft_ms, ev.total_ms);

        server.join().unwrap();
    }
}
