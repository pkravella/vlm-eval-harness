use crate::runner::{Runner, RunnerOutput};
use crate::schema::VlmEvent;
use crate::video::Frame;
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use jpeg_encoder::{ColorType, Encoder};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read};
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
    pub report_usage: bool,
    pub avoid_prompt_cache: bool,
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
                    format!(
                        "api_key_env '{env_name}' is set in config but missing from environment"
                    )
                })?;
                Some(val)
            }
            None => None,
        };

        let config = Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(opts.timeout_secs.max(1))))
            // Handled in call_endpoint, so the server's explanation isn't lost.
            .http_status_as_error(false)
            .build();
        let agent: Agent = config.into();

        Ok(Self {
            opts,
            api_key,
            agent,
        })
    }

    fn build_request_body(&self, jpeg_b64: &str) -> Value {
        // Prompt caches match from the start, so a unique tag up front makes the rest a miss.
        let prompt = if self.opts.avoid_prompt_cache {
            format!("[{}]\n{}", Uuid::new_v4().simple(), self.opts.prompt)
        } else {
            self.opts.prompt.clone()
        };
        let mut body = json!({
            "model": self.opts.model,
            "stream": self.opts.stream,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": prompt },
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
        if self.opts.stream && self.opts.report_usage {
            obj.insert(
                "stream_options".to_string(),
                json!({ "include_usage": true }),
            );
        }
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

    fn call_endpoint(&self, jpeg: &[u8]) -> Result<VlmReply> {
        let jpeg_b64 = BASE64.encode(jpeg);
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
        let status = resp.status();
        if !status.is_success() {
            let mut body = String::new();
            let _ = resp
                .into_body()
                .into_reader()
                .take(64 * 1024)
                .read_to_string(&mut body);
            bail!(
                "VLM request to {} returned HTTP {status}: {}",
                self.opts.endpoint,
                error_message(&body)
            );
        }

        let reply = if self.opts.stream {
            parse_sse_response(resp.into_body().into_reader(), start)?
        } else {
            let raw = resp
                .into_body()
                .read_to_string()
                .context("failed to read non-streaming VLM response")?;
            let total_ms = start.elapsed().as_secs_f64() * 1000.0;
            parse_json_response(&raw, total_ms)?
        };
        // Two models that both fail like this would otherwise agree with each other.
        match reply.finish_reason.as_deref() {
            Some("length") => bail!(
                "the reply was cut off at the token limit; raise max_tokens, or set it if it's \"none\""
            ),
            Some("content_filter") => bail!("the server's content filter stopped the reply"),
            _ if reply.text.trim().is_empty() => bail!("the reply has no text"),
            _ => Ok(reply),
        }
    }
}

impl Runner for OpenaiVlmRunner {
    fn runtime_name(&self) -> &'static str {
        "openai-vlm"
    }

    fn run_frame(&mut self, run_id: &str, frame: &Frame) -> Result<RunnerOutput> {
        if !frame.index.is_multiple_of(self.opts.sample_every_n_frames) {
            return Ok(RunnerOutput {
                skipped: true,
                ..Default::default()
            });
        }

        let jpeg = encode_rgb_jpeg(
            &frame.rgb,
            frame.width,
            frame.height,
            self.opts.jpeg_quality,
        )?;
        let reply = match self.call_endpoint(&jpeg) {
            Ok(reply) => reply,
            Err(err) => {
                return Ok(RunnerOutput {
                    error: Some(format!("{err:#}")),
                    ..Default::default()
                });
            }
        };
        let structured_json = extract_structured_json(&reply.text);

        let event = VlmEvent {
            run_id: run_id.to_string(),
            event_id: Uuid::new_v4().to_string(),
            frame_start_idx: frame.index,
            frame_end_idx: frame.index,
            stream_ts_ms: frame.stream_ts_ms,
            ttft_ms: reply.ttft_ms,
            total_ms: reply.total_ms,
            event_type: self.opts.event_type.clone(),
            text: reply.text,
            structured_json,
            tokens_out: reply.usage.tokens_out,
            tokens_in: reply.usage.tokens_in,
            cached_tokens: reply.usage.cached_tokens,
        };

        Ok(RunnerOutput {
            vlm_events: vec![event],
            ..Default::default()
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

struct VlmReply {
    text: String,
    ttft_ms: f64,
    total_ms: f64,
    usage: Usage,
    finish_reason: Option<String>,
}

#[derive(Default)]
struct Usage {
    tokens_in: Option<i64>,
    tokens_out: Option<i64>,
    cached_tokens: Option<i64>,
}

impl Usage {
    fn from_response(val: &Value) -> Option<Self> {
        let usage = val.get("usage").filter(|u| u.is_object())?;
        let count = |path: &str| usage.pointer(path).and_then(Value::as_i64);
        Some(Self {
            tokens_in: count("/prompt_tokens"),
            tokens_out: count("/completion_tokens"),
            cached_tokens: count("/prompt_tokens_details/cached_tokens"),
        })
    }
}

/// The server's explanation from an error body: `error.message`, `error`, or the raw text.
fn error_message(body: &str) -> String {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let message = parsed
        .as_ref()
        .and_then(|v| v.pointer("/error/message").or_else(|| v.get("error")))
        .and_then(Value::as_str)
        .unwrap_or(body)
        .trim();
    if message.is_empty() {
        "(empty response)".to_string()
    } else {
        message.chars().take(500).collect()
    }
}

fn parse_sse_response<R: Read>(reader: R, start: Instant) -> Result<VlmReply> {
    let mut buf = BufReader::new(reader);
    let mut line = String::new();
    let mut text = String::new();
    let mut ttft_ms: Option<f64> = None;
    let mut usage = Usage::default();
    let mut chunk_count = 0i64;
    let mut finished = false;
    let mut finish_reason = None;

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
            finished = true;
            break;
        }

        let val: Value = serde_json::from_str(payload)
            .with_context(|| format!("invalid SSE JSON chunk: {payload}"))?;
        if val.get("error").is_some_and(|e| !e.is_null()) {
            bail!("VLM server failed mid-response: {}", error_message(payload));
        }
        if let Some(reported) = Usage::from_response(&val) {
            usage = reported;
        }
        if let Some(reason) = val
            .pointer("/choices/0/finish_reason")
            .filter(|r| !r.is_null())
        {
            finished = true;
            finish_reason = reason.as_str().map(str::to_string);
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
    if !finished {
        bail!("VLM response stream ended early");
    }

    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    usage.tokens_out = usage
        .tokens_out
        .or_else(|| (chunk_count > 0).then_some(chunk_count));
    Ok(VlmReply {
        text,
        ttft_ms: ttft_ms.unwrap_or(total_ms),
        total_ms,
        usage,
        finish_reason,
    })
}

fn parse_json_response(raw: &str, total_ms: f64) -> Result<VlmReply> {
    let val: Value =
        serde_json::from_str(raw).with_context(|| format!("invalid VLM JSON response: {raw}"))?;
    if val.get("error").is_some_and(|e| !e.is_null()) {
        bail!("VLM server reported an error: {}", error_message(raw));
    }
    let text = val
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    Ok(VlmReply {
        text,
        ttft_ms: total_ms,
        total_ms,
        usage: Usage::from_response(&val).unwrap_or_default(),
        finish_reason: val
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .map(str::to_string),
    })
}

/// Extract compact canonical JSON if the output is raw JSON, in a ```json fence, or has text
/// around it.
pub fn extract_structured_json(text: &str) -> Option<String> {
    let trimmed = text.trim();
    let value = serde_json::from_str::<Value>(trimmed)
        .ok()
        .filter(|v| v.is_object() || v.is_array())
        .or_else(|| fenced_json(trimmed))
        .or_else(|| embedded_json(trimmed))?;
    serde_json::to_string(&value).ok()
}

fn fenced_json(text: &str) -> Option<Value> {
    let start_fence = text.find("```json").or_else(|| text.find("```"))?;
    let after_open = &text[start_fence..];
    let body_start = after_open.find('\n')? + 1;
    let rest = &after_open[body_start..];
    let end_fence = rest.find("```")?;
    serde_json::from_str::<Value>(rest[..end_fence].trim())
        .ok()
        .filter(|v| v.is_object() || v.is_array())
}

/// The object, or list of objects, somewhere in `text`. `None` if there are several, since it's
/// unclear which one is the answer.
fn embedded_json(text: &str) -> Option<Value> {
    let has_fields = |v: &Value| v.as_object().is_some_and(|o| !o.is_empty());
    let mut found = None;
    let mut pos = 0;
    while let Some(offset) = text[pos..].find(['{', '[']) {
        pos += offset;
        let mut values = serde_json::Deserializer::from_str(&text[pos..]).into_iter::<Value>();
        match values.next() {
            Some(Ok(value))
                if has_fields(&value)
                    || value
                        .as_array()
                        .is_some_and(|a| !a.is_empty() && a.iter().all(has_fields)) =>
            {
                if found.replace(value).is_some() {
                    return None;
                }
                pos += values.byte_offset();
            }
            _ => pos += 1,
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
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
    fn extracts_json_with_text_around_it() {
        for (text, expected) in [
            (
                "Sure! {\"ok\": true} Hope that helps {smile}.",
                r#"{"ok":true}"#,
            ),
            (
                "Brace in text {: {\"a\": \"}\", \"b\": {\"c\": [1]}}",
                r#"{"a":"}","b":{"c":[1]}}"#,
            ),
            (
                "Objects: [{\"id\": 1}, {\"id\": 2}]",
                r#"[{"id":1},{"id":2}]"#,
            ),
            ("```\nnot json\n```\n{\"ok\": true}", r#"{"ok":true}"#),
        ] {
            assert_eq!(
                extract_structured_json(text).as_deref(),
                Some(expected),
                "{text}"
            );
        }
        // With two answers there's no telling which one counts, and [1] or {} may just be prose.
        for text in ["{\"a\": 1} or {\"a\": 2}", "see [1] and {}", "{\"a\": tru"] {
            assert_eq!(extract_structured_json(text), None, "{text}");
        }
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
            report_usage: true,
            avoid_prompt_cache: false,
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
            report_usage: true,
            avoid_prompt_cache: false,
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

    /// Answers one request per entry with raw HTTP bytes, and returns the request bodies.
    fn serve(responses: Vec<String>) -> (String, thread::JoinHandle<Vec<Value>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            responses
                .iter()
                .map(|resp| {
                    let (mut stream, _) = listener.accept().unwrap();
                    let req = read_http_request(&mut stream);
                    stream.write_all(resp.as_bytes()).unwrap();
                    serde_json::from_str(req.split_once("\r\n\r\n").unwrap().1).unwrap()
                })
                .collect()
        });
        (format!("http://{addr}/v1/chat/completions"), server)
    }

    fn http(status: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn test_options(endpoint: String) -> OpenaiVlmOptions {
        OpenaiVlmOptions {
            endpoint,
            model: "mock-vlm".to_string(),
            prompt: "Describe scene".to_string(),
            api_key_env: None,
            sample_every_n_frames: 1,
            stream: true,
            max_tokens: Some(32),
            temperature: Some(0.0),
            jpeg_quality: 80,
            timeout_secs: 1,
            event_type: "caption".to_string(),
            json_mode: false,
            report_usage: true,
            avoid_prompt_cache: false,
        }
    }

    fn run_once(opts: OpenaiVlmOptions) -> RunnerOutput {
        OpenaiVlmRunner::new(opts)
            .unwrap()
            .run_frame("run-1", &test_frame())
            .unwrap()
    }

    #[test]
    fn http_errors_are_reported_with_the_servers_message() {
        for (body, expected) in [
            (
                r#"{"error":{"message":"model \"nope\" not found"}}"#,
                "model \"nope\" not found",
            ),
            (r#"{"error":"out of memory"}"#, "out of memory"),
            ("upstream is down", "upstream is down"),
        ] {
            let (url, server) = serve(vec![http("404 Not Found", body)]);
            let out = run_once(test_options(url));
            server.join().unwrap();
            let err = out.error.expect("the failure should be reported");
            assert!(err.contains("404") && err.contains(expected), "{err}");
            assert!(out.vlm_events.is_empty());
        }
    }

    #[test]
    fn timeouts_and_refused_connections_are_reported() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        assert!(
            run_once(test_options(url.clone()))
                .error
                .unwrap()
                .contains("timeout")
        );
        drop(listener);
        assert!(run_once(test_options(url)).error.is_some());
    }

    #[test]
    fn broken_streams_are_errors_not_short_answers() {
        let partial = "data: {\"choices\":[{\"delta\":{\"content\":\"a per\"}}]}\n\n";
        let error = "data: {\"error\":{\"message\":\"ran out of memory\"}}\n\n";
        for (body, expected) in [
            (partial.to_string(), "ended early"),
            (
                format!("{partial}{error}data: [DONE]\n\n"),
                "ran out of memory",
            ),
        ] {
            let (url, server) = serve(vec![http("200 OK", &body)]);
            let out = run_once(test_options(url));
            server.join().unwrap();
            let err = out.error.expect("the failure should be reported");
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn empty_and_cut_off_replies_are_errors() {
        let sse = |delta: &str, reason: &str| {
            format!(
                "data: {{\"choices\":[{{\"delta\":{{{delta}}},\"finish_reason\":\"{reason}\"}}]}}\n\ndata: [DONE]\n\n"
            )
        };
        let json = |content: &str, reason: &str| {
            format!(
                "{{\"choices\":[{{\"message\":{{\"content\":{content}}},\"finish_reason\":\"{reason}\"}}]}}"
            )
        };
        for (stream, body, expected) in [
            (
                true,
                sse("\"content\":\"{\\\"person\\\": tr\"", "length"),
                "max_tokens",
            ),
            (
                true,
                sse("\"reasoning_content\":\"hmm\"", "length"),
                "max_tokens",
            ),
            (
                true,
                sse("\"reasoning_content\":\"hmm\"", "stop"),
                "no text",
            ),
            (true, sse("\"content\":\" \"", "stop"), "no text"),
            (false, json("\"a per\"", "length"), "max_tokens"),
            (false, json("null", "stop"), "no text"),
            (
                false,
                r#"{"error":{"message":"model not loaded"}}"#.to_string(),
                "model not loaded",
            ),
        ] {
            let (url, server) = serve(vec![http("200 OK", &body)]);
            let out = run_once(OpenaiVlmOptions {
                stream,
                ..test_options(url)
            });
            server.join().unwrap();
            let err = out.error.unwrap_or_else(|| panic!("accepted {body}"));
            assert!(err.contains(expected), "{err}");
            assert!(out.vlm_events.is_empty());
        }
    }

    #[test]
    fn a_stream_without_done_is_fine_if_it_has_a_finish_reason() {
        let body =
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n";
        let (url, server) = serve(vec![http("200 OK", body)]);
        let out = run_once(test_options(url));
        server.join().unwrap();
        assert_eq!(out.error, None);
        assert_eq!(out.vlm_events[0].text, "ok");
    }

    const USAGE: &str = r#""usage":{"prompt_tokens":1100,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":1090}}"#;

    #[test]
    fn cached_prompt_tokens_are_recorded() {
        let sse = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"ok\"}}}}]}}\n\ndata: {{\"choices\":[],{USAGE}}}\n\ndata: [DONE]\n\n"
        );
        let json = format!("{{\"choices\":[{{\"message\":{{\"content\":\"ok\"}}}}],{USAGE}}}");
        for (stream, body) in [(true, sse), (false, json)] {
            let (url, server) = serve(vec![http("200 OK", &body)]);
            let out = run_once(OpenaiVlmOptions {
                stream,
                ..test_options(url)
            });
            let req = server.join().unwrap().remove(0);
            let ev = &out.vlm_events[0];
            assert_eq!(
                (ev.tokens_in, ev.cached_tokens, ev.tokens_out),
                (Some(1100), Some(1090), Some(4))
            );
            // Only valid on streaming requests; servers reject it otherwise.
            assert_eq!(
                req.pointer("/stream_options/include_usage").is_some(),
                stream
            );
        }
    }

    #[test]
    fn usage_reporting_can_be_turned_off() {
        let (url, server) = serve(vec![http("200 OK", "data: [DONE]\n\n")]);
        run_once(OpenaiVlmOptions {
            report_usage: false,
            ..test_options(url)
        });
        assert!(server.join().unwrap()[0].get("stream_options").is_none());
    }

    #[test]
    fn avoid_prompt_cache_starts_each_prompt_with_a_unique_tag() {
        let done = http("200 OK", "data: [DONE]\n\n");
        let (url, server) = serve(vec![done.clone(), done]);
        let opts = OpenaiVlmOptions {
            avoid_prompt_cache: true,
            ..test_options(url)
        };
        let mut runner = OpenaiVlmRunner::new(opts).unwrap();
        for _ in 0..2 {
            runner.run_frame("run-1", &test_frame()).unwrap();
        }
        let prompts: Vec<String> = server
            .join()
            .unwrap()
            .iter()
            .map(|r| {
                r.pointer("/messages/0/content/0/text")
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        assert_ne!(prompts[0], prompts[1]);
        for p in &prompts {
            assert!(
                p.ends_with("Describe scene") && !p.starts_with("Describe"),
                "{p}"
            );
        }
    }
}
