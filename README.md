# streamdiff

Streaming regression and model-vs-model diffing harness for video perception (detection/tracking via ONNX Runtime and streaming VLMs via OpenAI-compatible HTTP endpoints).

## Status

Implemented:
- FFmpeg video file ingest (`ffprobe` metadata + raw RGB24 decoding behind a `VideoSource` trait)
- Deterministic and real-time clock controllers (with frame dropping, deadline tracking, and `warmup_frames`)
- Background DuckDB writer thread with normalized `runs`, `frame_events`, `detections`, `vlm_events`, and `window_metrics` tables
- YOLO ONNX runner (`onnx_yolo`) via `ort` with aspect-preserving letterboxing, `[1, 4+C, N]` and end-to-end `[1, N, 6]` decoding, class-aware NMS, optional `labels_path`, and a built-in ByteTrack-style two-stage IoU tracker (`coreml` / `cuda` / `tensorrt` Cargo feature flags)
- OpenAI-compatible local VLM runner (`openai_vlm`): JPEG base64 frame encoding, SSE streaming for true TTFT measurement, non-streaming fallback, canonical JSON extraction (including ` ```json ` fences), and optional bearer token via `api_key_env`
- CLI: `run`, `diff` (table / JSON / Markdown for PR comments, incl. frame-by-frame `det_agreement` with a per-class breakdown, detection flicker, track fragmentation, box IoU jitter, `vlm_ttft_p50/p95`, `vlm_total_p95`, and frame-aligned `vlm_event_agreement` scored per JSON field), `gate`, `query`
- `stub` runner for zero-dependency smoke tests and CI checks

Next up:
- Generic JSONL/stdio replay adapter
- RTSP live tests + Mac/Ubuntu performance benchmarks (CPU vs CoreML vs CUDA)
- Sample GitHub Action workflow posting `streamdiff diff --format markdown` on PRs

## Requirements

- Rust (stable)
- `ffmpeg` and `ffprobe` on `PATH`

## Quickstart

```bash
# Build
cargo build --release

# Generate a short test video
ffmpeg -f lavfi -i testsrc=size=320x240:rate=30 -t 3 -pix_fmt yuv420p sample.mp4

# Run baseline and candidate evals
cargo run -- run --config examples/eval.toml --video sample.mp4 --out baseline.duckdb --model-version v1
cargo run -- run --config examples/eval.toml --video sample.mp4 --out candidate.duckdb --model-version v2

# Diff runs (also supports --format json and --format markdown)
cargo run -- diff baseline.duckdb candidate.duckdb --window 1s

# Gate in CI (exits non-zero on regression)
cargo run -- gate baseline.duckdb candidate.duckdb --rules examples/gate.toml

# Leave free-text VLM fields out of the agreement score
cargo run -- diff baseline.duckdb candidate.duckdb --ignore-vlm-field summary

# Run ad-hoc SQL against any run file
cargo run -- query candidate.duckdb "SELECT COUNT(*), AVG(latency_ms) FROM frame_events"
```

## Notes

- `det_agreement` matches objects on each frame by class name and box overlap (IoU >= 0.5). It's the share of all objects either run found that both found. "Missed" means only the baseline found it, "extra" means only the candidate did.
- `box_iou_jitter` measures how far each tracked box lands from where its last two frames predict, so steady motion doesn't count.
- The gate fails if a rule has no data to check, if no rules are set, or if the runs used different videos (override with `allow_video_mismatch = true`).
- Frames a VLM runner samples out have a NULL `latency_ms` and don't count towards latency or deadline misses.
