# streamdiff

Streaming regression and model-vs-model diffing harness for video perception (detection/tracking via ONNX Runtime and streaming VLMs via OpenAI-compatible HTTP endpoints).

## Status

Implemented:
- FFmpeg video file ingest (`ffprobe` metadata + raw RGB24 decoding behind a `VideoSource` trait)
- Deterministic and real-time clock controllers (with frame dropping and deadline tracking)
- Background DuckDB writer thread with normalized `runs`, `frame_events`, `detections`, `vlm_events`, and `window_metrics` tables
- OpenAI-compatible local VLM runner (`openai_vlm`): JPEG base64 frame encoding, SSE streaming for true TTFT measurement, non-streaming fallback, canonical JSON extraction (including ` ```json ` fences), and optional bearer token via `api_key_env`
- CLI: `run`, `diff` (table / JSON / Markdown for PR comments, incl. `vlm_ttft_p50/p95`, `vlm_total_p95`, and frame-aligned `vlm_event_agreement`), `gate`, `query`
- `stub` runner for zero-dependency smoke tests and CI checks

Next up:
- Phase 2: `ort` YOLO detector + Rust ByteTrack-style tracker (CoreML on Mac, CUDA/TensorRT on Ubuntu)
- Phase 3: Generic JSONL/stdio replay adapter + RTSP benchmarks on Mac/Ubuntu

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

# Run ad-hoc SQL against any run file
cargo run -- query candidate.duckdb "SELECT COUNT(*), AVG(latency_ms) FROM frame_events"
```
