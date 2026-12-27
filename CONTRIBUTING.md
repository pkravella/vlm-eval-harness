# Contributing

Bug reports, new metrics, new runners and docs fixes are all welcome. For anything large, please open an issue first so we can agree on the approach.

## Setup

You need stable Rust (1.92 or newer), a C++ compiler, and `ffmpeg` 6.0 or newer and `ffprobe` on your `PATH`.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace
```

The first build is slow because it compiles DuckDB from source. It also downloads a prebuilt ONNX Runtime.

The tests don't need a model, GPU or network access. To try the whole pipeline without a model, follow the Quickstart in the [README](README.md), which uses the `stub` runner.

## Where things are

| Path | What it does |
|---|---|
| `crates/streamdiff-cli/src/main.rs` | Command line and table/JSON/Markdown output |
| `crates/streamdiff-cli/src/gate_markdown.rs` | Gate Markdown report for PR comments and CI summaries |
| `crates/streamdiff-core/build.rs` | Embeds the git commit into the version string |
| `crates/streamdiff-core/src/engine.rs` | Main loop: warmup, timing, failures, run groups, metadata |
| `crates/streamdiff-core/src/config.rs` | Run and gate configs with validation |
| `crates/streamdiff-core/src/clock.rs` | `deterministic` and `realtime` clock controllers |
| `crates/streamdiff-core/src/video.rs` | FFmpeg decoding and per-frame timestamps/sizes |
| `crates/streamdiff-core/src/runner.rs` | `Runner` trait, `build_runner`, and the `stub` runner |
| `crates/streamdiff-core/src/yolo.rs`, `tracker.rs` | ONNX Runtime YOLO runner and ByteTrack-style tracker |
| `crates/streamdiff-core/src/vlm.rs` | OpenAI-compatible VLM runner and JSON extraction |
| `crates/streamdiff-core/src/stdio.rs` | Custom model runner over stdin/stdout |
| `crates/streamdiff-core/src/store.rs`, `schema.rs` | DuckDB schema, background writer, read-only queries |
| `crates/streamdiff-core/src/diff.rs` | Run stats, single-video comparison, setup diffs, gate rules |
| `crates/streamdiff-core/src/clips.rs` | Clip set comparison, gating, and per-clip label/answer loading |
| `crates/streamdiff-core/src/overall.rs` | `[overall]` gate rules across all clips with bootstrap ranges |
| `crates/streamdiff-core/src/detection_diff.rs` | Frame-by-frame detection matching |
| `crates/streamdiff-core/src/labels.rs` | MOT/COCO label loading, recall and precision |
| `crates/streamdiff-core/src/average_precision.rs` | COCO-style average precision (`map50`, `map50_95`) |
| `crates/streamdiff-core/src/tracking.rs` | IDF1 and ID switches |
| `crates/streamdiff-core/src/answers.rs` | VLM answer matching and expected-answer scoring |
| `crates/streamdiff-core/src/noise.rs` | Welch's t-test on log latency across repeated runs |
| `crates/streamdiff-core/src/redact.rs` | Hides logins and secrets in URLs and errors |
| `crates/streamdiff-core/src/hardware.rs` | Names the CPU and GPU a run was recorded on |

To add a runner, implement `Runner`, add a variant to `RunnerConfig` in `config.rs`, and build it in `build_runner`.

## Pull requests

- Keep each PR to one change.
- Add a test. For a bug fix, make sure it fails without the fix.
- If you change what a metric means, say so in the PR. People gate CI on these numbers.
- Don't commit model weights, videos or `.duckdb` files. Ultralytics YOLO weights are AGPL-3.0, which doesn't fit this repo's Apache-2.0 license.

Contributions are licensed under [Apache-2.0](LICENSE).
