# Contributing

Bug reports, new metrics, new runners and docs fixes are all welcome. For anything large, please open an issue first so we can agree on the approach.

## Setup

You need stable Rust (1.92 or newer), a C++ compiler, and `ffmpeg` 6.0 or newer and `ffprobe` on your `PATH`.

```bash
cargo test --workspace
```

The first build is slow because it compiles DuckDB from source. It also downloads a prebuilt ONNX Runtime.

The tests don't need a model, GPU or network access. To try the whole pipeline without a model, follow the Quickstart in the [README](README.md), which uses the `stub` runner.

## Where things are

| Path | What it does |
|---|---|
| `crates/streamdiff-cli` | Command line and output formatting |
| `crates/streamdiff-core/src/engine.rs` | Main loop: frames in, results stored |
| `crates/streamdiff-core/src/runner.rs` | `Runner` trait and the stub runner |
| `crates/streamdiff-core/src/yolo.rs`, `vlm.rs` | Model runners |
| `crates/streamdiff-core/src/tracker.rs` | Object tracker |
| `crates/streamdiff-core/src/diff.rs` | Run metrics, comparison and gate rules |
| `crates/streamdiff-core/src/detection_diff.rs` | Frame-by-frame object matching |
| `crates/streamdiff-core/src/store.rs` | DuckDB schema and writer |

To add a runner, implement `Runner`, add a variant to `RunnerConfig` in `config.rs`, and build it in `build_runner`.

## Pull requests

- Keep each PR to one change.
- Add a test. For a bug fix, make sure it fails without the fix.
- If you change what a metric means, say so in the PR. People gate CI on these numbers.
- Don't commit model weights, videos or `.duckdb` files. Ultralytics YOLO weights are AGPL-3.0, which doesn't fit this repo's Apache-2.0 license.

Contributions are licensed under [Apache-2.0](LICENSE).
