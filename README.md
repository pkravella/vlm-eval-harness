# streamdiff

[![CI](https://github.com/pkravella/vlm-eval-harness/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/pkravella/vlm-eval-harness/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Regression testing for video models. Run a baseline and a candidate over the same video, compare them, and fail CI if the candidate got worse.

It works with object detectors (YOLO through ONNX Runtime), vision-language models (any OpenAI-compatible server, such as vLLM, llama.cpp or Ollama), and your own model in any language. It looks at how a model behaves on a stream: latency, dropped frames, flicker, track stability and time to first token. Each run is saved as a DuckDB file you can query with SQL.

This is early-stage software, so config, metrics and file formats may still change.

## Status

Implemented:
- FFmpeg video file ingest (`ffprobe` metadata + raw RGB24 decoding behind a `VideoSource` trait)
- Deterministic and real-time clock controllers (with frame dropping, deadline tracking, and `warmup_frames`)
- Background DuckDB writer thread with normalized `runs`, `frame_events`, `detections`, `vlm_events`, `frame_errors`, and `window_metrics` tables
- YOLO ONNX runner (`onnx_yolo`) via `ort` with aspect-preserving letterboxing, `[1, 4+C, N]` and end-to-end `[1, N, 6]` decoding, class-aware NMS, optional `labels_path`, and a built-in ByteTrack-style two-stage IoU tracker (`coreml` / `cuda` / `tensorrt` Cargo feature flags)
- OpenAI-compatible local VLM runner (`openai_vlm`): JPEG base64 frame encoding, SSE streaming for true TTFT measurement, non-streaming fallback, canonical JSON extraction (including from ` ```json ` fences or surrounding text), and optional bearer token via `api_key_env`
- Recall, precision and average precision against MOTChallenge or COCO labels
- Tracking accuracy (IDF1 and ID switches) against labels with track IDs
- VLM accuracy against expected answers
- Sets of clips, compared and gated clip by clip
- CLI: `run`, `diff` (table / JSON / Markdown for PR comments, incl. frame-by-frame `det_agreement` with a per-class breakdown, detection flicker, track fragmentation, box IoU jitter, `vlm_ttft_p50/p95`, `vlm_total_p95`, and frame-aligned `vlm_event_agreement` scored per JSON field), `gate` (same formats), `query`
- Custom model runner (`stdio_jsonl`): connect any program, such as a PyTorch script, through stdin and stdout
- `stub` runner for zero-dependency smoke tests and CI checks

Next up:
- RTSP live tests + CUDA / Windows benchmarks

## Install

You need `ffmpeg` 5.1 or newer and `ffprobe` on your `PATH`.

[Releases](https://github.com/pkravella/vlm-eval-harness/releases) have prebuilt binaries for:

| System | Archive ends in | Needs |
|---|---|---|
| Linux, x86-64 | `x86_64-unknown-linux-gnu` | glibc 2.39 or newer, such as Ubuntu 24.04 |
| macOS, Apple silicon | `aarch64-apple-darwin` | macOS 13.4 or newer |

```bash
name=streamdiff-v0.1.0-x86_64-unknown-linux-gnu # pick a version and system
url=https://github.com/pkravella/vlm-eval-harness/releases/download/v0.1.0
curl -fLO "$url/$name.tar.gz"
curl -fLO "$url/$name.tar.gz.sha256"
shasum -a 256 -c "$name.tar.gz.sha256"
tar -xzf "$name.tar.gz"
"$name/streamdiff" --version
```

The macOS binary isn't signed. If you downloaded it with a browser and macOS blocks it, run `xattr -d com.apple.quarantine streamdiff` on it.

For anything else, including `coreml`, `cuda` and `tensorrt`, build from source. That takes Rust 1.92 or newer and a C++ compiler. DuckDB is compiled too, so the first build is slow.

## Quickstart

This uses the config files in this repo. With a prebuilt binary, skip the build and replace `cargo run --release --` with the path to `streamdiff`.

```bash
# Build
cargo build --release

# Generate a short test video
ffmpeg -f lavfi -i testsrc=size=320x240:rate=30 -t 3 -pix_fmt yuv420p sample.mp4

# Run baseline and candidate evals
cargo run --release -- run --config examples/eval.toml --video sample.mp4 --out baseline.duckdb --model-version v1
cargo run --release -- run --config examples/eval.toml --video sample.mp4 --out candidate.duckdb --model-version v2

# Diff runs (also supports --format json and --format markdown)
cargo run --release -- diff baseline.duckdb candidate.duckdb --window 1s

# Gate in CI (exits non-zero on regression). --format markdown gives a report for a PR comment.
# These rules are for detectors. For a VLM, see the comments in the file.
cargo run --release -- gate baseline.duckdb candidate.duckdb --rules examples/gate.toml

# Leave free-text VLM fields out of the agreement score
cargo run --release -- diff baseline.duckdb candidate.duckdb --ignore-vlm-field summary

# Only compare the classes you care about (repeatable, also works with gate)
cargo run --release -- diff baseline.duckdb candidate.duckdb --det-class person --det-class car

# Run ad-hoc SQL against any run file (read-only). --format json keeps every digit; the table rounds to 4 decimals.
cargo run --release -- query candidate.duckdb "SELECT COUNT(*), AVG(latency_ms) FROM frame_events"
```

## Notes

- `det_agreement` matches objects on each frame by class name and box overlap (IoU >= 0.5), allowing for runs that resized their frames differently. It's the share of all objects either run found that both found. "Missed" means only the baseline found it, "extra" means only the candidate did. `--det-class` limits this score, its breakdown and the worst frames, but not other metrics such as `detections_total`.
- `box_iou_jitter` measures how far each tracked box lands from where its last two frames predict, so steady motion doesn't count.
- Each run records its config, the streamdiff version, commit and build type, and a hash of the ONNX model file. `diff` lists what differs between the two runs. Logins in URLs, and settings whose names sound secret, such as `?api_key=` or `&password=`, are hidden in saved runs, reports and error messages. A secret under another name isn't, so avoid putting secrets in config files. Use `api_key_env` for API keys.
- Use release builds (`--release`). Debug builds can make a model look twice as slow, so `diff` warns if the two runs used different builds, and `gate` fails if you set a latency rule.
- Latency rules fail if the runs used different runtimes (such as CPU and CoreML) or different hardware. If that's what you're testing, set `allow_runtime_mismatch = true` or `allow_hardware_mismatch = true`. Hardware is recorded as the OS, CPU model and, on Linux, NVIDIA GPUs of the machine running streamdiff, not of a VLM server elsewhere. Files from older versions only have the OS and CPU type, so they're compared by that.
- `track_frag_rate_increase` only counts tracks of 5 frames or fewer, so it misses an object whose ID changes less often than that. If you have labels with track IDs, use [the tracking rules](#scoring-tracking) instead. If not, check `unique_tracks` and `mean_track_len_frames` in `diff` too.
- By default `diff` and `gate` use the latest run in each file. Runs made with `--repeat` or `--append` count as one set.
- The gate fails if a rule has no data to check, if no rules are set, or if the runs used different videos (override with `allow_video_mismatch = true`). Two recordings of a live RTSP stream always count as different videos, since they saw different footage. To compare models on a stream, save it to a file first: `ffmpeg -rtsp_transport tcp -i rtsp://... -t 60 -c copy clip.mp4`.
- If no rule judges the model's output, only things like speed, drops or errors, the gate says that quality wasn't checked. It can still pass. In `--format json`, `quality_checked` is `false`.
- For rules that judge a score, the gate shows the baseline's score too, and says if the baseline would fail as well. Built-in checks that passed are only counted. `--format json` lists them all.
- In GitHub Actions, `gate ... --format markdown >> "$GITHUB_STEP_SUMMARY"` puts the report on the job's page. It covers the warnings, what changed in the setup, every rule and, for a set of clips, each clip that failed. The exit code is the same as for the other formats. See [`examples/gate_workflow.yml`](examples/gate_workflow.yml) for a PR workflow using a prebuilt release binary. It runs the base branch and the PR in the same job, because GitHub's runners don't all have the same CPU, and a baseline from another one fails the latency rules.
- It also fails if the same recorded run is in both files, or if runs labeled as different models used the same model file. If you only changed the settings, set `allow_same_model_file = true`. This is only known for `onnx_yolo`, since streamdiff doesn't see the model file of a VLM server or your own program.
- It also fails if the runs covered different frames, for example because `max_frames`, `warmup_frames` or the sampling rate changed (override with `allow_frame_mismatch = true`). Dropped and failed frames don't count here, since they have their own rules.
- If `run` fails before it processes any frames, `diff` and `gate` refuse to use older results in its output file until a run into that file starts. A failed `run --append` leaves them as they were.
- Quality rules (agreement, recall, precision, average precision, answer accuracy and tracking) fail if both runs processed fewer than 90% of the frames they should have, because of drops or failures. Scores from the few remaining frames can look better than the model is. Set `compared_frames_min` to change it, for example if you expect a realtime run to drop more.
- Quality rules also fail if the scores rest on fewer than 10 frames, since a perfect score on a frame or two says little. That counts compared, labeled or answered frames, depending on the rule. Set `scored_frames_min` to change it. The gate prints how many frames and labels were used. Ten is only enough to catch mistakes, so use many more to judge a model.
- `drop_rate_max` needs `clock_mode = "realtime"`, because deterministic runs never drop frames. `deadline_miss_rate_max`, and any rule on realtime runs, needs both runs to use the same `deadline_ms`.
- The gate also fails if one run is realtime and the other deterministic, because realtime latency includes time spent waiting.
- Rates and scores in gate rules are shares from 0 to 1, so 5% is `0.05`. Only `latency_p95_pct_increase` is a percentage. Limits outside that range and misspelled settings are errors.
- Frames keep the video's own timing, counted from the first frame, and rotated videos are decoded upright. A video that ffmpeg reports errors on stops the run. If a recording was cut partway or is slightly damaged, re-encode it first: `ffmpeg -i in.ts fixed.mp4`.
- Frames a VLM runner samples out have a NULL `latency_ms` and don't count towards latency or deadline misses.

### Comparing latency

The same setup can easily vary by 20% between runs, so one run of each isn't enough to judge a small change. Record several:

```bash
cargo run --release -- run --config baseline.toml --out baseline.duckdb --repeat 5
cargo run --release -- run --config candidate.toml --out candidate.duckdb --repeat 5
```

- With at least 3 runs per side, `diff` shows how much latency varies by chance, and `latency_p95_pct_increase` only fails if the increase is over your limit and beyond that noise. If it's over the limit but within noise, the gate passes and says so, unless it's more than twice the limit. A noisy setup can still hide a smaller slowdown, so use more runs if you see that often.
- A laptop that warms up partway slows whichever side ran last. Alternating evens that out:

```bash
for i in 1 2 3 4 5; do
  cargo run --release -- run --config baseline.toml --out baseline.duckdb --append
  cargo run --release -- run --config candidate.toml --out candidate.duckdb --append
done
```

- `--append` needs the same config, video, runtime, hardware, model file and streamdiff build as the runs already in the file. For models behind a VLM server or your own program, it can't tell if the model changed, so start a new file if it did.
- Latency, drop and deadline figures are averages over the runs. So are agreement, label scores and VLM accuracy, with the runs of each side compared in pairs. `diff` shows how much they vary if a model doesn't give the same output every time, but tables such as the worst frames are from the latest run. A quality rule fails if any repeat has no data for it, for example precision in a run that found nothing. For a VLM server that caches prompts, also see below.

### Testing on several clips

One video rarely covers everything a model has to handle. List several in the config instead of `video_uri`, as in [`examples/clips_eval.toml`](examples/clips_eval.toml):

```toml
[[clips]]
name = "street"
video_uri = "street.mp4"

[[clips]]
video_uri = "parking.mp4" # called "parking", after the file
```

`run`, `diff` and `gate` then work as before:

```bash
cargo run --release -- run --config examples/clips_eval.toml --out baseline.duckdb
cargo run --release -- run --config examples/clips_eval.toml --out candidate.duckdb
cargo run --release -- diff baseline.duckdb candidate.duckdb
cargo run --release -- diff baseline.duckdb candidate.duckdb --clip street
```

- `diff` shows one row per clip and an average that counts every clip equally. With `--answers`, it also shows how often each expected value was given over all the clips, and which clip dropped the most. `--clip` shows a clip in full.
- `gate` checks every rule in `[thresholds]` on every clip and passes only if they all pass, so a bad clip can't hide in the average. To judge the set as a whole, see [rules for all clips together](#rules-for-all-clips-together). It also fails if either run is missing a clip. If you add a clip, record the baseline again.
- More clips means more chances for latency to be over the limit by luck, so use `--repeat` with latency rules. Each repeat goes through all the clips.
- `--labels` and `--answers` take a folder with a file for each clip, named after it: `street.txt` or `street.json` for labels, `street.jsonl` for answers. A clip without a file fails the rules that need one.
- A clip can be empty on purpose, to check for false alarms. If neither run finds anything, `det_agreement_min` skips that clip, as long as the rule has data on another one. Recall, precision and tracking rules do the same if the labels say the clip is empty. That takes COCO labels, since MOT files can't be empty.
- `max_frames` and `warmup_frames` apply to each clip. The model is loaded again for each one, so no state carries over.
- In SQL, `runs.clip` has the clip's name. The JSON output for a set lists its clips under `clips`, or `diff.clips` and `gate.clips` for `gate`.

### Rules for all clips together

A clip often has only a few labeled objects, so one mistake can fail it, and one problem can fail every clip that shows the same scene. Rules under `[overall]` add up all the clips first:

```toml
[overall]
answer_accuracy_decrease_max = 0.02
answer_value_recall_min = 0.80
```

```text
ALL CLIPS                BASELINE  ACTUAL  LIMIT         MISTAKES                       CHANGE  STATUS
answer_value_recall_min     0.576   0.247  0.800   36 -> 64 of 85  -32.9 points (-54.7 to +0.0)  FAIL  (worst: car = true, 85 frames)
```

- The rules are the ones for agreement, recall, precision and expected answers, including the `class_` and `answer_value_` rules. Latency, average precision and tracking are only judged clip by clip.
- `[thresholds]` and `[overall]` can be used together or alone, and the gate passes only if both do. With only `[overall]`, each clip still has to be complete, use the same video in both runs, and so on.
- Every frame or object counts equally, so long clips count for more. That's different from the average in `diff`, which counts every clip equally.
- **Mistakes** are the baseline's and the candidate's: missed objects for recall, wrong detections for precision, wrong fields for answers. `answer_accuracy` is averaged over frames, so it can differ slightly from what the count gives.
- **Change** is the candidate's score minus the baseline's. The range in brackets shows how much it depends on which clips you picked: it covers 95% of random draws of them. It needs at least 5 clips with data. With fewer than a few dozen it's rough, and it's too narrow if several clips show the same scene.
- The range doesn't decide anything. If it reaches both sides of a `decrease` limit, the gate says the result is too close to call.
- `scored_frames_min`, `class_objects_min` and `answer_value_frames_min` count over all the clips when they're in `[overall]`.
- The gate fails if a clip has no labels or answers for these rules, since the totals would leave it out.

### Scoring against labels

Without labels, streamdiff can only say that two models disagree. With them, it can say which one is right:

```bash
cargo run --release -- diff baseline.duckdb candidate.duckdb --labels gt.txt
```

- **Recall** is the share of labeled objects a model found. **Precision** is the share of its detections that match a label. Matching uses class name and IoU >= 0.5, like `det_agreement`.
- `gate` takes the same options, with the rules `recall_min`, `precision_min`, `recall_decrease_max` and `precision_decrease_max`.
- Those rules count all objects together, so a model that misses every person can still pass if most objects are cars. Put `class_` in front, as in `class_recall_min`, to check each class on its own. The worst class decides, and the gate says which one it is. If a class only has a few objects, one miss changes its score a lot. Set `class_objects_min` to leave out classes with fewer labeled objects than that, or fewer detections for precision. The gate names the ones it left out. Use `--det-class` to score only the classes you list.
- Labels can be [MOTChallenge](https://motchallenge.net/) `gt.txt` files or COCO JSON (`.json`) for one video. Boxes should be in the original video's pixels. They're scaled if the run resized its frames, but runs from older versions that did so must be recorded again.
- Only labeled classes and labeled frames that both runs processed are scored. In MOT files, a frame without rows between the first and last labeled frames counts as empty.
- If the labels and the model use different names, map them: `--label-class pedestrian=person`.
- MOT frames count from 1 and COCO `frame_id` from 0. Use `--labels-start` if yours differ. COCO files without `frame_id` need it, and take frame numbers from file names.
- MOT rows flagged 0, MOT distractor classes, COCO `ignore` (`0`/`1` or `false`/`true`) and COCO `iscrowd` areas count neither for nor against a model. An `iscrowd` area only covers detections of its own class; `ignore` and MOT flag 0 cover any class (such as KITTI `DontCare` regions).
- Recall and precision depend on the model's confidence threshold, so compare models at the thresholds you'd use in production. Average precision doesn't, as long as the threshold is very low.

### Average precision

Recall and precision can make a model look worse only because its threshold is set differently. Average precision (AP) uses the confidence scores to rate a model over all thresholds. `--labels` reports it as:

- **`map50`**: AP at IoU >= 0.5, averaged over the labeled classes.
- **`map50_95`**: the average for IoU limits from 0.5 to 0.95, so it also rewards boxes that fit closely.

Both follow COCO's definition, and the gate rules are `map50_min`, `map50_decrease_max`, `map50_95_min` and `map50_95_decrease_max`.

A run only saves detections above its threshold, so AP is too low if the threshold is high. For a full AP, make a separate recording of each model with these settings:

```toml
conf_threshold = 0.001
enable_tracking = false # the tracker throws away weak detections it can't match
```

Don't judge anything else from those runs. All the extra detections lower precision and agreement, and add to latency. `diff` shows how low each run's scores go. If the runs used a different `conf_threshold` or different tracking settings, `diff` warns and the two `decrease` rules fail.

- A custom model has to send a `score` with each detection. If all of a run's scores are the same, it gets no AP.
- In a set of clips, each clip gets its own AP and `diff` averages them. That isn't the same as one AP over all the frames, which is what COCO reports for a dataset.

### Scoring tracking

If the labels say which boxes are the same object, `--labels` also scores the runs' track IDs. MOT files have IDs in their second column. COCO annotations need a `track_id` or `instance_id`.

- **`idf1`** is how consistently each object keeps one ID, from 0 to 1. Each labeled object is paired with the one track that covers it best over the whole video. If its ID changes halfway, only one half counts. Missed and wrong boxes lower it too, so check recall and precision to see which it is.
- **`id_switches`** counts how often a labeled object's ID changed. `diff` lists where the candidate's first few happened.
- The gate rules are `idf1_min`, `idf1_decrease_max` and `id_switches_increase_max`. The last is a number of switches per video, not a share.
- A model that finds more objects can have more switches just because it tracks more, so compare IDF1 as well.
- Both follow the MOTChallenge definitions, with IoU >= 0.5. Only labeled frames that both runs processed count, so a realtime run that drops frames is scored on what's left.
- IDs only have to be consistent, not equal to the ones in the labels. Every labeled object needs its own ID in each frame, or there's no score. Detections without a track ID are left out.

### Scoring VLM answers

`vlm_event_agreement` compares the two runs' answers frame by frame, one JSON field at a time. Values must be equal unless you say otherwise. These options work with `diff` and `gate`:

- `--vlm-tolerance score=0.05` counts numbers as equal if they're at most that far apart.
- `--vlm-any-order tags` ignores the order of a list. Lists inside it, such as boxes, keep theirs.
- `--vlm-ignore-case` ignores upper and lower case in all answers.
- `--ignore-vlm-field summary` leaves a field out. Reworded text never matches, so use this for free text.

Use dots for nested fields, such as `zone.id`. A tolerance or any-order path also covers everything under it, and `(root)` means an answer that is itself a list. Except for `--vlm-ignore-case`, each option can be repeated.

Agreement can't tell you which model is right. For that, write down the right answers, one line per frame:

```json
{"frame_idx": 30, "answer": {"person_present": true, "hazard": false}}
{"frame_idx": 60, "answer": {"person_present": true, "hazard": true}}
```

```bash
cargo run --release -- diff baseline.duckdb candidate.duckdb --answers answers.jsonl
```

- `answer_accuracy` is the share of expected fields a model got right, averaged over frames. Only fields in your answer count, so you can leave out free text. Anything extra a model says is ignored.
- An answer can be an object, a list, or text in quotes for models that reply in plain text.
- Frames count from the start of the video, beginning at 0. Only frames that both runs processed are scored, so skip warmup frames and pick ones that `sample_every_n_frames` keeps.
- The gate rules are `answer_accuracy_min` and `answer_accuracy_decrease_max`.
- Accuracy can hide rare answers. If 3 of 90 frames have a hazard, a model that never reports one is still right on 97% of them. `answer_value_recall_min` and `answer_value_recall_decrease_max` check each expected value on its own: of the frames where `hazard` should be `true`, how many were? The same goes for `false`, so constant false alarms fail too. The worst value decides.
- Those two rules cover `true`, `false`, `null` and text, but not numbers or lists. Leave free text out of your answers, or each sentence counts as its own value. A value that's in only a few frames changes a lot with one mistake, so include enough of the ones that matter. `answer_value_frames_min` leaves out values with fewer frames than that, and the gate names them. Check that it doesn't leave out one you care about.

If a reply has other text around its JSON, the JSON is still used. If it has several separate JSON objects, the whole reply is compared as text.

### VLM runs

- **Failed requests:** a timeout, server error, empty reply or reply cut off by `max_tokens` is saved in `frame_errors` and the run continues. It stops if warmup fails, 5 frames in a row fail, or every frame fails. Failed frames don't count towards latency. The gate allows none unless you set `error_rate_max`.
- **Rejected settings:** if a server doesn't accept `max_tokens` or `temperature`, set it to `"none"` to leave it out of requests. The server's defaults then apply, and its default temperature usually makes answers vary between runs.
- **Unfinished runs:** `diff` warns about a run that stopped early, and `gate` fails.
- **Prompt caching:** servers such as Ollama reuse work for images they've already seen, so running the same video twice can look several times faster. If the server reports cached tokens, `diff` warns when any of the runs used the cache differently, and `gate` fails if you set a latency rule. That includes repeats: with `--repeat 3`, the second and third runs see frames the server already knows. Not every server reports them.
- **Avoiding the cache:** restart the server before each run, using `--append` instead of `--repeat`, or set `avoid_prompt_cache = true` for both runs. The second option adds a unique tag to each prompt, which can change the model's answers.
- **Image resizing on Ollama:** Ollama scales `qwen2.5vl:3b` images up to at least ~802k pixels (~1,100 tokens), so setting a smaller `target_width` saves no time there.

## Try it with a real model

- **YOLO:** export an ONNX model and point [`examples/yolo_eval.toml`](examples/yolo_eval.toml) at it. Build with `--features coreml`, `cuda` or `tensorrt` for hardware acceleration. The run stops if the accelerator can't load. Layers it doesn't support still run on the CPU, so check that it's actually faster for your model: on an M3 Pro Mac, `coreml` was 27–37% slower at p95 than CPU on `yolo11n` (identical outputs, 3 repeats × 3 KITTI clips) and ~7% faster on `yolo11s` (single run).
  It has to be a detection model from YOLOv8 or newer, or one with the same output. YOLOv5, YOLOv7, segmentation and pose models are rejected if their output shape, or the details in the ONNX file, show what they are. Class names come from the ONNX file, unless you set `labels_path`. If the file has none, set it, or classes are called `class_0`, `class_1` and so on, and their number can't be checked.
- **VLM:** start an OpenAI-compatible server and set its address in [`examples/vlm_eval.toml`](examples/vlm_eval.toml).

## Use your own model

Start from [`examples/custom_model.py`](examples/custom_model.py), put your model in it, and set `command` in [`examples/custom_eval.toml`](examples/custom_eval.toml):

```bash
cargo run --release -- run --config examples/custom_eval.toml --video sample.mp4 --out custom.duckdb
```

streamdiff starts your program once. For each frame it writes one line of JSON to the program's stdin, followed by `bytes` bytes of raw RGB pixels:

```json
{"frame_idx": 0, "stream_ts_ms": 0.0, "width": 640, "height": 360, "format": "rgb24", "bytes": 691200}
```

The program writes one line of JSON to stdout for each frame, in order:

```json
{"frame_idx": 0, "detections": [{"class_name": "person", "box": [10, 20, 110, 220], "score": 0.9, "track_id": 1}]}
```

- `box` is `[x1, y1, x2, y2]` in pixels. `score`, `class_id` and `track_id` are optional, but the tracking metrics need `track_id`. Using one `track_id` for two objects of the same class in a frame stops the run.
- For a VLM, send `text` instead of or as well as `detections`, plus `ttft_ms` and `tokens_out` if you have them. JSON inside `text` is compared field by field.
- `"skipped": true` means the model didn't run on that frame. `"error": "..."` records a failed frame and continues.
- Print logs to stderr. Anything else on stdout stops the run, and so does a crash or a reply that takes longer than `timeout_secs`.
- Latency includes sending the frame to your program. Input closes when the run ends, and the program then has 2 seconds to exit.

The command in a config file runs on your machine, so only use configs you trust.

Frames go to whatever `endpoint` you configure, so check it before using private video.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache-2.0](LICENSE). Model weights aren't included and have their own licenses. Ultralytics YOLO weights, for example, are AGPL-3.0.
