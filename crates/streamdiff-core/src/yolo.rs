use crate::runner::{Runner, RunnerOutput};
use crate::schema::Detection;
use crate::tracker::{ByteTracker, TrackerConfig, box_iou};
use crate::video::Frame;
use anyhow::{Context, Result, bail};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::SessionBuilder;
use ort::value::Tensor;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

#[derive(Debug, Clone)]
pub struct OnnxYoloOptions {
    pub model_path: String,
    pub input_size: u32,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub labels_path: Option<String>,
    pub enable_tracking: bool,
    pub tracker: TrackerConfig,
}

impl OnnxYoloOptions {
    /// With tracking on, boxes below `conf_threshold` must still reach the tracker so it can use
    /// them to extend existing tracks.
    fn decode_threshold(&self) -> f32 {
        if self.enable_tracking {
            self.conf_threshold.min(self.tracker.low_thresh)
        } else {
            self.conf_threshold
        }
    }

    /// `conf_threshold` stays a floor on the boxes that can start a track.
    fn tracker_config(&self) -> TrackerConfig {
        TrackerConfig {
            high_thresh: self.tracker.high_thresh.max(self.conf_threshold),
            ..self.tracker.clone()
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LetterboxTransform {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub orig_w: f32,
    pub orig_h: f32,
}

pub struct OnnxYoloRunner {
    session: Session,
    input_name: String,
    opts: OnnxYoloOptions,
    /// By class number, from the labels file or else the ONNX file.
    class_names: BTreeMap<i32, String>,
    /// How many classes the model has, if the ONNX file or the labels file says.
    class_count: Option<usize>,
    tracker: Option<ByteTracker>,
    runtime_label: &'static str,
}

impl OnnxYoloRunner {
    pub fn new(opts: OnnxYoloOptions) -> Result<Self> {
        if !Path::new(&opts.model_path).exists() {
            bail!("YOLO ONNX model not found: {}", opts.model_path);
        }
        if opts.input_size == 0 {
            bail!("input_size must be > 0");
        }

        let labels = match &opts.labels_path {
            Some(path) => load_labels(Path::new(path))?,
            None => BTreeMap::new(),
        };

        let (accelerator, runtime_label) = accelerator();
        let session = session_builder(accelerator)?
            .commit_from_file(&opts.model_path)
            .map_err(|e| anyhow::anyhow!("failed to load ONNX model {}: {e}", opts.model_path))?;

        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .context("ONNX model has no inputs")?;

        let metadata = session.metadata().map_err(|e| {
            anyhow::anyhow!("failed to read the metadata of {}: {e}", opts.model_path)
        })?;
        // Ultralytics exports say what they're for.
        if let Some(task) = metadata.custom("task").filter(|t| t != "detect") {
            bail!(
                "{} is a '{task}' model, but onnx_yolo only runs detection models",
                opts.model_path
            );
        }
        let own_names = metadata
            .custom("names")
            .map(|names| parse_names(&names))
            .unwrap_or_default();
        drop(metadata);
        let class_count = [own_names.len(), labels.len()].into_iter().find(|n| *n > 0);
        let class_names = if labels.is_empty() { own_names } else { labels };

        let tracker = opts
            .enable_tracking
            .then(|| ByteTracker::new(opts.tracker_config()));

        Ok(Self {
            session,
            input_name,
            opts,
            class_names,
            class_count,
            tracker,
            runtime_label,
        })
    }

    fn class_name(&self, class_id: i32) -> String {
        match self.class_names.get(&class_id) {
            Some(name) => name.clone(),
            None => format!("class_{class_id}"),
        }
    }
}

impl Runner for OnnxYoloRunner {
    fn runtime_name(&self) -> &'static str {
        self.runtime_label
    }

    fn run_frame(&mut self, run_id: &str, frame: &Frame) -> Result<RunnerOutput> {
        let size = self.opts.input_size as usize;
        let (nchw, lb) = letterbox_rgb_to_nchw(&frame.rgb, frame.width, frame.height, size)?;

        let input_tensor = Tensor::from_array(([1usize, 3, size, size], nchw))
            .map_err(|e| anyhow::anyhow!("failed to build input tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_tensor])
            .map_err(|e| anyhow::anyhow!("ONNX inference failed: {e}"))?;

        let (_, first_output) = outputs
            .iter()
            .next()
            .context("ONNX model produced no outputs")?;
        let (shape, data) = first_output
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("failed to extract float32 output tensor: {e}"))?;

        let dims: Vec<i64> = shape.iter().copied().collect();
        check_output_layout(&dims, self.opts.input_size, self.class_count)?;
        let raw_boxes = decode_yolo_output(
            &dims,
            data,
            self.opts.decode_threshold(),
            self.opts.iou_threshold,
            lb,
        )?;
        drop(outputs);

        let dets: Vec<Detection> = raw_boxes
            .into_iter()
            .map(|b| Detection {
                run_id: run_id.to_string(),
                frame_idx: frame.index,
                stream_ts_ms: frame.stream_ts_ms,
                track_id: None,
                class_id: b.class_id,
                class_name: self.class_name(b.class_id),
                score: b.score,
                x1: b.x1,
                y1: b.y1,
                x2: b.x2,
                y2: b.y2,
            })
            .collect();

        let detections = match &mut self.tracker {
            Some(tracker) => tracker.update(frame.index, dets),
            None => dets,
        };

        Ok(RunnerOutput {
            skipped: false,
            detections,
            ..Default::default()
        })
    }
}

/// ONNX Runtime allows one environment per process, so repeated runs share it.
fn ort_env() -> Result<Environment> {
    static SHARED: Mutex<Option<Environment>> = Mutex::new(None);
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = &*shared {
        return Ok(env.clone());
    }
    let env = ort::init()
        .build()
        .map_err(|e| anyhow::anyhow!("failed to start ONNX Runtime: {e}"))?;
    Ok(shared.insert(env).clone())
}

/// Turns on an accelerator for a session.
type Accelerator = fn(&mut SessionBuilder) -> ort::Result<()>;

/// The accelerator this build uses, if any, and the runtime name to record.
#[allow(unreachable_code)]
fn accelerator() -> (Option<Accelerator>, &'static str) {
    #[cfg(any(feature = "tensorrt", feature = "cuda", feature = "coreml"))]
    use ort::ep::ExecutionProvider;

    #[cfg(feature = "tensorrt")]
    return (
        Some(|b| ort::ep::TensorRT::default().register(b)),
        "ort-tensorrt",
    );
    #[cfg(feature = "cuda")]
    return (Some(|b| ort::ep::CUDA::default().register(b)), "ort-cuda");
    #[cfg(feature = "coreml")]
    return (
        Some(|b| ort::ep::CoreML::default().register(b)),
        "ort-coreml",
    );
    (None, "ort-cpu")
}

fn session_builder(accelerator: Option<Accelerator>) -> Result<SessionBuilder> {
    let mut builder =
        Session::builder(&ort_env()?).map_err(|e| anyhow::anyhow!("ort session builder: {e}"))?;
    if let Some(enable) = accelerator {
        // Falling back to the CPU would record CPU timings under the accelerator's name.
        enable(&mut builder)
            .map_err(|e| anyhow::anyhow!("this build's accelerator failed to load: {e}"))?;
    }
    Ok(builder)
}

fn load_labels(path: &Path) -> Result<BTreeMap<i32, String>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read labels file {}", path.display()))?;
    Ok(raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(ToOwned::to_owned)
        .zip(0..)
        .map(|(name, id)| (id, name))
        .collect())
}

/// Aspect-preserving resize with constant gray padding (114/255) into NCHW float32 `[0, 1]`.
pub fn letterbox_rgb_to_nchw(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst: usize,
) -> Result<(Vec<f32>, LetterboxTransform)> {
    let expected = (src_w as usize) * (src_h as usize) * 3;
    if rgb.len() != expected {
        bail!(
            "RGB buffer mismatch: expected {expected} bytes, got {}",
            rgb.len()
        );
    }
    if src_w == 0 || src_h == 0 || dst == 0 {
        bail!("invalid image dimensions for letterbox");
    }

    let scale = (dst as f32 / src_w as f32).min(dst as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst);
    let new_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst);
    let pad_x = (dst - new_w) / 2;
    let pad_y = (dst - new_h) / 2;

    let plane = dst * dst;
    let pad_val = 114.0_f32 / 255.0_f32;
    let mut out = vec![pad_val; 3 * plane];

    for y in 0..new_h {
        let sy = ((y as f32 + 0.5) / scale - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h as usize - 1);
        let fy = sy - y0 as f32;
        let dy = y + pad_y;

        for x in 0..new_w {
            let sx = ((x as f32 + 0.5) / scale - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w as usize - 1);
            let fx = sx - x0 as f32;
            let dx = x + pad_x;
            let out_idx = dy * dst + dx;

            for c in 0..3 {
                let p00 = rgb[(y0 * src_w as usize + x0) * 3 + c] as f32;
                let p10 = rgb[(y0 * src_w as usize + x1) * 3 + c] as f32;
                let p01 = rgb[(y1 * src_w as usize + x0) * 3 + c] as f32;
                let p11 = rgb[(y1 * src_w as usize + x1) * 3 + c] as f32;
                let top = p00 + (p10 - p00) * fx;
                let bot = p01 + (p11 - p01) * fx;
                out[c * plane + out_idx] = (top + (bot - top) * fy) / 255.0;
            }
        }
    }

    Ok((
        out,
        LetterboxTransform {
            scale,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
            orig_w: src_w as f32,
            orig_h: src_h as f32,
        },
    ))
}

#[derive(Debug, Clone, Copy)]
pub struct DecodedBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub class_id: i32,
}

/// Reads the class names in ONNX metadata, by class number. It holds a Python dict or list, such as
/// `{0: 'person', 1: "driver's seat"}`, or the same as JSON.
fn parse_names(names: &str) -> BTreeMap<i32, String> {
    let mut out = BTreeMap::new();
    let mut key: Option<String> = None;
    let mut current: Option<String> = None;
    let mut quote = None;
    let mut chars = names.chars();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some(_), '\\') => current.get_or_insert_default().extend(chars.next()),
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => current.get_or_insert_default().push(c),
            (None, '\'' | '"') => {
                quote = Some(c);
                current = Some(String::new());
            }
            (None, ':') => key = current.take(),
            (None, ',' | '}' | ']') => {
                let (key, Some(value)) = (key.take(), current.take()) else {
                    continue;
                };
                match key.map(|k| (k.parse(), k)) {
                    None => out.insert(out.len() as i32, value),
                    Some((Ok(id), _)) => out.insert(id, value),
                    // Some exporters write `{"person": 0}`.
                    Some((Err(_), name)) => value.parse().ok().and_then(|id| out.insert(id, name)),
                };
            }
            (None, c) if c.is_alphanumeric() => current.get_or_insert_default().push(c),
            _ => {}
        }
    }
    out
}

/// Rejects outputs that `decode_yolo_output` would misread, since those give plausible but wrong
/// boxes instead of an error. For example, YOLOv5's objectness would become the score of class 0.
fn check_output_layout(dims: &[i64], input_size: u32, class_count: Option<usize>) -> Result<()> {
    let &[1, d1, d2] = dims else {
        return Ok(()); // The decoder rejects these itself.
    };
    // One box per cell of grids with strides 8, 16 and 32, and 64 in larger models.
    let cells = |strides: &[i64]| {
        strides
            .iter()
            .map(|s| (input_size as i64 / s).pow(2))
            .sum::<i64>()
    };
    let grids = [cells(&[8, 16, 32]), cells(&[8, 16, 32, 64])];
    // Older models predict three boxes per cell.
    if grids.iter().any(|g| d1.max(d2) == 3 * g) {
        bail!(
            "output shape {dims:?} looks like YOLOv5 or YOLOv7, which onnx_yolo can't read; use a newer YOLO, or run the model through stdio_jsonl"
        );
    }
    if d2 == 6 && !grids.contains(&d1) {
        return Ok(()); // Finished boxes, with the class as a number.
    }
    let channels = d1.min(d2);
    if let Some(classes) = class_count
        && channels != 4 + classes as i64
    {
        bail!(
            "output shape {dims:?} has {channels} values per box, but a detection model with {classes} classes has {}; check that it's a detection model and that labels_path lists all its classes",
            4 + classes
        );
    }
    if d2 == 6 {
        bail!(
            "output shape {dims:?} is ambiguous; export the model without swapping its output's axes"
        );
    }
    Ok(())
}

/// Decodes common YOLO ONNX output layouts:
/// - `[1, 4 + C, N]` (standard anchor-free export)
/// - `[1, N, 6]` (end-to-end NMS export: `x1, y1, x2, y2, score, class_id`)
pub fn decode_yolo_output(
    dims: &[i64],
    data: &[f32],
    conf_thresh: f32,
    iou_thresh: f32,
    lb: LetterboxTransform,
) -> Result<Vec<DecodedBox>> {
    if dims.len() != 3 || dims[0] != 1 {
        bail!("unsupported YOLO output shape: {dims:?} (expected [1, 4+C, N] or [1, N, 6])");
    }

    let d1 = dims[1] as usize;
    let d2 = dims[2] as usize;
    if data.len() < d1 * d2 {
        bail!("YOLO output buffer smaller than shape {dims:?}");
    }

    // End-to-end NMS format: [1, N, 6]
    if d2 == 6 {
        let mut boxes = Vec::new();
        for i in 0..d1 {
            let base = i * 6;
            let score = data[base + 4];
            if score < conf_thresh {
                continue;
            }
            let (x1, y1, x2, y2) = unletterbox(
                data[base],
                data[base + 1],
                data[base + 2],
                data[base + 3],
                lb,
            );
            if x2 > x1 && y2 > y1 {
                boxes.push(DecodedBox {
                    x1,
                    y1,
                    x2,
                    y2,
                    score,
                    class_id: data[base + 5].round() as i32,
                });
            }
        }
        return Ok(boxes);
    }

    // Anchor-free [1, 4+C, N] (or transposed [1, N, 4+C]).
    // Real exports have many more anchors than channels (e.g. 8400 vs 84), so `d1 <= d2`
    // cleanly distinguishes the standard layout from transposed exports.
    let (channels, anchors, transposed) = if d1 <= d2 {
        (d1, d2, false)
    } else {
        (d2, d1, true)
    };
    if channels <= 4 {
        bail!("invalid YOLO channel dimension in shape {dims:?}");
    }
    let num_classes = channels - 4;
    let mut candidates = Vec::new();

    for a in 0..anchors {
        let at = |c: usize| -> f32 {
            if transposed {
                data[a * channels + c]
            } else {
                data[c * anchors + a]
            }
        };

        let mut best_score = 0.0_f32;
        let mut best_cls = 0i32;
        for c in 0..num_classes {
            let s = at(4 + c);
            if s > best_score {
                best_score = s;
                best_cls = c as i32;
            }
        }
        if best_score < conf_thresh {
            continue;
        }

        let cx = at(0);
        let cy = at(1);
        let w = at(2);
        let h = at(3);
        let (x1, y1, x2, y2) =
            unletterbox(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5, lb);
        if x2 > x1 && y2 > y1 {
            candidates.push(DecodedBox {
                x1,
                y1,
                x2,
                y2,
                score: best_score,
                class_id: best_cls,
            });
        }
    }

    Ok(class_aware_nms(candidates, iou_thresh))
}

fn unletterbox(x1: f32, y1: f32, x2: f32, y2: f32, lb: LetterboxTransform) -> (f32, f32, f32, f32) {
    let inv = 1.0 / lb.scale;
    (
        ((x1 - lb.pad_x) * inv).clamp(0.0, lb.orig_w),
        ((y1 - lb.pad_y) * inv).clamp(0.0, lb.orig_h),
        ((x2 - lb.pad_x) * inv).clamp(0.0, lb.orig_w),
        ((y2 - lb.pad_y) * inv).clamp(0.0, lb.orig_h),
    )
}

pub fn class_aware_nms(mut boxes: Vec<DecodedBox>, iou_thresh: f32) -> Vec<DecodedBox> {
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<DecodedBox> = Vec::new();
    for b in boxes {
        let suppressed = keep.iter().any(|k| {
            k.class_id == b.class_id
                && box_iou([k.x1, k.y1, k.x2, k.y2], [b.x1, b.y1, b.x2, b.y2]) > iou_thresh
        });
        if !suppressed {
            keep.push(b);
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(conf_threshold: f32, enable_tracking: bool) -> OnnxYoloOptions {
        OnnxYoloOptions {
            model_path: String::new(),
            input_size: 640,
            conf_threshold,
            iou_threshold: 0.45,
            labels_path: None,
            enable_tracking,
            tracker: TrackerConfig::default(), // high 0.5, low 0.1
        }
    }

    #[test]
    fn tracking_decodes_down_to_the_low_track_threshold() {
        assert_eq!(options(0.25, true).decode_threshold(), 0.1);
        assert_eq!(options(0.25, false).decode_threshold(), 0.25);
    }

    #[test]
    fn conf_threshold_still_limits_which_boxes_start_tracks() {
        assert_eq!(options(0.7, true).tracker_config().high_thresh, 0.7);
        assert_eq!(options(0.25, true).tracker_config().high_thresh, 0.5);
    }

    #[test]
    fn letterbox_preserves_aspect_and_pads() {
        let w = 4u32;
        let h = 2u32;
        let rgb = vec![255u8; (w * h * 3) as usize];
        let (nchw, lb) = letterbox_rgb_to_nchw(&rgb, w, h, 4).unwrap();
        assert_eq!(nchw.len(), 3 * 4 * 4);
        assert!((lb.scale - 1.0).abs() < 1e-6);
        assert_eq!(lb.pad_x, 0.0);
        assert_eq!(lb.pad_y, 1.0);
        // Top padding row should be ~114/255.
        assert!((nchw[0] - 114.0 / 255.0).abs() < 1e-4);
        // Center row should be 1.0.
        assert!((nchw[4] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn decodes_anchor_free_layout_and_applies_nms() {
        // Shape [1, 6, 8]: 4 box coords + 2 classes, 8 anchors.
        // Anchors 0 and 1 heavily overlap on class 0; anchor 2 is class 1; anchors 3..7 are below thresh.
        let data = vec![
            // cx
            100.0, 102.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0, // cy
            100.0, 100.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0, // w
            50.0, 50.0, 40.0, 10.0, 10.0, 10.0, 10.0, 10.0, // h
            50.0, 50.0, 40.0, 10.0, 10.0, 10.0, 10.0, 10.0, // class 0
            0.9, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, // class 1
            0.05, 0.05, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let lb = LetterboxTransform {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            orig_w: 640.0,
            orig_h: 640.0,
        };
        let out = decode_yolo_output(&[1, 6, 8], &data, 0.25, 0.45, lb).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].class_id, 0);
        assert!((out[0].score - 0.9).abs() < 1e-5);
        assert_eq!(out[1].class_id, 1);
    }

    #[test]
    fn decodes_end_to_end_nms_layout() {
        let data = vec![
            10.0, 20.0, 110.0, 120.0, 0.88, 3.0, 10.0, 20.0, 110.0, 120.0, 0.05, 1.0,
        ];
        let lb = LetterboxTransform {
            scale: 2.0,
            pad_x: 0.0,
            pad_y: 0.0,
            orig_w: 320.0,
            orig_h: 240.0,
        };
        let out = decode_yolo_output(&[1, 2, 6], &data, 0.25, 0.45, lb).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].class_id, 3);
        assert!((out[0].x1 - 5.0).abs() < 1e-4);
        assert!((out[0].x2 - 55.0).abs() < 1e-4);
    }

    #[test]
    fn reads_class_names_from_metadata() {
        let names = |text| parse_names(text).into_iter().collect::<Vec<_>>();
        let expected = |names: &[(i32, &str)]| {
            names
                .iter()
                .map(|(id, name)| (*id, name.to_string()))
                .collect::<Vec<_>>()
        };
        for (text, classes) in [
            (
                "{0: 'person', 1: 'traffic light'}",
                &[(0, "person"), (1, "traffic light")][..],
            ),
            (
                r#"{0: "driver's seat", 1: 'a\'b, "c": {2}'}"#,
                &[(0, "driver's seat"), (1, r#"a'b, "c": {2}"#)],
            ),
            ("['person', 'car']", &[(0, "person"), (1, "car")]),
            // The numbers count, not the order.
            ("{2: 'car', 0: 'person'}", &[(0, "person"), (2, "car")]),
            // JSON has to quote its keys, which aren't names.
            (
                r#"{"0": "person", "1": "car"}"#,
                &[(0, "person"), (1, "car")],
            ),
            // Some exporters write it the other way around.
            (r#"{"car": 1, "person": 0}"#, &[(0, "person"), (1, "car")]),
            ("{0: 'été'}", &[(0, "été")]),
            ("{}", &[]),
        ] {
            assert_eq!(names(text), expected(classes), "{text}");
        }
    }

    #[test]
    fn layouts_that_would_be_misread_are_errors() {
        let check = |dims: &[i64], classes| check_output_layout(dims, 640, classes);
        // Standard, transposed and finished boxes, with and without a known class count.
        for dims in [[1, 84, 8400], [1, 8400, 84], [1, 300, 6]] {
            check(&dims, Some(80)).unwrap();
            check(&dims, None).unwrap();
        }
        check(&[1, 6, 8400], Some(2)).unwrap();

        let error = |dims: &[i64], classes| check(dims, classes).unwrap_err().to_string();
        // YOLOv5 with 80 classes, with 1 class (which looks like finished boxes), and with a larger input.
        for dims in [[1, 25200, 85], [1, 25200, 6]] {
            assert!(error(&dims, None).contains("YOLOv5"));
        }
        assert!(
            check_output_layout(&[1, 102000, 85], 1280, None)
                .unwrap_err()
                .to_string()
                .contains("YOLOv5")
        );
        // Objectness, masks and keypoints all add values.
        for (dims, classes) in [
            ([1, 85, 8400], 80),
            ([1, 116, 8400], 80),
            ([1, 56, 8400], 1),
            ([1, 300, 57], 1),
        ] {
            assert!(error(&dims, Some(classes)).contains("values per box"));
        }
        // Two classes with swapped axes look like finished boxes.
        assert!(error(&[1, 8400, 6], Some(2)).contains("ambiguous"));
    }

    #[test]
    fn an_accelerator_that_fails_to_load_is_an_error() {
        let result = session_builder(Some(|_| Err(ort::Error::new("driver not found"))));
        let err = result.err().expect("fell back to the CPU").to_string();
        assert!(err.contains("driver not found"), "{err}");
    }

    #[test]
    fn a_second_model_can_load_in_the_same_process() {
        drop(ort_env().unwrap());
        ort_env().unwrap();
    }
}
