//! Scores detections against labeled ground truth.

use crate::average_precision::{
    ApFrame, AveragePrecision, ClassAp, ObjectKind, average_precision, share_inside,
};
use crate::detection_diff::{
    DetectedBox, DetectionAgreement, FrameDetections, MATCH_IOU, compare_detections, match_boxes,
};
use crate::tracker::box_iou;
use crate::tracking::{TrackAccuracy, score_tracks};
use anyhow::{Context, Result, bail};
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Ignore {
    No,
    /// Detections here are neither right nor wrong, e.g. a reflection.
    Object,
    /// An area with too many objects of one class to label one by one.
    Crowd,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LabelBox {
    pub class_name: String,
    pub xyxy: [f32; 4],
    pub ignore: Ignore,
    /// The same for one object in every frame. `None` if the labels don't say.
    pub track_id: Option<i64>,
}

#[derive(Debug, Clone, Default)]
pub struct LabelFrame {
    /// Image size the boxes refer to. `None` means the original video size.
    pub size: Option<(f32, f32)>,
    pub boxes: Vec<LabelBox>,
}

#[derive(Debug, Clone, Default)]
pub struct Labels {
    /// Classes that were labeled. Detections of other classes aren't scored.
    pub classes: BTreeSet<String>,
    /// By video frame, starting at 0. Frames that aren't here weren't labeled.
    pub frames: BTreeMap<i64, LabelFrame>,
}

/// Original video size, and the size of the frames the model was given.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSizes {
    pub source: (f32, f32),
    pub frame: (f32, f32),
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Accuracy {
    /// Share of labeled objects the run found.
    pub recall: Option<f64>,
    /// Share of the run's detections that match a labeled object.
    pub precision: Option<f64>,
    pub classes: Vec<ClassAccuracy>,
    /// `missed` objects weren't found; `extra` detections match no label.
    pub matches: DetectionAgreement,
    /// `None` unless both the run and the labels have track IDs.
    pub tracking: Option<TrackAccuracy>,
    /// `None` if nothing is labeled or the run has no real confidence scores.
    pub average_precision: Option<AveragePrecision>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClassAccuracy {
    pub class_name: String,
    pub labeled: u64,
    pub detected: u64,
    pub recall: Option<f64>,
    pub precision: Option<f64>,
    /// `None` if the class isn't labeled in these frames.
    pub average_precision: Option<ClassAp>,
}

impl Labels {
    /// Reads COCO JSON (`.json`) or MOTChallenge text (anything else).
    ///
    /// `start` is the number the labels use for the video's first frame. `renames` maps label
    /// class names to the names the model uses.
    pub fn load(path: &Path, start: Option<i64>, renames: &[(String, String)]) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read labels file {}", path.display()))?;
        let is_json = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let mut labels = if is_json {
            parse_coco(&text, start)
        } else {
            parse_mot(&text, start.unwrap_or(1))
        }
        .with_context(|| format!("failed to parse labels file {}", path.display()))?;

        if labels.frames.is_empty() {
            bail!("there are no labels in {}", path.display());
        }
        if let Some((&first, _)) = labels.frames.first_key_value()
            && first < 0
        {
            bail!("a label comes before the video's first frame; check --labels-start");
        }
        labels.rename(renames)?;
        Ok(labels)
    }

    pub(crate) fn rename(&mut self, renames: &[(String, String)]) -> Result<()> {
        let renames: BTreeMap<&str, &str> = renames
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        for from in renames.keys() {
            if !self.classes.contains(*from) {
                let known: Vec<_> = self.classes.iter().map(String::as_str).collect();
                bail!(
                    "'{from}' isn't a labeled class; the labels have: {}",
                    known.join(", ")
                );
            }
        }
        let new_name = |name: &String| match renames.get(name.as_str()) {
            Some(to) => to.to_string(),
            None => name.clone(),
        };
        self.classes = self.classes.iter().map(new_name).collect();
        for b in self.frames.values_mut().flat_map(|f| &mut f.boxes) {
            b.class_name = new_name(&b.class_name);
        }
        Ok(())
    }

    /// Scores the frames that have both labels and detections. `sizes` is `None` when the
    /// detections are already in the labels' pixels.
    pub fn score(
        &self,
        detections: &BTreeMap<i64, FrameDetections>,
        sizes: Option<FrameSizes>,
    ) -> Accuracy {
        let mut truth = BTreeMap::new();
        let mut found = BTreeMap::new();
        let mut ranked: BTreeMap<String, Vec<ApFrame>> = self
            .classes
            .iter()
            .map(|c| (c.clone(), Vec::new()))
            .collect();
        for (&idx, frame) in &self.frames {
            let Some(dets) = detections.get(&idx) else {
                continue;
            };
            let scale = match sizes {
                Some(s) => {
                    let from = frame.size.unwrap_or(s.source);
                    (s.frame.0 / from.0, s.frame.1 / from.1)
                }
                None => (1.0, 1.0),
            };
            let scaled = |b: &LabelBox| {
                let [x1, y1, x2, y2] = b.xyxy;
                [x1 * scale.0, y1 * scale.1, x2 * scale.0, y2 * scale.1]
            };
            let mut objects = Vec::new();
            let mut ignored = Vec::new();
            for b in &frame.boxes {
                match b.ignore {
                    Ignore::No if self.classes.contains(&b.class_name) => {
                        objects.push(DetectedBox {
                            class_name: b.class_name.clone(),
                            xyxy: scaled(b),
                            track_id: b.track_id,
                            score: 1.0,
                        });
                    }
                    Ignore::No => {}
                    kind => ignored.push((kind, &b.class_name, scaled(b))),
                }
            }

            let mut boxes: Vec<DetectedBox> = dets
                .boxes
                .iter()
                .filter(|b| self.classes.contains(&b.class_name))
                .cloned()
                .collect();
            for (class_name, frames) in &mut ranked {
                let labeled = objects
                    .iter()
                    .filter(|o| o.class_name == *class_name)
                    .map(|o| (o.xyxy, ObjectKind::Object));
                let unscored = ignored.iter().filter_map(|&(kind, name, area)| match kind {
                    Ignore::Crowd => (name == class_name).then_some((area, ObjectKind::Crowd)),
                    _ => Some((area, ObjectKind::Ignored)),
                });
                let detected = boxes.iter().filter(|b| b.class_name == *class_name);
                frames.push(ApFrame {
                    objects: labeled.chain(unscored).collect(),
                    detections: detected.map(|b| (b.xyxy, b.score)).collect(),
                });
            }
            if !ignored.is_empty() {
                // Real objects get first pick; only leftover detections can be ignored.
                let mut keep = vec![false; boxes.len()];
                for (_, _, di) in match_boxes(&objects, &boxes) {
                    keep[di] = true;
                }
                let mut keep = keep.into_iter();
                boxes.retain(|b| {
                    keep.next().unwrap_or(true)
                        || !ignored.iter().any(|&(kind, class_name, area)| match kind {
                            Ignore::Crowd => {
                                b.class_name == *class_name
                                    && share_inside(b.xyxy, area) >= MATCH_IOU
                            }
                            _ => box_iou(b.xyxy, area) >= MATCH_IOU,
                        })
                });
            }

            let stream_ts_ms = dets.stream_ts_ms;
            truth.insert(
                idx,
                FrameDetections {
                    stream_ts_ms,
                    boxes: objects,
                },
            );
            found.insert(
                idx,
                FrameDetections {
                    stream_ts_ms,
                    boxes,
                },
            );
        }

        let matches = compare_detections(&truth, &found);
        let ratio =
            |part: u64, rest: u64| (part + rest > 0).then(|| part as f64 / (part + rest) as f64);
        let (average_precision, class_ap) = average_precision(&ranked).unzip();
        let class_ap = class_ap.unwrap_or_default();
        Accuracy {
            recall: ratio(matches.matched, matches.missed),
            precision: ratio(matches.matched, matches.extra),
            classes: matches
                .classes
                .iter()
                .map(|c| ClassAccuracy {
                    class_name: c.class_name.clone(),
                    labeled: c.matched + c.missed,
                    detected: c.matched + c.extra,
                    recall: ratio(c.matched, c.missed),
                    precision: ratio(c.matched, c.extra),
                    average_precision: class_ap.get(&c.class_name).copied(),
                })
                .collect(),
            matches,
            tracking: score_tracks(&truth, &found),
            average_precision,
        }
    }
}

/// `frame,id,x,y,w,h,flag[,class,visibility]`, where flag 0 means "don't score this one".
/// MOT15 files have ten columns instead, ending in world coordinates, and only label people.
fn parse_mot(text: &str, start: i64) -> Result<Labels> {
    let mut labels = Labels::default();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v = line
            .split(',')
            .map(|f| f.trim().parse::<f64>())
            .collect::<Result<Vec<_>, _>>()
            .with_context(|| format!("line {}: expected comma-separated numbers", i + 1))?;
        if v.len() < 6 {
            bail!("line {}: expected at least frame,id,x,y,w,h", i + 1);
        }
        let class_id = if (8..=9).contains(&v.len()) {
            v[7] as i64
        } else {
            1
        };
        let class_name = match class_id {
            1 | -1 => "person".to_string(),
            3 => "car".to_string(),
            4 => "bicycle".to_string(),
            5 => "motorcycle".to_string(),
            other => format!("class_{other}"),
        };
        // Person on a vehicle, static person, distractor and reflection aren't scored either way.
        let unscored = matches!(class_id, 2 | 7 | 8 | 12) || v.get(6) == Some(&0.0);
        if !unscored {
            labels.classes.insert(class_name.clone());
        }
        labels
            .frames
            .entry(v[0] as i64 - start)
            .or_default()
            .boxes
            .push(LabelBox {
                class_name,
                xyxy: [v[2], v[3], v[2] + v[4], v[3] + v[5]].map(|n| n as f32),
                ignore: if unscored { Ignore::Object } else { Ignore::No },
                // Files without IDs have -1 here.
                track_id: Some(v[1] as i64).filter(|id| *id >= 0),
            });
    }
    // The format can't list an empty frame, so gaps mean nothing was there.
    if let (Some(&first), Some(&last)) = (labels.frames.keys().next(), labels.frames.keys().last())
    {
        for idx in first..=last {
            labels.frames.entry(idx).or_default();
        }
    }
    Ok(labels)
}

#[derive(Deserialize)]
struct Coco {
    images: Vec<CocoImage>,
    annotations: Vec<CocoAnnotation>,
    categories: Vec<CocoCategory>,
    #[serde(default)]
    videos: Vec<IgnoredAny>,
}

#[derive(Deserialize)]
struct CocoImage {
    id: i64,
    #[serde(default)]
    file_name: String,
    frame_id: Option<i64>,
    width: Option<f32>,
    height: Option<f32>,
}

#[derive(Deserialize)]
struct CocoAnnotation {
    image_id: i64,
    category_id: i64,
    /// `x, y, width, height`
    bbox: [f32; 4],
    #[serde(default)]
    iscrowd: u8,
    /// Non-standard flag (e.g. KITTI DontCare or unscored regions): matches any class and counts
    /// neither as missed nor extra. Accepts `0`/`1` or `false`/`true`.
    #[serde(default, deserialize_with = "flag_bool")]
    ignore: bool,
    /// Not part of COCO itself, but common in its video versions. Can be text.
    #[serde(alias = "instance_id")]
    track_id: Option<Value>,
}

fn flag_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Flag {
        Bool(bool),
        Int(i64),
    }
    match Flag::deserialize(deserializer)? {
        Flag::Bool(b) => Ok(b),
        Flag::Int(n) => Ok(n != 0),
    }
}

#[derive(Deserialize)]
struct CocoCategory {
    id: i64,
    name: String,
}

fn parse_coco(text: &str, start: Option<i64>) -> Result<Labels> {
    let coco: Coco = serde_json::from_str(text)?;
    if coco.videos.len() > 1 {
        bail!(
            "the labels cover {} videos; split them into one file each",
            coco.videos.len()
        );
    }
    let names: BTreeMap<i64, &str> = coco
        .categories
        .iter()
        .map(|c| (c.id, c.name.as_str()))
        .collect();
    let mut labels = Labels {
        classes: names.values().map(|n| n.to_string()).collect(),
        ..Default::default()
    };

    let mut frame_of = BTreeMap::new();
    for img in &coco.images {
        let idx = match (img.frame_id, start) {
            (Some(n), _) => n - start.unwrap_or(0),
            (None, Some(start)) => {
                let n = trailing_number(&img.file_name).with_context(|| {
                    format!(
                        "image '{}' has no frame_id or number in its name",
                        img.file_name
                    )
                })?;
                n - start
            }
            (None, None) => bail!(
                "images have no frame_id, so frame numbers come from file names; pass --labels-start with the number of the video's first frame (usually 0 or 1)"
            ),
        };
        let frame = LabelFrame {
            size: img
                .width
                .zip(img.height)
                .filter(|(w, h)| *w > 0.0 && *h > 0.0),
            boxes: Vec::new(),
        };
        if labels.frames.insert(idx, frame).is_some() {
            bail!(
                "more than one image is labeled as frame {}",
                idx + start.unwrap_or(0)
            );
        }
        frame_of.insert(img.id, idx);
    }

    let mut tracks: BTreeMap<String, i64> = BTreeMap::new();
    for a in &coco.annotations {
        let idx = frame_of
            .get(&a.image_id)
            .with_context(|| format!("an annotation refers to missing image {}", a.image_id))?;
        let class_name = names.get(&a.category_id).with_context(|| {
            format!("an annotation refers to missing category {}", a.category_id)
        })?;
        let [x, y, w, h] = a.bbox;
        labels.frames.entry(*idx).or_default().boxes.push(LabelBox {
            class_name: class_name.to_string(),
            xyxy: [x, y, x + w, y + h],
            ignore: if a.ignore {
                Ignore::Object
            } else if a.iscrowd != 0 {
                Ignore::Crowd
            } else {
                Ignore::No
            },
            track_id: a.track_id.as_ref().map(|id| {
                let next = tracks.len() as i64;
                *tracks.entry(id.to_string()).or_insert(next)
            }),
        });
    }
    Ok(labels)
}

/// `12` for `clip/img_0012.jpg`.
fn trailing_number(file_name: &str) -> Option<i64> {
    let stem = Path::new(file_name).file_stem()?.to_str()?;
    let digits = stem.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    stem[digits..].parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(ext: &str, text: &str, start: Option<i64>, renames: &[(&str, &str)]) -> Result<Labels> {
        let path = std::env::temp_dir().join(format!("streamdiff-{}.{ext}", uuid::Uuid::new_v4()));
        std::fs::write(&path, text).unwrap();
        let renames: Vec<_> = renames
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        let out = Labels::load(&path, start, &renames);
        std::fs::remove_file(&path).unwrap();
        out
    }

    fn load_err(ext: &str, text: &str) -> String {
        format!("{:#}", load(ext, text, None, &[]).unwrap_err())
    }

    fn label(class_name: &str, xyxy: [f32; 4], ignore: Ignore) -> LabelBox {
        LabelBox {
            class_name: class_name.to_string(),
            xyxy,
            ignore,
            track_id: None,
        }
    }

    fn classes(l: &Labels) -> Vec<&str> {
        l.classes.iter().map(String::as_str).collect()
    }

    #[test]
    fn mot15_labels_are_people_and_frames_count_from_one() {
        // Ten columns: the last three are world coordinates, not a class.
        let l = load(
            "txt",
            "1,1,10,20,30,40,1,-14.0,3.0,0\n3,1,11,20,30,40,1,-1,-1,-1\n\n",
            None,
            &[],
        )
        .unwrap();
        assert_eq!(classes(&l), ["person"]);
        assert_eq!(
            l.frames[&0].boxes,
            [LabelBox {
                track_id: Some(1),
                ..label("person", [10.0, 20.0, 40.0, 60.0], Ignore::No)
            }]
        );
        // Frame 2 has no rows but lies between labeled frames, so it's labeled as empty.
        assert_eq!(l.frames.keys().copied().collect::<Vec<_>>(), [0, 1, 2]);
        assert!(l.frames[&1].boxes.is_empty());
    }

    #[test]
    fn mot17_classes_and_ignored_rows() {
        let l = load(
            "txt",
            "1,1,0,0,10,10,1,1,1\n1,2,0,0,10,10,0,3,1\n1,3,0,0,10,10,1,12,1\n1,4,0,0,10,10,0,1,0.1",
            None,
            &[],
        )
        .unwrap();
        // Cars are only ever marked "don't score" here, so they aren't a labeled class.
        assert_eq!(classes(&l), ["person"]);
        let ignored: Vec<_> = l.frames[&0].boxes.iter().map(|b| b.ignore).collect();
        assert_eq!(
            ignored,
            [Ignore::No, Ignore::Object, Ignore::Object, Ignore::Object]
        );
    }

    #[test]
    fn labels_can_start_at_another_frame_and_use_other_names() {
        let l = load(
            "txt",
            "5,1,0,0,10,10,1,1,1",
            Some(5),
            &[("person", "human")],
        )
        .unwrap();
        assert_eq!(classes(&l), ["human"]);
        assert_eq!(l.frames[&0].boxes[0].class_name, "human");
        assert!(load("txt", "0,1,0,0,10,10,1,1,1", None, &[]).is_err());
        let typo = load("txt", "1,1,0,0,10,10,1,1,1", None, &[("persn", "human")]).unwrap_err();
        assert!(typo.to_string().contains("persn"), "{typo}");
    }

    #[test]
    fn track_ids_are_read_if_the_labels_have_them() {
        let ids = |l: &Labels| {
            l.frames[&0]
                .boxes
                .iter()
                .map(|b| b.track_id)
                .collect::<Vec<_>>()
        };
        let mot = load("txt", "1,7,0,0,9,9,1,1,1\n1,-1,0,0,9,9,1,1,1", None, &[]).unwrap();
        assert_eq!(ids(&mot), [Some(7), None]);
        for key in ["track_id", "instance_id"] {
            let box_with = |id: &str| {
                format!(r#"{{"image_id": 1, "category_id": 1, "bbox": [0,0,9,9], "{key}": {id}}}"#)
            };
            let boxes = ["5", "\"a\"", "5", "null"].map(box_with).join(",");
            let text = format!(
                r#"{{"images": [{{"id": 1, "frame_id": 0}}], "categories": [{{"id": 1, "name": "x"}}], "annotations": [{boxes}]}}"#
            );
            assert_eq!(
                ids(&load("json", &text, None, &[]).unwrap()),
                [Some(0), Some(1), Some(0), None]
            );
        }
    }

    const COCO: &str = r#"{
        "images": [{"id": 7, "file_name": "a.jpg", "frame_id": 2, "width": 200, "height": 100},
                   {"id": 8, "file_name": "b.jpg", "frame_id": 3, "width": 200, "height": 100}],
        "categories": [{"id": 1, "name": "person"}, {"id": 5, "name": "dog"}],
        "annotations": [{"image_id": 7, "category_id": 1, "bbox": [10, 20, 30, 40]},
                        {"image_id": 7, "category_id": 5, "bbox": [0, 0, 9, 9], "iscrowd": 1},
                        {"image_id": 7, "category_id": 5, "bbox": [50, 10, 10, 10], "ignore": 1},
                        {"image_id": 7, "category_id": 1, "bbox": [70, 10, 10, 10], "ignore": true}]}"#;

    #[test]
    fn coco_labels() {
        let l = load("json", COCO, None, &[]).unwrap();
        assert_eq!(classes(&l), ["dog", "person"]);
        assert_eq!(l.frames.keys().copied().collect::<Vec<_>>(), [2, 3]);
        assert_eq!(l.frames[&2].size, Some((200.0, 100.0)));
        assert_eq!(
            l.frames[&2].boxes,
            [
                label("person", [10.0, 20.0, 40.0, 60.0], Ignore::No),
                label("dog", [0.0, 0.0, 9.0, 9.0], Ignore::Crowd),
                label("dog", [50.0, 10.0, 60.0, 20.0], Ignore::Object),
                label("person", [70.0, 10.0, 80.0, 20.0], Ignore::Object),
            ]
        );
        assert!(l.frames[&3].boxes.is_empty());
    }

    #[test]
    fn coco_frame_numbers_from_file_names_need_a_start() {
        let text = COCO
            .replace(r#""frame_id": 2, "#, "")
            .replace(r#""frame_id": 3, "#, "");
        let text = text
            .replace("a.jpg", "v2/img_0001.jpg")
            .replace("b.jpg", "v2/img_0002.jpg");
        assert!(load_err("json", &text).contains("--labels-start"));
        let l = load("json", &text, Some(1), &[]).unwrap();
        assert_eq!(l.frames.keys().copied().collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn broken_labels_are_errors() {
        assert!(load_err("txt", "1,1,0,0,10,10,1,1,1\n2,1,0,zero,10,10,1,1,1").contains("line 2"));
        assert!(load_err("txt", "1,1,0").contains("line 1"));
        assert!(load_err("txt", "\n").contains("no labels"));
        assert!(
            load_err(
                "json",
                r#"{"images": [], "categories": [], "annotations": []}"#
            )
            .contains("no labels")
        );
        assert!(
            load_err(
                "json",
                &COCO.replace(
                    r#""image_id": 7, "category_id": 1"#,
                    r#""image_id": 9, "category_id": 1"#
                )
            )
            .contains('9')
        );
        assert!(
            load_err(
                "json",
                &COCO.replace(r#""frame_id": 3"#, r#""frame_id": 2"#)
            )
            .contains("more than one")
        );
    }

    const A: [f32; 4] = [0.0, 0.0, 10.0, 10.0];
    const B: [f32; 4] = [50.0, 0.0, 60.0, 10.0];

    fn labels(boxes: &[LabelBox]) -> Labels {
        Labels {
            classes: boxes
                .iter()
                .filter(|b| b.ignore == Ignore::No)
                .map(|b| b.class_name.clone())
                .collect(),
            frames: BTreeMap::from([(
                0,
                LabelFrame {
                    size: None,
                    boxes: boxes.to_vec(),
                },
            )]),
        }
    }

    fn dets(boxes: &[(&str, [f32; 4])]) -> BTreeMap<i64, FrameDetections> {
        let boxes = boxes
            .iter()
            .map(|(name, xyxy)| DetectedBox {
                class_name: name.to_string(),
                xyxy: *xyxy,
                track_id: None,
                score: 1.0,
            })
            .collect();
        BTreeMap::from([(
            0,
            FrameDetections {
                stream_ts_ms: 0.0,
                boxes,
            },
        )])
    }

    #[test]
    fn recall_and_precision() {
        let l = labels(&[
            label("person", A, Ignore::No),
            label("person", B, Ignore::No),
            label("car", A, Ignore::No),
        ]);
        let far = [200.0, 0.0, 210.0, 10.0];
        // Finds one of two people, invents another, and misses the car. Dogs aren't labeled.
        let a = l.score(&dets(&[("person", A), ("person", far), ("dog", far)]), None);
        assert_eq!((a.recall, a.precision), (Some(1.0 / 3.0), Some(0.5)));
        let person = a.classes.iter().find(|c| c.class_name == "person").unwrap();
        assert_eq!(
            (person.labeled, person.recall, person.precision),
            (2, Some(0.5), Some(0.5))
        );
        let car = a.classes.iter().find(|c| c.class_name == "car").unwrap();
        assert_eq!(
            (car.labeled, car.recall, car.precision),
            (1, Some(0.0), None)
        );
        assert_eq!(a.matches.worst_frames[0].missed, ["person", "car"]);
        assert_eq!(a.matches.worst_frames[0].extra, ["person"]);
    }

    #[test]
    fn ignored_objects_count_neither_way() {
        let l = labels(&[
            label("person", A, Ignore::No),
            label("person", B, Ignore::Object),
        ]);
        // Finding or missing the ignored one makes no difference.
        for found in [&[("person", A), ("person", B)][..], &[("person", A)][..]] {
            let a = l.score(&dets(found), None);
            assert_eq!((a.recall, a.precision), (Some(1.0), Some(1.0)));
        }
        // An ignored box can't excuse a second detection of a real one being missed.
        let a = l.score(&dets(&[("person", B)]), None);
        assert_eq!((a.recall, a.precision), (Some(0.0), None));
    }

    #[test]
    fn detections_inside_a_crowd_are_ignored() {
        let l = labels(&[
            label("person", B, Ignore::No),
            label("person", [0.0, 0.0, 40.0, 40.0], Ignore::Crowd),
        ]);
        let a = l.score(&dets(&[("person", A), ("person", B)]), None);
        assert_eq!((a.recall, a.precision), (Some(1.0), Some(1.0)));
    }

    #[test]
    fn a_crowd_only_excuses_its_own_class() {
        let mut l = labels(&[
            label("person", B, Ignore::No),
            label("car", [0.0, 0.0, 40.0, 40.0], Ignore::Crowd),
        ]);
        l.classes.insert("car".to_string());
        let a = l.score(&dets(&[("person", A), ("person", B), ("car", A)]), None);
        assert_eq!((a.recall, a.precision), (Some(1.0), Some(0.5)));
    }

    #[test]
    fn labels_are_scaled_to_the_frames_the_model_saw() {
        let sizes = FrameSizes {
            source: (100.0, 100.0),
            frame: (50.0, 25.0),
        };
        let half = [25.0, 0.0, 30.0, 2.5];
        let mut l = labels(&[label("person", B, Ignore::No)]);
        assert_eq!(
            l.score(&dets(&[("person", half)]), Some(sizes)).recall,
            Some(1.0)
        );
        // Labels made on images of another size scale from that size instead.
        l.frames.get_mut(&0).unwrap().size = Some((200.0, 100.0));
        let quarter = [12.5, 0.0, 15.0, 2.5];
        assert_eq!(
            l.score(&dets(&[("person", quarter)]), Some(sizes)).recall,
            Some(1.0)
        );
    }

    #[test]
    fn average_precision_uses_scores_and_ignores_what_the_labels_ignore() {
        let l = labels(&[
            label("person", A, Ignore::No),
            label("car", B, Ignore::Object),
            label("person", [100.0, 0.0, 140.0, 40.0], Ignore::Crowd),
        ]);
        let in_crowd = [110.0, 10.0, 120.0, 20.0];
        let far = [200.0, 0.0, 210.0, 10.0];
        let run = |scores: [f32; 4]| {
            let mut d = dets(&[
                ("person", B),
                ("person", in_crowd),
                ("person", A),
                ("person", far),
            ]);
            for (b, score) in d.get_mut(&0).unwrap().boxes.iter_mut().zip(scores) {
                b.score = score;
            }
            l.score(&d, None)
        };
        let a = run([0.9, 0.8, 0.7, 0.1]);
        assert_eq!(a.average_precision.unwrap().map50, 1.0);
        assert_eq!(a.classes[0].average_precision.unwrap().ap50, 1.0);
        assert_eq!(
            run([0.9, 0.8, 0.1, 0.7]).average_precision.unwrap().map50,
            0.5
        );
        // Recall and precision can't tell those two apart, and equal scores rank nothing.
        assert!(run([1.0; 4]).average_precision.is_none());
    }

    #[test]
    fn only_frames_with_labels_and_detections_are_scored() {
        let l = labels(&[label("person", A, Ignore::No)]);
        let mut d = dets(&[("person", A)]);
        d.insert(
            1,
            FrameDetections {
                stream_ts_ms: 0.0,
                boxes: dets(&[("person", B)])[&0].boxes.clone(),
            },
        );
        let a = l.score(&d, None);
        assert_eq!((a.matches.frames_compared, a.precision), (1, Some(1.0)));
    }
}
