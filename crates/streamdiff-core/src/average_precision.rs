//! Average precision, the way COCO's own evaluation defines it.

use crate::tracker::box_iou;
use serde::Serialize;
use std::collections::BTreeMap;

/// COCO only looks at this many detections of each class in a frame, most confident first.
const MAX_DETECTIONS: usize = 100;

/// Averages over the classes that have labeled objects.
#[derive(Debug, Clone, Serialize)]
pub struct AveragePrecision {
    /// Boxes match at IoU 0.5 or more.
    pub map50: f64,
    /// Averaged over IoU limits from 0.5 to 0.95, so it also rewards boxes that fit closely.
    pub map50_95: f64,
    /// The run's lowest confidence score. Detections below its threshold were never saved, and
    /// average precision can't count them.
    pub lowest_score: Option<f64>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ClassAp {
    pub ap50: f64,
    pub ap50_95: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ObjectKind {
    Object,
    /// A detection matched to this counts neither way.
    Ignored,
    /// Like `Ignored`, but it can match any number of detections that lie inside it.
    Crowd,
}

/// One class in one frame.
#[derive(Debug, Clone, Default)]
pub(crate) struct ApFrame {
    pub objects: Vec<([f32; 4], ObjectKind)>,
    /// Boxes and confidence scores.
    pub detections: Vec<([f32; 4], f32)>,
}

/// `None` if there's nothing labeled, or all the scores are the same, which leaves nothing to rank
/// detections by. That usually means a custom model doesn't report scores.
pub(crate) fn average_precision(
    classes: &BTreeMap<String, Vec<ApFrame>>,
) -> Option<(AveragePrecision, BTreeMap<String, ClassAp>)> {
    let scores: Vec<f32> = classes
        .values()
        .flatten()
        .flat_map(|f| f.detections.iter().map(|d| d.1))
        .collect();
    if scores.len() > 1 && scores.iter().all(|s| *s == scores[0]) {
        return None;
    }
    let by_class: BTreeMap<String, ClassAp> = classes
        .iter()
        .filter_map(|(name, frames)| Some((name.clone(), class_ap(frames)?)))
        .collect();
    if by_class.is_empty() {
        return None;
    }
    let mean = |value: fn(&ClassAp) -> f64| {
        by_class.values().map(value).sum::<f64>() / by_class.len() as f64
    };
    let overall = AveragePrecision {
        map50: mean(|c| c.ap50),
        map50_95: mean(|c| c.ap50_95),
        lowest_score: scores.iter().copied().reduce(f32::min).map(f64::from),
    };
    Some((overall, by_class))
}

/// `None` if no object of this class is labeled.
fn class_ap(frames: &[ApFrame]) -> Option<ClassAp> {
    let labeled = frames
        .iter()
        .flat_map(|f| &f.objects)
        .filter(|(_, kind)| *kind == ObjectKind::Object)
        .count();
    if labeled == 0 {
        return None;
    }
    let frames: Vec<Overlaps> = frames.iter().map(Overlaps::new).collect();
    let limits: Vec<f64> = (0..10)
        .map(|i| {
            let min_iou = 0.5 + 0.05 * i as f32;
            // Whether each detection that counts is right.
            let mut ranked: Vec<(f32, bool)> =
                frames.iter().flat_map(|f| f.match_at(min_iou)).collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            area_under_curve(&ranked, labeled)
        })
        .collect();
    Some(ClassAp {
        ap50: limits[0],
        ap50_95: limits.iter().sum::<f64>() / limits.len() as f64,
    })
}

struct Overlaps {
    /// Objects that count come first.
    kinds: Vec<ObjectKind>,
    /// Score and overlap with each object, most confident first.
    detections: Vec<(f32, Vec<f32>)>,
}

impl Overlaps {
    fn new(frame: &ApFrame) -> Self {
        let mut objects = frame.objects.clone();
        objects.sort_by_key(|(_, kind)| *kind != ObjectKind::Object);
        let mut detections = frame.detections.clone();
        detections.sort_by(|a, b| b.1.total_cmp(&a.1));
        detections.truncate(MAX_DETECTIONS);
        Self {
            kinds: objects.iter().map(|(_, kind)| *kind).collect(),
            detections: detections
                .into_iter()
                .map(|(xyxy, score)| {
                    let overlap = |(object, kind): &([f32; 4], ObjectKind)| match kind {
                        ObjectKind::Crowd => share_inside(xyxy, *object),
                        _ => box_iou(xyxy, *object),
                    };
                    (score, objects.iter().map(overlap).collect())
                })
                .collect(),
        }
    }

    /// Gives each detection the free object it overlaps most, preferring ones that count.
    fn match_at(&self, min_iou: f32) -> Vec<(f32, bool)> {
        let mut taken = vec![false; self.kinds.len()];
        let mut out = Vec::new();
        for (score, overlaps) in &self.detections {
            let mut best: Option<usize> = None;
            for (i, &iou) in overlaps.iter().enumerate() {
                let kind = self.kinds[i];
                if taken[i] && kind != ObjectKind::Crowd {
                    continue;
                }
                if kind != ObjectKind::Object
                    && best.is_some_and(|b| self.kinds[b] == ObjectKind::Object)
                {
                    break;
                }
                if iou >= best.map_or(min_iou, |b| overlaps[b]) {
                    best = Some(i);
                }
            }
            if let Some(i) = best {
                taken[i] = true;
            }
            if best.is_none_or(|i| self.kinds[i] == ObjectKind::Object) {
                out.push((*score, best.is_some()));
            }
        }
        out
    }
}

/// Averages the best precision available at 101 evenly spaced levels of recall.
fn area_under_curve(ranked: &[(f32, bool)], labeled: usize) -> f64 {
    let mut found = 0usize;
    let mut curve: Vec<(usize, f64)> = ranked
        .iter()
        .enumerate()
        .map(|(i, (_, right))| {
            found += *right as usize;
            (found, found as f64 / (i + 1) as f64)
        })
        .collect();
    let mut best = 0.0_f64;
    for (_, precision) in curve.iter_mut().rev() {
        best = best.max(*precision);
        *precision = best;
    }
    let mut at = 0;
    let mut sum = 0.0;
    for level in 0..=100 {
        while at < curve.len() && curve[at].0 * 100 < level * labeled {
            at += 1;
        }
        sum += curve.get(at).map_or(0.0, |(_, precision)| *precision);
    }
    sum / 101.0
}

/// Share of `inner`'s area that lies inside `outer`.
pub(crate) fn share_inside(inner: [f32; 4], outer: [f32; 4]) -> f32 {
    let w = (inner[2].min(outer[2]) - inner[0].max(outer[0])).max(0.0);
    let h = (inner[3].min(outer[3]) - inner[1].max(outer[1])).max(0.0);
    let area = (inner[2] - inner[0]) * (inner[3] - inner[1]);
    if area > 0.0 { w * h / area } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: [f32; 4] = [0.0, 0.0, 10.0, 10.0];
    const B: [f32; 4] = [50.0, 0.0, 60.0, 10.0];
    const FAR: [f32; 4] = [200.0, 0.0, 210.0, 10.0];

    fn frame(objects: &[([f32; 4], ObjectKind)], detections: &[([f32; 4], f32)]) -> ApFrame {
        ApFrame {
            objects: objects.to_vec(),
            detections: detections.to_vec(),
        }
    }

    fn objects(boxes: &[[f32; 4]]) -> Vec<([f32; 4], ObjectKind)> {
        boxes.iter().map(|b| (*b, ObjectKind::Object)).collect()
    }

    fn ap50(objects: &[([f32; 4], ObjectKind)], detections: &[([f32; 4], f32)]) -> f64 {
        class_ap(&[frame(objects, detections)]).unwrap().ap50
    }

    #[test]
    fn a_perfect_detector_scores_exactly_one() {
        let ap = class_ap(&vec![frame(&objects(&[A, B]), &[(A, 0.9), (B, 0.3)]); 7]).unwrap();
        assert_eq!((ap.ap50, ap.ap50_95), (1.0, 1.0));
    }

    #[test]
    fn mistakes_cost_less_when_the_model_is_less_sure_of_them() {
        let ab = objects(&[A, B]);
        // Below every right answer, a wrong one costs nothing.
        assert_eq!(ap50(&ab, &[(A, 0.9), (B, 0.8), (FAR, 0.1)]), 1.0);
        // Above them all, precision never gets past 2 of 3.
        assert!((ap50(&ab, &[(A, 0.8), (B, 0.7), (FAR, 0.9)]) - 2.0 / 3.0).abs() < 1e-12);
        // Between them: precision is 1 up to half the objects (51 levels), then 2 of 3 (50 levels).
        let between = ap50(&ab, &[(A, 0.9), (B, 0.7), (FAR, 0.8)]);
        assert!((between - (51.0 + 50.0 * 2.0 / 3.0) / 101.0).abs() < 1e-12);
    }

    #[test]
    fn missed_objects_and_repeated_detections_lower_it() {
        assert!((ap50(&objects(&[A, B]), &[(A, 0.9)]) - 51.0 / 101.0).abs() < 1e-12);
        assert_eq!(ap50(&objects(&[A]), &[]), 0.0);
        // The second detection of A is wrong, and ranks above B.
        let twice = ap50(&objects(&[A, B]), &[(A, 0.9), (A, 0.8), (B, 0.7)]);
        assert!((twice - (51.0 + 50.0 * 2.0 / 3.0) / 101.0).abs() < 1e-12);
    }

    #[test]
    fn loose_boxes_only_count_at_low_limits() {
        // IoU 0.77 passes six of the ten limits.
        let ap = class_ap(&[frame(&objects(&[A]), &[([0.0, 0.0, 10.0, 7.7], 0.9)])]).unwrap();
        assert_eq!(ap.ap50, 1.0);
        assert!((ap.ap50_95 - 0.6).abs() < 1e-12, "{}", ap.ap50_95);
    }

    #[test]
    fn ignored_objects_and_crowds_count_neither_way() {
        let crowd = [0.0, 0.0, 40.0, 40.0];
        let (a, b) = ([5.0, 5.0, 15.0, 15.0], [20.0, 20.0, 30.0, 30.0]);
        let with = |kind| [(B, ObjectKind::Object), (crowd, kind)];
        assert_eq!(
            ap50(&with(ObjectKind::Crowd), &[(a, 0.9), (b, 0.8), (B, 0.7)]),
            1.0
        );
        // An ignored object excuses one detection, not two.
        let ignored = [(B, ObjectKind::Object), (A, ObjectKind::Ignored)];
        assert_eq!(ap50(&ignored, &[(A, 0.9), (B, 0.7)]), 1.0);
        assert_eq!(ap50(&ignored, &[(A, 0.9), (A, 0.8), (B, 0.7)]), 0.5);
        // A real object is matched first, even if an ignored one fits better.
        let near = [0.0, 0.0, 10.0, 9.0];
        let both = [(near, ObjectKind::Object), (A, ObjectKind::Ignored)];
        assert_eq!(ap50(&both, &[(A, 0.9)]), 1.0);
        assert!(class_ap(&[frame(&[(A, ObjectKind::Ignored)], &[(A, 0.9)])]).is_none());
    }

    #[test]
    fn only_the_most_confident_detections_in_a_frame_count() {
        let mut dets = vec![(FAR, 0.9); MAX_DETECTIONS - 1];
        dets.push((A, 0.5));
        assert!(ap50(&objects(&[A]), &dets) > 0.0);
        dets.push((FAR, 0.9));
        assert_eq!(ap50(&objects(&[A]), &dets), 0.0);
    }

    #[test]
    fn classes_count_equally_and_scores_must_differ() {
        let class = |dets: &[([f32; 4], f32)]| vec![frame(&objects(&[A]), dets)];
        let of = |list: &[(&str, Vec<ApFrame>)]| {
            average_precision(
                &list
                    .iter()
                    .map(|(n, f)| (n.to_string(), f.clone()))
                    .collect(),
            )
        };
        let unlabeled = vec![frame(&[], &[(A, 0.2)])];
        let (all, by_class) = of(&[
            ("cat", class(&[(A, 0.9)])),
            ("dog", class(&[])),
            ("owl", unlabeled.clone()),
        ])
        .unwrap();
        assert_eq!((all.map50, by_class.len()), (0.5, 2));
        assert!((all.lowest_score.unwrap() - 0.2).abs() < 1e-6);
        assert!(of(&[("owl", unlabeled)]).is_none());
        assert!(of(&[("cat", class(&[(A, 1.0), (FAR, 1.0)]))]).is_none());
        // One detection can't be told apart from a model without scores, and is ranked either way.
        assert!(of(&[("cat", class(&[(A, 1.0)]))]).is_some());
    }
}
