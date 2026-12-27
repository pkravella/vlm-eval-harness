//! Frame-by-frame comparison of the objects two runs detected.

use crate::tracker::{best_pairs, box_iou};
use serde::Serialize;
use std::collections::BTreeMap;

pub(crate) const MATCH_IOU: f32 = 0.5;
const MAX_WORST_FRAMES: usize = 10;

#[derive(Debug, Clone, PartialEq)]
pub struct DetectedBox {
    pub class_name: String,
    pub xyxy: [f32; 4],
    /// Only used to score tracking.
    pub track_id: Option<i64>,
    /// Confidence. Only used for average precision.
    pub score: f32,
}

/// Detections of one frame that a run actually processed; empty when it found nothing.
#[derive(Debug, Clone, Default)]
pub struct FrameDetections {
    pub stream_ts_ms: f64,
    pub boxes: Vec<DetectedBox>,
}

/// How the candidate's objects line up with the baseline's.
#[derive(Debug, Clone, Default, Serialize)]
pub struct DetectionAgreement {
    /// Frames both runs processed. Other frames are left out of every count here.
    pub frames_compared: u64,
    /// Of all distinct objects either run found, the share both found. `None` if neither found any.
    pub agreement: Option<f64>,
    pub matched: u64,
    /// Found by the baseline only.
    pub missed: u64,
    /// Found by the candidate only.
    pub extra: u64,
    /// Mean box overlap of matched objects.
    pub mean_iou: Option<f64>,
    pub classes: Vec<ClassAgreement>,
    /// Frames with the most missed and extra objects, worst first.
    pub worst_frames: Vec<FrameDisagreement>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClassAgreement {
    pub class_name: String,
    pub agreement: f64,
    pub matched: u64,
    pub missed: u64,
    pub extra: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FrameDisagreement {
    pub frame_idx: i64,
    pub stream_ts_ms: f64,
    pub matched: u64,
    pub missed: Vec<String>,
    pub extra: Vec<String>,
}

/// Matches objects of the same class name whose boxes overlap by at least `MATCH_IOU`.
///
/// Names rather than class ids, because two models can number the same classes differently.
pub fn compare_detections(
    baseline: &BTreeMap<i64, FrameDetections>,
    candidate: &BTreeMap<i64, FrameDetections>,
) -> DetectionAgreement {
    let mut out = DetectionAgreement::default();
    let mut iou_sum = 0.0_f64;
    let mut classes: BTreeMap<&str, Counts> = BTreeMap::new();

    for (&frame_idx, base) in baseline {
        let Some(cand) = candidate.get(&frame_idx) else {
            continue;
        };
        out.frames_compared += 1;

        let pairs = match_boxes(&base.boxes, &cand.boxes);

        let mut base_matched = vec![false; base.boxes.len()];
        let mut cand_matched = vec![false; cand.boxes.len()];
        for &(iou, bi, ci) in &pairs {
            base_matched[bi] = true;
            cand_matched[ci] = true;
            iou_sum += iou as f64;
            classes
                .entry(&base.boxes[bi].class_name)
                .or_default()
                .matched += 1;
        }
        let missed = unmatched_classes(&base.boxes, &base_matched);
        let extra = unmatched_classes(&cand.boxes, &cand_matched);
        for name in &missed {
            classes.entry(name).or_default().missed += 1;
        }
        for name in &extra {
            classes.entry(name).or_default().extra += 1;
        }

        out.matched += pairs.len() as u64;
        out.missed += missed.len() as u64;
        out.extra += extra.len() as u64;
        if !missed.is_empty() || !extra.is_empty() {
            out.worst_frames.push(FrameDisagreement {
                frame_idx,
                stream_ts_ms: base.stream_ts_ms,
                matched: pairs.len() as u64,
                missed: missed.into_iter().map(str::to_string).collect(),
                extra: extra.into_iter().map(str::to_string).collect(),
            });
        }
    }

    let total = Counts {
        matched: out.matched,
        missed: out.missed,
        extra: out.extra,
    };
    out.agreement = total.agreement();
    out.mean_iou = (out.matched > 0).then_some(iou_sum / out.matched as f64);
    out.classes = classes
        .into_iter()
        .filter_map(|(name, c)| {
            Some(ClassAgreement {
                class_name: name.to_string(),
                agreement: c.agreement()?,
                matched: c.matched,
                missed: c.missed,
                extra: c.extra,
            })
        })
        .collect();
    // Stable sort, so equally bad frames stay in time order.
    out.worst_frames
        .sort_by_key(|f| std::cmp::Reverse(f.missed.len() + f.extra.len()));
    out.worst_frames.truncate(MAX_WORST_FRAMES);
    out
}

/// Pairs up boxes of the same class as `(iou, index in a, index in b)`.
pub(crate) fn match_boxes(a: &[DetectedBox], b: &[DetectedBox]) -> Vec<(f32, usize, usize)> {
    let mut pairs = Vec::new();
    for (ai, x) in a.iter().enumerate() {
        for (bi, y) in b.iter().enumerate() {
            let iou = box_iou(x.xyxy, y.xyxy);
            if x.class_name == y.class_name && iou >= MATCH_IOU {
                pairs.push((iou, ai, bi));
            }
        }
    }
    best_pairs(pairs, a.len(), b.len())
}

#[derive(Default)]
struct Counts {
    matched: u64,
    missed: u64,
    extra: u64,
}

impl Counts {
    fn agreement(&self) -> Option<f64> {
        let total = self.matched + self.missed + self.extra;
        (total > 0).then_some(self.matched as f64 / total as f64)
    }
}

fn unmatched_classes<'a>(boxes: &'a [DetectedBox], matched: &[bool]) -> Vec<&'a str> {
    boxes
        .iter()
        .zip(matched)
        .filter(|(_, matched)| !**matched)
        .map(|(b, _)| b.class_name.as_str())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEFT: [f32; 4] = [0.0, 0.0, 10.0, 10.0];
    const RIGHT: [f32; 4] = [100.0, 0.0, 110.0, 10.0];

    type TestFrame<'a> = (i64, &'a [(&'a str, [f32; 4])]);

    fn run(frames: &[TestFrame<'_>]) -> BTreeMap<i64, FrameDetections> {
        frames
            .iter()
            .map(|(idx, boxes)| {
                let boxes = boxes
                    .iter()
                    .map(|(class_name, xyxy)| DetectedBox {
                        class_name: class_name.to_string(),
                        xyxy: *xyxy,
                        track_id: None,
                        score: 1.0,
                    })
                    .collect();
                let stream_ts_ms = *idx as f64 * 100.0;
                (
                    *idx,
                    FrameDetections {
                        stream_ts_ms,
                        boxes,
                    },
                )
            })
            .collect()
    }

    fn counts(d: &DetectionAgreement) -> (u64, u64, u64) {
        (d.matched, d.missed, d.extra)
    }

    #[test]
    fn same_objects_agree_fully() {
        let a = run(&[(0, &[("person", LEFT), ("car", RIGHT)])]);
        let d = compare_detections(&a, &a);
        assert_eq!(counts(&d), (2, 0, 0));
        assert_eq!(d.agreement, Some(1.0));
        assert_eq!(d.mean_iou, Some(1.0));
        assert!(d.worst_frames.is_empty());
    }

    #[test]
    fn different_class_in_the_same_place_is_a_disagreement() {
        let d = compare_detections(
            &run(&[(3, &[("person", LEFT)])]),
            &run(&[(3, &[("chair", LEFT)])]),
        );
        assert_eq!(counts(&d), (0, 1, 1));
        assert_eq!(d.agreement, Some(0.0));
        assert_eq!(d.worst_frames[0].frame_idx, 3);
        assert_eq!(d.worst_frames[0].missed, ["person"]);
        assert_eq!(d.worst_frames[0].extra, ["chair"]);
    }

    #[test]
    fn same_class_in_a_different_place_is_a_disagreement() {
        let d = compare_detections(
            &run(&[(0, &[("person", LEFT)])]),
            &run(&[(0, &[("person", RIGHT)])]),
        );
        assert_eq!(counts(&d), (0, 1, 1));
    }

    #[test]
    fn each_object_matches_once_and_prefers_the_closest_box() {
        // Both candidate boxes overlap the baseline box enough; only the exact one may match.
        let d = compare_detections(
            &run(&[(0, &[("person", LEFT)])]),
            &run(&[(0, &[("person", [1.0, 0.0, 11.0, 10.0]), ("person", LEFT)])]),
        );
        assert_eq!(counts(&d), (1, 0, 1));
        assert_eq!(d.mean_iou, Some(1.0));
    }

    #[test]
    fn frames_only_one_run_processed_are_left_out() {
        let d = compare_detections(
            &run(&[(0, &[("person", LEFT)]), (1, &[("person", LEFT)])]),
            &run(&[(0, &[("person", LEFT)]), (2, &[("person", LEFT)])]),
        );
        assert_eq!(d.frames_compared, 1);
        assert_eq!(counts(&d), (1, 0, 0));
    }

    #[test]
    fn a_frame_where_one_run_found_nothing_still_counts() {
        let d = compare_detections(&run(&[(0, &[("person", LEFT)])]), &run(&[(0, &[])]));
        assert_eq!(counts(&d), (0, 1, 0));
        assert_eq!(d.agreement, Some(0.0));
    }

    #[test]
    fn no_objects_in_either_run_gives_no_agreement_score() {
        let d = compare_detections(&run(&[(0, &[])]), &run(&[(0, &[])]));
        assert_eq!(d.frames_compared, 1);
        assert_eq!(d.agreement, None);
    }

    #[test]
    fn breaks_agreement_down_by_class_and_ranks_the_worst_frame_first() {
        let d = compare_detections(
            &run(&[
                (0, &[("person", LEFT), ("car", RIGHT)]),
                (1, &[("person", LEFT), ("car", RIGHT)]),
            ]),
            &run(&[(0, &[("person", LEFT)]), (1, &[])]),
        );
        assert_eq!(d.agreement, Some(0.25));
        let by_class: Vec<_> = d
            .classes
            .iter()
            .map(|c| (c.class_name.as_str(), c.agreement))
            .collect();
        assert_eq!(by_class, [("car", 0.0), ("person", 0.5)]);
        let frames: Vec<_> = d.worst_frames.iter().map(|f| f.frame_idx).collect();
        assert_eq!(frames, [1, 0]);
    }
}
