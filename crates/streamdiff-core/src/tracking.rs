//! Scores track IDs against labeled tracks, using the MOTChallenge definitions.

use crate::detection_diff::{DetectedBox, FrameDetections, MATCH_IOU};
use crate::tracker::box_iou;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

const MAX_LISTED_SWITCHES: usize = 10;

#[derive(Debug, Clone, Serialize)]
pub struct TrackAccuracy {
    /// How consistently each object keeps one ID, from 0 to 1. Each labeled track is paired with
    /// at most one of the run's, over the whole video. Missed and wrong boxes lower it too.
    pub idf1: f64,
    /// How often a labeled object's ID changed.
    pub id_switches: u64,
    pub labeled_tracks: u64,
    pub tracks: u64,
    /// The first few switches.
    pub switches: Vec<IdSwitch>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct IdSwitch {
    pub frame_idx: i64,
    pub stream_ts_ms: f64,
    pub class_name: String,
    pub from: i64,
    pub to: i64,
}

/// `None` if the run has no track IDs, the labels don't give each object in a frame its own, or the
/// run gives several the same one.
/// Both maps must cover the same frames. Detections without a track ID are left out.
pub(crate) fn score_tracks(
    truth: &BTreeMap<i64, FrameDetections>,
    found: &BTreeMap<i64, FrameDetections>,
) -> Option<TrackAccuracy> {
    for frame in truth.values() {
        let mut ids = BTreeSet::new();
        if !frame
            .boxes
            .iter()
            .all(|b| b.track_id.is_some() && ids.insert((&b.class_name, b.track_id)))
        {
            return None;
        }
    }
    // Newly recorded runs can't have these, but older files might.
    for frame in found.values() {
        let mut ids = BTreeSet::new();
        if !frame
            .boxes
            .iter()
            .filter(|b| b.track_id.is_some())
            .all(|b| ids.insert((&b.class_name, b.track_id)))
        {
            return None;
        }
    }
    let classes: BTreeSet<&str> = truth
        .values()
        .chain(found.values())
        .flat_map(|f| {
            f.boxes
                .iter()
                .filter(|b| b.track_id.is_some())
                .map(|b| b.class_name.as_str())
        })
        .collect();

    let (mut truth_boxes, mut found_boxes, mut id_matches) = (0u64, 0u64, 0u64);
    let mut out = TrackAccuracy {
        idf1: 0.0,
        id_switches: 0,
        labeled_tracks: 0,
        tracks: 0,
        switches: Vec::new(),
    };
    for class_name in classes {
        let mut truth_ids = BTreeSet::new();
        let mut found_ids = BTreeSet::new();
        // Frames where a labeled track and one of the run's overlap.
        let mut overlaps: BTreeMap<(i64, i64), f64> = BTreeMap::new();
        // The latest ID matched to each labeled track, and those matched in the frame before.
        let mut last: BTreeMap<i64, i64> = BTreeMap::new();
        let mut previous: BTreeMap<i64, i64> = BTreeMap::new();

        for (frame_idx, truth_frame) in truth {
            let objects = tracked(&truth_frame.boxes, class_name);
            let boxes = found
                .get(frame_idx)
                .map(|f| tracked(&f.boxes, class_name))
                .unwrap_or_default();
            truth_boxes += objects.len() as u64;
            found_boxes += boxes.len() as u64;
            truth_ids.extend(objects.iter().map(|(id, _)| *id));
            found_ids.extend(boxes.iter().map(|(id, _)| *id));
            if objects.is_empty() || boxes.is_empty() {
                continue;
            }

            let mut scores: BTreeMap<(i64, i64), f64> = BTreeMap::new();
            for &(object, a) in &objects {
                for &(track, b) in &boxes {
                    let iou = box_iou(a, b);
                    if iou >= MATCH_IOU {
                        // Keeping the ID from the frame before beats any better overlap.
                        let kept = if previous.get(&object) == Some(&track) {
                            1000.0
                        } else {
                            0.0
                        };
                        scores.insert((object, track), kept + iou as f64);
                    }
                }
            }
            for pair in scores.keys() {
                *overlaps.entry(*pair).or_default() += 1.0;
            }
            previous = best_assignment(&scores).into_iter().collect();
            for (&object, &to) in &previous {
                if let Some(from) = last.insert(object, to).filter(|from| *from != to) {
                    out.id_switches += 1;
                    out.switches.push(IdSwitch {
                        frame_idx: *frame_idx,
                        stream_ts_ms: truth_frame.stream_ts_ms,
                        class_name: class_name.to_string(),
                        from,
                        to,
                    });
                }
            }
        }

        id_matches += best_assignment(&overlaps)
            .iter()
            .map(|pair| overlaps[pair] as u64)
            .sum::<u64>();
        out.labeled_tracks += truth_ids.len() as u64;
        out.tracks += found_ids.len() as u64;
    }
    if found_boxes == 0 {
        return None;
    }
    out.idf1 = 2.0 * id_matches as f64 / (truth_boxes + found_boxes) as f64;
    out.switches.sort_by_key(|s| s.frame_idx);
    out.switches.truncate(MAX_LISTED_SWITCHES);
    Some(out)
}

/// IDs and boxes of one class, leaving out boxes that have no ID.
fn tracked(boxes: &[DetectedBox], class_name: &str) -> Vec<(i64, [f32; 4])> {
    boxes
        .iter()
        .filter(|b| b.class_name == class_name)
        .filter_map(|b| Some((b.track_id?, b.xyxy)))
        .collect()
}

/// Picks the pairs with the highest total score, using each ID at most once per side.
fn best_assignment(scores: &BTreeMap<(i64, i64), f64>) -> Vec<(i64, i64)> {
    // Most tracks only overlap a few others, so solving each connected group on its own is fast.
    let mut by_left: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut by_right: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for &(l, r) in scores.keys() {
        by_left.entry(l).or_default().push(r);
        by_right.entry(r).or_default().push(l);
    }
    let mut out = Vec::new();
    let mut done = BTreeSet::new();
    for &start in by_left.keys() {
        if !done.insert(start) {
            continue;
        }
        let (mut lefts, mut rights) = (vec![start], BTreeSet::new());
        let mut next = 0;
        while next < lefts.len() {
            for r in &by_left[&lefts[next]] {
                if rights.insert(*r) {
                    lefts.extend(by_right[r].iter().filter(|l| done.insert(**l)));
                }
            }
            next += 1;
        }
        let rights: Vec<i64> = rights.into_iter().collect();
        let score = |l: i64, r: i64| scores.get(&(l, r)).copied().unwrap_or(0.0);
        let pairs: Vec<(i64, i64)> = if lefts.len() <= rights.len() {
            hungarian(lefts.len(), rights.len(), |i, j| score(lefts[i], rights[j]))
                .into_iter()
                .map(|(i, j)| (lefts[i], rights[j]))
                .collect()
        } else {
            hungarian(rights.len(), lefts.len(), |i, j| score(lefts[j], rights[i]))
                .into_iter()
                .map(|(i, j)| (lefts[j], rights[i]))
                .collect()
        };
        out.extend(pairs.into_iter().filter(|pair| scores.contains_key(pair)));
    }
    out
}

/// Gives every row its own column so that the total score is as high as possible. Needs at least
/// as many columns as rows.
fn hungarian(rows: usize, cols: usize, score: impl Fn(usize, usize) -> f64) -> Vec<(usize, usize)> {
    // The usual O(rows² * cols) version with potentials. Row and column 0 are placeholders.
    let mut row_potential = vec![0.0; rows + 1];
    let mut col_potential = vec![0.0; cols + 1];
    let mut row_of = vec![0usize; cols + 1];
    for row in 1..=rows {
        row_of[0] = row;
        let mut col = 0;
        let mut slack = vec![f64::INFINITY; cols + 1];
        let mut came_from = vec![0usize; cols + 1];
        let mut used = vec![false; cols + 1];
        while row_of[col] != 0 {
            used[col] = true;
            let current = row_of[col];
            let (mut step, mut next) = (f64::INFINITY, 0);
            for c in (1..=cols).filter(|c| !used[*c]) {
                let cost = -score(current - 1, c - 1) - row_potential[current] - col_potential[c];
                if cost < slack[c] {
                    slack[c] = cost;
                    came_from[c] = col;
                }
                if slack[c] < step {
                    step = slack[c];
                    next = c;
                }
            }
            for c in 0..=cols {
                if used[c] {
                    row_potential[row_of[c]] += step;
                    col_potential[c] -= step;
                } else {
                    slack[c] -= step;
                }
            }
            col = next;
        }
        while col != 0 {
            row_of[col] = row_of[came_from[col]];
            col = came_from[col];
        }
    }
    (1..=cols)
        .filter(|c| row_of[*c] != 0)
        .map(|c| (row_of[c] - 1, c - 1))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One `(id, x)` per box in each frame. Boxes are 10 wide.
    fn frames(frames: &[&[(i64, f32)]]) -> BTreeMap<i64, FrameDetections> {
        frames
            .iter()
            .enumerate()
            .map(|(i, boxes)| {
                let boxes = boxes
                    .iter()
                    .map(|&(id, x)| DetectedBox {
                        class_name: "person".to_string(),
                        xyxy: [x, 0.0, x + 10.0, 10.0],
                        track_id: Some(id),
                        score: 1.0,
                    })
                    .collect();
                (
                    i as i64,
                    FrameDetections {
                        stream_ts_ms: i as f64 * 100.0,
                        boxes,
                    },
                )
            })
            .collect()
    }

    fn score(truth: &[&[(i64, f32)]], found: &[&[(i64, f32)]]) -> (f64, u64) {
        let s = score_tracks(&frames(truth), &frames(found)).unwrap();
        (s.idf1, s.id_switches)
    }

    const ONE: &[(i64, f32)] = &[(1, 0.0)];

    #[test]
    fn ids_only_have_to_be_consistent_not_equal() {
        let two: &[(i64, f32)] = &[(1, 0.0), (2, 50.0)];
        let renamed: &[(i64, f32)] = &[(9, 0.0), (7, 50.0)];
        assert_eq!(score(&[two; 4], &[renamed; 4]), (1.0, 0));
    }

    #[test]
    fn a_long_track_that_changes_id_is_caught() {
        // Ten frames each, which is too long for track_frag_rate to notice.
        let found: Vec<&[(i64, f32)]> = [[ONE; 10], [&[(2, 0.0)][..]; 10]].concat();
        assert_eq!(score(&[ONE; 20], &found), (0.5, 1));
        let s = score_tracks(&frames(&[ONE; 20]), &frames(&found)).unwrap();
        assert_eq!((s.labeled_tracks, s.tracks), (1, 2));
        let at = &s.switches[0];
        assert_eq!(
            (at.frame_idx, at.stream_ts_ms, at.from, at.to),
            (10, 1000.0, 1, 2)
        );
    }

    #[test]
    fn swapped_ids_are_two_switches() {
        let before: &[(i64, f32)] = &[(1, 0.0), (2, 50.0)];
        let after: &[(i64, f32)] = &[(2, 0.0), (1, 50.0)];
        assert_eq!(
            score(&[before; 4], &[before, before, before, after]),
            (0.75, 2)
        );
    }

    #[test]
    fn a_gap_is_a_switch_only_if_the_id_changes() {
        assert_eq!(score(&[ONE; 4], &[ONE, &[], &[], ONE]), (4.0 / 6.0, 0));
        assert_eq!(score(&[ONE; 4], &[ONE, &[], &[], &[(2, 0.0)]]).1, 1);
    }

    #[test]
    fn a_closer_box_does_not_take_over_an_object_that_is_still_tracked() {
        // From frame 1 on, track 2 fits slightly better than track 1.
        let both: &[(i64, f32)] = &[(1, 2.0), (2, 0.0)];
        assert_eq!(score(&[ONE; 3], &[ONE, both, both]).1, 0);
        // Without a history the better fit wins, so losing it later is a switch.
        assert_eq!(score(&[ONE; 2], &[both, &[(1, 2.0)]]).1, 1);
    }

    #[test]
    fn boxes_without_ids_are_left_out() {
        let mut found = frames(&[ONE, ONE]);
        found.get_mut(&1).unwrap().boxes[0].track_id = None;
        let s = score_tracks(&frames(&[ONE, ONE]), &found).unwrap();
        assert_eq!((s.idf1, s.id_switches), (2.0 / 3.0, 0));
        found.get_mut(&0).unwrap().boxes[0].track_id = None;
        assert!(score_tracks(&frames(&[ONE, ONE]), &found).is_none());
    }

    #[test]
    fn labels_need_an_id_for_every_object() {
        let mut truth = frames(&[ONE, ONE]);
        truth.get_mut(&1).unwrap().boxes[0].track_id = None;
        assert!(score_tracks(&truth, &frames(&[ONE, ONE])).is_none());
        let repeated: &[(i64, f32)] = &[(1, 0.0), (1, 50.0)];
        assert!(score_tracks(&frames(&[repeated]), &frames(&[ONE])).is_none());
        assert!(
            score_tracks(&frames(&[ONE]), &frames(&[repeated])).is_none(),
            "the run repeats an ID"
        );
    }

    #[test]
    fn classes_are_scored_apart() {
        let mut found = frames(&[ONE; 2]);
        found.get_mut(&1).unwrap().boxes[0].class_name = "car".to_string();
        let s = score_tracks(&frames(&[ONE; 2]), &found).unwrap();
        assert_eq!((s.idf1, s.id_switches), (0.5, 0));
    }

    /// Tries every assignment.
    fn best_by_hand(
        scores: &BTreeMap<(i64, i64), f64>,
        left: i64,
        lefts: i64,
        used: &mut Vec<i64>,
    ) -> f64 {
        if left == lefts {
            return 0.0;
        }
        let mut best = best_by_hand(scores, left + 1, lefts, used);
        for (&(_, r), s) in scores.range((left, i64::MIN)..=(left, i64::MAX)) {
            if !used.contains(&r) {
                used.push(r);
                best = best.max(s + best_by_hand(scores, left + 1, lefts, used));
                used.pop();
            }
        }
        best
    }

    #[test]
    fn assignments_are_as_good_as_trying_everything() {
        let mut seed = 7u64;
        let mut random = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for round in 0..2000 {
            let (lefts, rights, share) = (1 + random(6), 1 + random(6), 1 + random(10));
            let mut scores = BTreeMap::new();
            for l in 0..lefts {
                for r in 0..rights {
                    if random(10) < share {
                        scores.insert((l as i64, r as i64), 1.0 + random(20) as f64);
                    }
                }
            }
            let pairs = best_assignment(&scores);
            for side in [
                pairs.iter().map(|p| p.0).collect::<BTreeSet<_>>(),
                pairs.iter().map(|p| p.1).collect(),
            ] {
                assert_eq!(
                    side.len(),
                    pairs.len(),
                    "round {round}: an ID was used twice"
                );
            }
            let total: f64 = pairs.iter().map(|p| scores[p]).sum();
            assert_eq!(
                total,
                best_by_hand(&scores, 0, lefts as i64, &mut Vec::new()),
                "round {round}: {scores:?}"
            );
        }
    }
}
