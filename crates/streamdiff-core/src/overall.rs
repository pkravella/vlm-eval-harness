//! Judges a set of clips as a whole, by adding up what was right and wrong in every clip.

use crate::clips::ClipDiff;
use crate::config::{DEFAULT_SCORED_FRAMES_MIN, OverallThresholds};
use crate::diff::{DiffReport, GateCheck, yes_no_check};
use serde::Serialize;
use std::collections::BTreeSet;

/// With fewer clips than this, resampling them says little about how much the result depends on them.
pub const MIN_CLIPS_FOR_RANGE: usize = 5;

/// Fewer than this can miss the edge of the range when one clip decides it.
const RESAMPLES: usize = 20_000;

/// How many of something were right. Can be a fraction, since repeats are averaged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Tally {
    pub right: f64,
    pub total: f64,
}

impl Tally {
    fn new(right: u64, total: u64) -> Self {
        Self {
            right: right as f64,
            total: total as f64,
        }
    }

    /// Turns a share back into the count it came from.
    fn from_share(share: Option<f64>, total: u64) -> Self {
        Self {
            right: (share.unwrap_or(0.0) * total as f64).round(),
            total: total as f64,
        }
    }

    fn share(self) -> Option<f64> {
        (self.total > 0.0).then_some(self.right / self.total)
    }
}

impl std::iter::Sum for Tally {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |a, b| Self {
            right: a.right + b.right,
            total: a.total + b.total,
        })
    }
}

/// Baseline and candidate.
type Pair = [Tally; 2];

#[derive(Debug, Clone, Serialize)]
pub struct OverallCheck {
    #[serde(flatten)]
    pub check: GateCheck,
    /// What was right on each side, for rules that judge a score. The baseline has none for
    /// agreement, which compares the two runs with each other.
    pub baseline_count: Option<Tally>,
    pub candidate_count: Option<Tally>,
    /// The candidate's score minus the baseline's.
    pub change: Option<f64>,
    /// Where the change lands in 95% of random draws of these clips. `None` with too few clips.
    pub change_range: Option<[f64; 2]>,
}

/// One score, or one class or answer value, with an entry for every clip.
struct Part {
    /// Empty for a score that covers everything.
    name: String,
    scores: Vec<Pair>,
    /// What to show as counts, if that isn't what the score is made of.
    counts: Option<Vec<Pair>>,
    /// Without detections nothing is wrong, so a missing precision counts as 1 in a decrease. That
    /// way a class that only the candidate invents counts as a decrease.
    missing_is_perfect: bool,
}

fn total(clips: impl Iterator<Item = Pair>) -> Pair {
    let clips: Vec<Pair> = clips.collect();
    [0, 1].map(|i| clips.iter().map(|c| c[i]).sum())
}

impl Part {
    fn new(name: String, scores: Vec<Pair>) -> Self {
        Self {
            name,
            scores,
            counts: None,
            missing_is_perfect: false,
        }
    }

    fn change(&self, pair: Pair) -> Option<f64> {
        match pair.map(Tally::share) {
            [Some(b), Some(c)] => Some(c - b),
            [None, None] => None,
            [b, c] if self.missing_is_perfect => Some(c.unwrap_or(1.0) - b.unwrap_or(1.0)),
            _ => None,
        }
    }

    fn counts(&self) -> Pair {
        total(self.counts.as_ref().unwrap_or(&self.scores).iter().copied())
    }

    /// How much of this there is on either side.
    fn size(&self) -> f64 {
        let [b, c] = self.counts();
        b.total.max(c.total)
    }

    /// Draws as many clips as there are, with replacement, and sees how the change varies. Frames of
    /// a clip are too alike to be drawn on their own.
    fn change_range(&self) -> Option<[f64; 2]> {
        let used: Vec<Pair> = self
            .scores
            .iter()
            .copied()
            .filter(|pair| pair.iter().any(|t| t.total > 0.0))
            .collect();
        if used.len() < MIN_CLIPS_FOR_RANGE {
            return None;
        }
        // A fixed seed, so the same runs always give the same report.
        let mut state = 1u64;
        let mut draws: Vec<f64> = (0..RESAMPLES)
            .filter_map(|_| {
                self.change(total(
                    (0..used.len()).map(|_| used[random(&mut state) as usize % used.len()]),
                ))
            })
            .collect();
        draws.sort_by(f64::total_cmp);
        let at = |share: f64| {
            draws
                .get((draws.len().saturating_sub(1) as f64 * share).round() as usize)
                .copied()
        };
        Some([at(0.025)?, at(0.975)?])
    }
}

/// SplitMix64.
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Counts for each clip, averaged over its repeats.
fn each_clip(clips: &[ClipDiff], count: impl Fn(&DiffReport) -> Pair) -> Vec<Pair> {
    clips
        .iter()
        .map(|c| {
            let repeats: Vec<Pair> = c.diff.repeats().map(&count).collect();
            let n = repeats.len() as f64;
            // Counts that are the same in every repeat stay exact.
            if repeats.iter().all(|r| *r == repeats[0]) {
                return repeats[0];
            }
            total(repeats.into_iter()).map(|t| Tally {
                right: t.right / n,
                total: t.total / n,
            })
        })
        .collect()
}

fn recall(clips: &[ClipDiff]) -> Part {
    let scores = each_clip(clips, |r| {
        r.accuracy.as_ref().map_or(Pair::default(), |a| {
            [&a.baseline, &a.candidate]
                .map(|s| Tally::new(s.matches.matched, s.matches.matched + s.matches.missed))
        })
    });
    Part::new(String::new(), scores)
}

fn precision(clips: &[ClipDiff]) -> Part {
    let scores = each_clip(clips, |r| {
        r.accuracy.as_ref().map_or(Pair::default(), |a| {
            [&a.baseline, &a.candidate]
                .map(|s| Tally::new(s.matches.matched, s.matches.matched + s.matches.extra))
        })
    });
    Part::new(String::new(), scores)
}

/// Recall or precision of each class.
fn classes(clips: &[ClipDiff], is_precision: bool) -> Vec<Part> {
    let sides = |r: &DiffReport| {
        r.accuracy
            .as_ref()
            .map(|a| [a.baseline.classes.clone(), a.candidate.classes.clone()])
    };
    let names: BTreeSet<String> = clips
        .iter()
        .flat_map(|c| c.diff.repeats())
        .filter_map(sides)
        .flatten()
        .flatten()
        .map(|c| c.class_name)
        .collect();
    names
        .into_iter()
        .map(|name| {
            let scores = each_clip(clips, |r| {
                let Some(a) = &r.accuracy else {
                    return Pair::default();
                };
                [&a.baseline, &a.candidate].map(|side| {
                    side.classes.iter().find(|c| c.class_name == name).map_or(
                        Tally::default(),
                        |c| match is_precision {
                            true => Tally::from_share(c.precision, c.detected),
                            false => Tally::from_share(c.recall, c.labeled),
                        },
                    )
                })
            });
            Part {
                missing_is_perfect: is_precision,
                ..Part::new(name, scores)
            }
        })
        .collect()
}

fn answer_accuracy(clips: &[ClipDiff]) -> Part {
    // Every frame counts equally, however many fields its answer has.
    let scores = each_clip(clips, |r| {
        r.answers.as_ref().map_or(Pair::default(), |a| {
            let frames = a.frames_scored as f64;
            [a.baseline, a.candidate].map(|s| Tally {
                right: s.unwrap_or(0.0) * frames,
                total: frames,
            })
        })
    });
    let fields = each_clip(clips, |r| {
        let fields = r.answers.iter().flat_map(|a| &a.fields);
        total(
            fields.map(|f| [f.baseline, f.candidate].map(|s| Tally::from_share(Some(s), f.frames))),
        )
    });
    Part {
        counts: Some(fields),
        ..Part::new(String::new(), scores)
    }
}

fn answer_values(clips: &[ClipDiff]) -> Vec<Part> {
    let values = |r: &DiffReport| {
        r.answers
            .as_ref()
            .map(|a| a.values.clone())
            .unwrap_or_default()
    };
    let keys: BTreeSet<(String, String)> = clips
        .iter()
        .flat_map(|c| c.diff.repeats())
        .flat_map(values)
        .map(|v| (v.field, v.value.to_string()))
        .collect();
    keys.into_iter()
        .map(|(field, value)| {
            let scores = each_clip(clips, |r| {
                let values = r.answers.iter().flat_map(|a| &a.values);
                let found = values
                    .into_iter()
                    .find(|v| v.field == field && v.value.to_string().as_str() == value);
                found.map_or(Pair::default(), |v| {
                    [v.baseline, v.candidate].map(|s| Tally::from_share(Some(s), v.frames))
                })
            });
            Part::new(format!("{field} = {value}"), scores)
        })
        .collect()
}

/// These two compare the runs with each other, so only the candidate's side is filled in.
fn det_agreement(clips: &[ClipDiff]) -> Part {
    let scores = each_clip(clips, |r| {
        let a = &r.detection_agreement;
        [
            Tally::default(),
            Tally::new(a.matched, a.matched + a.missed + a.extra),
        ]
    });
    Part::new(String::new(), scores)
}

fn vlm_agreement(clips: &[ClipDiff]) -> Part {
    let scores = each_clip(clips, |r| {
        let total = r.vlm_aligned_events as f64;
        [
            Tally::default(),
            Tally {
                right: r.vlm_event_agreement.unwrap_or(0.0) * total,
                total,
            },
        ]
    });
    // An answer can agree in part, so there's no whole number to show.
    Part {
        counts: Some(Vec::new()),
        ..Part::new(String::new(), scores)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Limit {
    Min,
    DecreaseMax,
}

/// Judges the worst of `parts`, leaving out those with fewer than `min_size`. A rule without data fails.
fn judge(
    rule: &str,
    kind: Limit,
    limit: Option<f64>,
    parts: &[Part],
    min_size: u64,
    unit: &str,
) -> Option<OverallCheck> {
    let limit = limit?;
    let name =
        |p: &Part| (!p.name.is_empty()).then(|| format!("{}, {} {unit}", p.name, p.size().round()));
    let value = |p: &Part| {
        let sums = total(p.scores.iter().copied());
        match kind {
            Limit::Min => sums[1].share(),
            Limit::DecreaseMax => p.change(sums).map(|c| 0.0 - c),
        }
    };
    let (enough, too_few): (Vec<_>, Vec<_>) = parts
        .iter()
        .filter_map(|p| Some((value(p)?, p)))
        .partition(|(_, p)| p.size() >= min_size as f64);
    let badness = |v: f64| if kind == Limit::Min { -v } else { v };
    let worst = enough
        .into_iter()
        .reduce(|a, b| if badness(b.0) > badness(a.0) { b } else { a });
    let actual = worst.map(|(v, _)| v);
    let part = worst.map(|(_, p)| p);
    let sums = part.map(|p| total(p.scores.iter().copied()));
    let has_counts = |t: &Tally| t.total > 0.0;
    let counts = part.map(Part::counts);
    Some(OverallCheck {
        check: GateCheck {
            rule: rule.to_string(),
            limit,
            actual,
            baseline: sums.and_then(|s| s[0].share()),
            passed: actual.is_some_and(|a| {
                if kind == Limit::Min {
                    a >= limit
                } else {
                    a <= limit
                }
            }),
            built_in: false,
            within_noise: false,
            nothing_to_check: false,
            worst: part.and_then(name),
            too_few: too_few.into_iter().filter_map(|(_, p)| name(p)).collect(),
        },
        baseline_count: counts.map(|c| c[0]).filter(has_counts),
        candidate_count: counts.map(|c| c[1]).filter(has_counts),
        change: part.zip(sums).and_then(|(p, s)| p.change(s)),
        change_range: part.and_then(Part::change_range),
    })
}

/// Frames behind each score that a rule uses, for one clip. Zero if any repeat has none.
fn scored_frames(diff: &DiffReport, rules: &OverallThresholds) -> Vec<u64> {
    let fewest = |count: fn(&DiffReport) -> u64| diff.repeats().map(count).min().unwrap_or(0);
    [
        (
            rules.judges_labels(),
            fewest(|r| r.accuracy.as_ref().map_or(0, |a| a.frames_scored)),
        ),
        (
            rules.judges_answers(),
            fewest(|r| r.answers.as_ref().map_or(0, |a| a.frames_scored)),
        ),
        (
            rules.det_agreement_min.is_some(),
            fewest(|r| r.detection_agreement.frames_compared),
        ),
        (
            rules.vlm_event_agreement_min.is_some(),
            fewest(|r| r.vlm_aligned_events),
        ),
    ]
    .into_iter()
    .filter_map(|(used, frames)| used.then_some(frames))
    .collect()
}

/// Applies `rules` to all the clips together. Every frame and object counts equally, so long clips
/// count for more. Fails closed, like `evaluate_gate`.
pub(crate) fn evaluate_overall(clips: &[ClipDiff], rules: &OverallThresholds) -> Vec<OverallCheck> {
    if !rules.has_rules() {
        return Vec::new();
    }
    use Limit::{DecreaseMax, Min};
    let (recall, precision) = ([recall(clips)], [precision(clips)]);
    let (class_recall, class_precision) = (classes(clips, false), classes(clips, true));
    let (accuracy, values) = ([answer_accuracy(clips)], answer_values(clips));
    let objects = rules.class_objects_min.unwrap_or(0);
    let frames = rules.answer_value_frames_min.unwrap_or(0);
    let mut checks: Vec<OverallCheck> = [
        judge(
            "det_agreement_min",
            Min,
            rules.det_agreement_min,
            &[det_agreement(clips)],
            0,
            "",
        ),
        judge(
            "vlm_event_agreement_min",
            Min,
            rules.vlm_event_agreement_min,
            &[vlm_agreement(clips)],
            0,
            "",
        ),
        judge("recall_min", Min, rules.recall_min, &recall, 0, ""),
        judge("precision_min", Min, rules.precision_min, &precision, 0, ""),
        judge(
            "recall_decrease_max",
            DecreaseMax,
            rules.recall_decrease_max,
            &recall,
            0,
            "",
        ),
        judge(
            "precision_decrease_max",
            DecreaseMax,
            rules.precision_decrease_max,
            &precision,
            0,
            "",
        ),
        judge(
            "class_recall_min",
            Min,
            rules.class_recall_min,
            &class_recall,
            objects,
            "labeled",
        ),
        judge(
            "class_precision_min",
            Min,
            rules.class_precision_min,
            &class_precision,
            objects,
            "detected",
        ),
        judge(
            "class_recall_decrease_max",
            DecreaseMax,
            rules.class_recall_decrease_max,
            &class_recall,
            objects,
            "labeled",
        ),
        judge(
            "class_precision_decrease_max",
            DecreaseMax,
            rules.class_precision_decrease_max,
            &class_precision,
            objects,
            "detected",
        ),
        judge(
            "answer_accuracy_min",
            Min,
            rules.answer_accuracy_min,
            &accuracy,
            0,
            "",
        ),
        judge(
            "answer_accuracy_decrease_max",
            DecreaseMax,
            rules.answer_accuracy_decrease_max,
            &accuracy,
            0,
            "",
        ),
        judge(
            "answer_value_recall_min",
            Min,
            rules.answer_value_recall_min,
            &values,
            frames,
            "frames",
        ),
        judge(
            "answer_value_recall_decrease_max",
            DecreaseMax,
            rules.answer_value_recall_decrease_max,
            &values,
            frames,
            "frames",
        ),
    ]
    .into_iter()
    .flatten()
    .collect();

    let per_clip: Vec<Vec<u64>> = clips
        .iter()
        .map(|c| scored_frames(&c.diff, rules))
        .collect();
    let limit = rules.scored_frames_min.unwrap_or(DEFAULT_SCORED_FRAMES_MIN) as f64;
    let fewest = (0..per_clip[0].len())
        .map(|i| per_clip.iter().map(|c| c[i]).sum::<u64>())
        .min()
        .unwrap_or(0) as f64;
    let plain = |check| OverallCheck {
        check,
        baseline_count: None,
        candidate_count: None,
        change: None,
        change_range: None,
    };
    checks.push(plain(GateCheck {
        limit,
        actual: Some(fewest),
        built_in: rules.scored_frames_min.is_none(),
        ..yes_no_check("scored_frames_min", fewest >= limit)
    }));
    // A clip without scores would drop out of the totals unnoticed.
    let unscored: Vec<&str> = clips
        .iter()
        .zip(&per_clip)
        .filter(|(_, frames)| frames.contains(&0))
        .map(|(c, _)| c.clip.as_deref().unwrap_or("-"))
        .collect();
    checks.push(plain(GateCheck {
        worst: (!unscored.is_empty()).then(|| unscored.join(", ")),
        ..yes_no_check("all_clips_scored", unscored.is_empty())
    }));
    checks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(clips: &[[u64; 3]]) -> Part {
        let pair = |&[b, c, n]: &[u64; 3]| [Tally::new(b, n), Tally::new(c, n)];
        Part::new(String::new(), clips.iter().map(pair).collect())
    }

    #[test]
    fn the_range_shows_how_much_the_change_depends_on_the_clips() {
        // The same change in every clip doesn't depend on which clips there are.
        let [lo, hi] = part(&[[8, 6, 10]; 6]).change_range().unwrap();
        assert!(
            (lo + 0.2).abs() < 1e-9 && (hi + 0.2).abs() < 1e-9,
            "{lo} {hi}"
        );

        // One bad clip out of six: it can be drawn several times or not at all.
        let one_bad = part(&[
            [10, 10, 10],
            [10, 10, 10],
            [10, 10, 10],
            [10, 10, 10],
            [10, 10, 10],
            [10, 0, 10],
        ]);
        let [lo, hi] = one_bad.change_range().unwrap();
        assert_eq!(hi, 0.0);
        assert!((-0.7..=-0.4).contains(&lo), "{lo}");
        assert_eq!(one_bad.change_range(), one_bad.change_range());
    }

    #[test]
    fn there_is_no_range_with_too_few_clips_that_have_data() {
        assert!(part(&[[8, 6, 10]; 4]).change_range().is_none());
        let mut clips = [[8, 6, 10]; 8];
        clips[4..].fill([0, 0, 0]);
        assert!(part(&clips).change_range().is_none());
    }
}
