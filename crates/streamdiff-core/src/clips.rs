//! Compares and gates sets of clips, one clip at a time.

use crate::answers::{Answers, ValueRecall, VlmMatch};
use crate::config::{GateThresholds, OverallThresholds};
use crate::diff::{
    DiffReport, GateCheck, MetricDelta, diff_runs, evaluate_clip, has_column, metric_delta,
};
use crate::labels::Labels;
use crate::overall::{OverallCheck, evaluate_overall};
use crate::store::{STARTING, open_read_only};
use anyhow::{Context, Result, bail};
use duckdb::Connection;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct ClipDiff {
    /// `None` if the runs used a single video instead of a set of clips.
    pub clip: Option<String>,
    pub diff: DiffReport,
}

/// A clip that at least one run should have covered, but that can't be compared.
#[derive(Debug, Clone, Serialize)]
pub struct MissingClip {
    pub clip: String,
    pub in_baseline: bool,
    pub in_candidate: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SetDiff {
    pub clips: Vec<ClipDiff>,
    pub missing_clips: Vec<MissingClip>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClipGate {
    pub clip: Option<String>,
    pub passed: bool,
    pub checks: Vec<GateCheck>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SetGate {
    /// Every clip and every overall rule passed, and no clip is missing.
    pub passed: bool,
    /// Whether any rule judges the results themselves, rather than only speed, drops and errors.
    pub quality_checked: bool,
    pub missing_clips: Vec<MissingClip>,
    pub clips: Vec<ClipGate>,
    /// Rules for all the clips together. Empty if there are none.
    pub overall: Vec<OverallCheck>,
}

/// Compares the latest runs in two files, clip by clip. See `compute_diff` for the options.
pub fn compute_set_diff(
    baseline_db: &Path,
    candidate_db: &Path,
    window_ms: f64,
    vlm_match: &VlmMatch,
    det_classes: &[String],
) -> Result<SetDiff> {
    let base_conn = open_read_only(baseline_db)?;
    let cand_conn = open_read_only(candidate_db)?;
    let base = LatestRuns::load(&base_conn, baseline_db)?;
    let cand = LatestRuns::load(&cand_conn, candidate_db)?;
    let is_set = |runs: &LatestRuns| !runs.by_clip.contains_key(&None);
    if is_set(&base) != is_set(&cand) {
        bail!(
            "one file has a set of clips and the other a single video; record both with the same video_uri or [[clips]]"
        );
    }

    let mut clips = Vec::new();
    let mut missing_clips = Vec::new();
    // Clips a run should have but doesn't are listed too, since it may have stopped early.
    let mut seen = BTreeSet::new();
    let recorded = base.by_clip.keys().chain(cand.by_clip.keys()).cloned();
    let expected = base
        .expected
        .iter()
        .chain(&cand.expected)
        .cloned()
        .map(Some);
    for clip in expected.chain(recorded).filter(|c| seen.insert(c.clone())) {
        match (base.by_clip.get(&clip), cand.by_clip.get(&clip), clip) {
            (Some(b), Some(c), clip) => {
                let diff = diff_runs(
                    &base_conn,
                    &cand_conn,
                    b,
                    c,
                    window_ms,
                    vlm_match,
                    det_classes,
                )
                .with_context(|| {
                    format!("can't compare clip '{}'", clip.as_deref().unwrap_or("-"))
                })?;
                clips.push(ClipDiff { clip, diff });
            }
            (b, c, clip) => missing_clips.push(MissingClip {
                clip: clip.unwrap_or_default(),
                in_baseline: b.is_some(),
                in_candidate: c.is_some(),
            }),
        }
    }
    if clips.is_empty() {
        bail!("the runs have no clips in common");
    }
    Ok(SetDiff {
        clips,
        missing_clips,
    })
}

/// How often both runs gave an expected value, over the frames of every clip.
#[derive(Debug, Clone, Serialize)]
pub struct SetValueRecall {
    #[serde(flatten)]
    pub total: ValueRecall,
    /// The clip where the candidate lost the most against the baseline, if it lost any.
    pub biggest_drop: Option<ClipDrop>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClipDrop {
    pub clip: String,
    pub baseline: f64,
    pub candidate: f64,
}

/// The latest group of runs in a file.
struct LatestRuns {
    /// Run ids for each clip, latest first.
    by_clip: BTreeMap<Option<String>, Vec<String>>,
    /// Clips in the config, in order.
    expected: Vec<String>,
}

impl LatestRuns {
    fn load(conn: &Connection, path: &Path) -> Result<Self> {
        if has_column(conn, "runs", "status")?
            && conn.query_row(
                "SELECT COUNT(*) > 0 FROM runs WHERE status = ?1",
                [STARTING],
                |r| r.get(0),
            )?
        {
            bail!(
                "the last run into {} didn't start, so the results in it are from an earlier one; run it again",
                path.display()
            );
        }
        // Files from older versions have no groups, so every run is on its own, and no clips.
        let group = if has_column(conn, "runs", "group_id")? {
            "COALESCE(group_id, run_id)"
        } else {
            "run_id"
        };
        let clip = if has_column(conn, "runs", "clip")? {
            "clip"
        } else {
            "NULL::TEXT"
        };
        let rows = conn
            .prepare(&format!(
                "SELECT {clip}, run_id, config_json FROM runs
                 WHERE {group} = (SELECT {group} FROM runs ORDER BY created_at DESC LIMIT 1)
                 ORDER BY created_at DESC"
            ))?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<Result<Vec<(Option<String>, String, String)>, _>>()?;
        let Some((_, _, config)) = rows.first() else {
            bail!("the run file has no runs in it");
        };
        let config: Value =
            serde_json::from_str(config).context("invalid config_json in run file")?;
        let expected = config["clips"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|c| c["name"].as_str().map(str::to_string))
            .collect();
        let mut by_clip: BTreeMap<_, Vec<String>> = BTreeMap::new();
        for (clip, run_id, _) in rows {
            by_clip.entry(clip).or_default().push(run_id);
        }
        Ok(Self { by_clip, expected })
    }
}

impl SetDiff {
    /// The comparison itself, if the runs used a single video.
    pub fn single(&self) -> Option<&DiffReport> {
        match &self.clips[..] {
            [ClipDiff { clip: None, diff }] => Some(diff),
            _ => None,
        }
    }

    /// Names of the clips that were compared.
    pub fn names(&self) -> Vec<&str> {
        self.clips
            .iter()
            .filter_map(|c| c.clip.as_deref())
            .collect()
    }

    /// Scores each clip against its own labels, by clip name.
    pub fn add_labels(
        &mut self,
        baseline_db: &Path,
        candidate_db: &Path,
        labels: &BTreeMap<String, Labels>,
    ) -> Result<()> {
        for ClipDiff { clip, diff } in &mut self.clips {
            match labels.get(clip.as_deref().unwrap_or_default()) {
                Some(l) => diff.add_labels(baseline_db, candidate_db, l)?,
                None => diff
                    .warnings
                    .push("no labels for this clip, so it has no recall or precision".to_string()),
            }
        }
        Ok(())
    }

    /// Scores each clip against its own expected answers, by clip name.
    pub fn add_answers(
        &mut self,
        baseline_db: &Path,
        candidate_db: &Path,
        answers: &BTreeMap<String, Answers>,
    ) -> Result<()> {
        for ClipDiff { clip, diff } in &mut self.clips {
            match answers.get(clip.as_deref().unwrap_or_default()) {
                Some(a) => diff.add_answers(baseline_db, candidate_db, a)?,
                None => diff.warnings.push(
                    "no expected answers for this clip, so it has no answer_accuracy".to_string(),
                ),
            }
        }
        Ok(())
    }

    /// Each metric averaged over the clips where both runs have it, counting every clip equally.
    pub fn average(&self) -> Vec<MetricDelta> {
        let mut names: Vec<&str> = Vec::new();
        let mut sums: BTreeMap<&str, (f64, f64, f64)> = BTreeMap::new();
        for d in self.clips.iter().flat_map(|c| &c.diff.deltas) {
            if let (Some(b), Some(c)) = (d.baseline, d.candidate) {
                let sum = sums.entry(&d.name).or_insert_with(|| {
                    names.push(&d.name);
                    (0.0, 0.0, 0.0)
                });
                *sum = (sum.0 + b, sum.1 + c, sum.2 + 1.0);
            }
        }
        names
            .into_iter()
            .map(|name| {
                let (b, c, n) = sums[name];
                metric_delta(name, b / n, c / n)
            })
            .collect()
    }

    /// Each expected answer value over all the clips, worst for the candidate first.
    ///
    /// Every frame counts equally here, unlike in `average`, so a clip with more of them counts for
    /// more.
    pub fn values(&self) -> Vec<SetValueRecall> {
        let mut out: BTreeMap<(String, String), SetValueRecall> = BTreeMap::new();
        for ClipDiff { clip, diff } in &self.clips {
            for v in diff.average_values() {
                let drop = (v.candidate < v.baseline).then(|| ClipDrop {
                    clip: clip.clone().unwrap_or_default(),
                    baseline: v.baseline,
                    candidate: v.candidate,
                });
                let sum = out
                    .entry((v.field.clone(), v.value.to_string()))
                    .or_insert_with(|| SetValueRecall {
                        total: ValueRecall {
                            baseline: 0.0,
                            candidate: 0.0,
                            frames: 0,
                            ..v.clone()
                        },
                        biggest_drop: None,
                    });
                // Counts of right answers for now.
                sum.total.baseline += v.baseline * v.frames as f64;
                sum.total.candidate += v.candidate * v.frames as f64;
                sum.total.frames += v.frames;
                let size =
                    |d: &Option<ClipDrop>| d.as_ref().map_or(0.0, |d| d.baseline - d.candidate);
                if size(&drop) > size(&sum.biggest_drop) {
                    sum.biggest_drop = drop;
                }
            }
        }
        let mut out: Vec<SetValueRecall> = out.into_values().collect();
        for SetValueRecall { total, .. } in &mut out {
            total.baseline /= total.frames as f64;
            total.candidate /= total.frames as f64;
        }
        out.sort_by(|a, b| a.total.candidate.total_cmp(&b.total.candidate));
        out
    }

    /// Warnings with the clips they're about, or no clips if they apply to all of them.
    pub fn warnings(&self) -> Vec<(Vec<&str>, &str)> {
        let mut out: Vec<(Vec<&str>, &str)> = Vec::new();
        for c in &self.clips {
            for w in &c.diff.warnings {
                let name = c.clip.as_deref().unwrap_or_default();
                match out.iter_mut().find(|(_, text)| text == w) {
                    Some((clips, _)) => clips.push(name),
                    None => out.push((vec![name], w)),
                }
            }
        }
        for (clips, _) in &mut out {
            if clips.len() == self.clips.len() {
                clips.clear();
            }
        }
        out
    }
}

/// Applies every rule to every clip, so a bad clip can't hide behind good ones. Fails closed, like
/// `evaluate_gate`, except that a clip with nothing in it is allowed to have no detection scores.
///
/// `overall` rules are judged once, on all the clips together.
pub fn evaluate_set_gate(
    set: &SetDiff,
    thresholds: &GateThresholds,
    overall: &OverallThresholds,
) -> SetGate {
    let mut quality_checked = false;
    let mut clips: Vec<ClipGate> = set
        .clips
        .iter()
        .map(|c| {
            let result = evaluate_clip(&c.diff, thresholds, overall);
            quality_checked |= result.quality_checked;
            ClipGate {
                clip: c.clip.clone(),
                passed: result.passed,
                checks: result.checks,
            }
        })
        .collect();

    // A rule that no clip has data for still fails, since it may never have worked.
    let has_data: BTreeSet<String> = clips
        .iter()
        .flat_map(|c| &c.checks)
        .filter(|c| c.actual.is_some())
        .map(|c| c.rule.clone())
        .collect();
    for (gate, clip) in clips.iter_mut().zip(&set.clips) {
        for check in &mut gate.checks {
            if check.actual.is_none()
                && has_data.contains(&check.rule)
                && nothing_to_check(&check.rule, &clip.diff)
            {
                check.passed = true;
                check.nothing_to_check = true;
            }
        }
        if gate.checks.iter().any(|c| c.nothing_to_check) {
            gate.passed = gate.checks.iter().all(|c| c.passed);
        }
    }

    let overall = evaluate_overall(&set.clips, overall);
    SetGate {
        passed: set.missing_clips.is_empty()
            && clips.iter().all(|c| c.passed)
            && overall.iter().all(|c| c.check.passed),
        quality_checked,
        missing_clips: set.missing_clips.clone(),
        clips,
        overall,
    }
}

/// Whether a rule has no data because the clip has nothing for it, in any repeat, rather than because
/// something went wrong.
fn nothing_to_check(rule: &str, diff: &DiffReport) -> bool {
    diff.repeats().all(|repeat| nothing_in_repeat(rule, repeat))
}

fn nothing_in_repeat(rule: &str, diff: &DiffReport) -> bool {
    let compared = diff.detection_agreement.frames_compared > 0;
    let no_labeled_objects = diff.accuracy.as_ref().is_some_and(|a| {
        a.frames_scored > 0 && a.baseline.matches.matched + a.baseline.matches.missed == 0
    });
    match rule {
        "det_agreement_min" => compared && diff.detection_agreement.agreement.is_none(),
        "track_frag_rate_increase" => {
            compared && diff.baseline.unique_tracks == 0 && diff.candidate.unique_tracks == 0
        }
        "recall_min"
        | "recall_decrease_max"
        | "class_recall_min"
        | "class_recall_decrease_max"
        | "id_switches_increase_max"
        | "map50_min"
        | "map50_decrease_max"
        | "map50_95_min"
        | "map50_95_decrease_max" => no_labeled_objects,
        // If only the candidate found something here, it's wrong, so that has to fail.
        "precision_min"
        | "precision_decrease_max"
        | "class_precision_min"
        | "class_precision_decrease_max"
        | "idf1_min"
        | "idf1_decrease_max" => {
            no_labeled_objects
                && diff
                    .accuracy
                    .as_ref()
                    .is_some_and(|a| a.candidate.precision.is_none())
        }
        // The answers here are all numbers or lists.
        "answer_value_recall_min" | "answer_value_recall_decrease_max" => diff
            .answers
            .as_ref()
            .is_some_and(|a| a.frames_scored > 0 && a.values.is_empty()),
        _ => false,
    }
}

/// Loads `<clip>.txt` or `<clip>.json` from `dir` for each clip that has one.
pub fn load_clip_labels(
    dir: &Path,
    clips: &[&str],
    start: Option<i64>,
    renames: &[(String, String)],
) -> Result<BTreeMap<String, Labels>> {
    let mut all = load_clip_files(dir, clips, &["txt", "json"], |p| {
        Labels::load(p, start, &[])
    })?;
    // A clip may lack a class that others have, so names are checked against the whole set.
    let known: BTreeSet<&String> = all.values().flat_map(|l| &l.classes).collect();
    if let Some((from, _)) = renames.iter().find(|(from, _)| !known.contains(from)) {
        let known: Vec<&str> = known.iter().map(|s| s.as_str()).collect();
        bail!(
            "'{from}' isn't a labeled class; the labels have: {}",
            known.join(", ")
        );
    }
    for labels in all.values_mut() {
        let present: Vec<_> = renames
            .iter()
            .filter(|(from, _)| labels.classes.contains(from))
            .cloned()
            .collect();
        labels.rename(&present)?;
    }
    Ok(all)
}

/// Loads `<clip>.jsonl` from `dir` for each clip that has one.
pub fn load_clip_answers(dir: &Path, clips: &[&str]) -> Result<BTreeMap<String, Answers>> {
    load_clip_files(dir, clips, &["jsonl"], Answers::load)
}

fn load_clip_files<T>(
    dir: &Path,
    clips: &[&str],
    extensions: &[&str],
    load: impl Fn(&Path) -> Result<T>,
) -> Result<BTreeMap<String, T>> {
    let patterns: Vec<String> = extensions
        .iter()
        .map(|ext| format!("<clip>.{ext}"))
        .collect();
    let patterns = patterns.join(" or ");
    if !dir.is_dir() {
        bail!(
            "these runs have several clips, so {} must be a folder with {patterns} files",
            dir.display()
        );
    }
    let mut out = BTreeMap::new();
    for clip in clips {
        let files: Vec<_> = extensions
            .iter()
            .map(|ext| dir.join(format!("{clip}.{ext}")))
            .filter(|p| p.exists())
            .collect();
        match &files[..] {
            [] => {}
            [file] => {
                out.insert(clip.to_string(), load(file)?);
            }
            _ => bail!("clip '{clip}' has more than one file in {}", dir.display()),
        }
    }
    if out.is_empty() {
        bail!(
            "no {patterns} file in {} matches a clip: {}",
            dir.display(),
            clips.join(", ")
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff::compute_diff;
    use crate::labels::{Ignore, LabelBox, LabelFrame};
    use crate::schema::{Detection, FrameEvent, RunMeta};
    use crate::store::StoreWriter;
    use std::path::PathBuf;
    use uuid::Uuid;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!("streamdiff-{}", Uuid::new_v4()));
            std::fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct Run<'a> {
        clip: Option<&'a str>,
        /// Left edge of the one box on every frame, if there is one.
        x: Option<f32>,
        latency_ms: f64,
    }

    fn run(clip: &str, x: Option<f32>) -> Run<'_> {
        Run {
            clip: Some(clip),
            x,
            latency_ms: 10.0,
        }
    }

    /// Saves `runs` as one group whose config lists `config` clips.
    fn save(path: &Path, group: &str, config: &[&str], runs: &[Run]) {
        for (i, r) in runs.iter().enumerate() {
            let run_id = format!("{group}-{i}-{}", path.display());
            let clips: Vec<_> = config
                .iter()
                .map(|n| serde_json::json!({"name": n, "video_uri": n}))
                .collect();
            let store = StoreWriter::open(path).unwrap();
            store
                .write_run(RunMeta {
                    run_id: run_id.clone(),
                    model_name: "m".to_string(),
                    model_version: "v".to_string(),
                    runtime: "test".to_string(),
                    clock_mode: "deterministic".to_string(),
                    video_uri: "v".to_string(),
                    video_sha256: r.clip.unwrap_or("video").to_string(),
                    source_width: 100,
                    source_height: 100,
                    frame_width: 100,
                    frame_height: 100,
                    hardware_info: "hw".to_string(),
                    config_json: serde_json::json!({ "clips": clips }).to_string(),
                    created_at: format!("{group}-{i:03}"),
                    tool_version: "test".to_string(),
                    build_profile: "release".to_string(),
                    model_sha256: None,
                    group_id: group.to_string(),
                    clip: r.clip.map(str::to_string),
                })
                .unwrap();
            for frame_idx in 0..5 {
                let stream_ts_ms = frame_idx as f64 * 100.0;
                store
                    .write_frame(FrameEvent {
                        run_id: run_id.clone(),
                        frame_idx,
                        stream_ts_ms,
                        start_ts_ms: 0.0,
                        end_ts_ms: r.latency_ms,
                        latency_ms: Some(r.latency_ms),
                        dropped: false,
                        deadline_missed: false,
                    })
                    .unwrap();
                let dets = r.x.map(|x| Detection {
                    run_id: run_id.clone(),
                    frame_idx,
                    stream_ts_ms,
                    track_id: None,
                    class_id: 0,
                    class_name: "person".to_string(),
                    score: 0.9,
                    x1: x,
                    y1: 0.0,
                    x2: x + 20.0,
                    y2: 20.0,
                });
                store.write_detections(dets.into_iter().collect()).unwrap();
            }
            store.finish().unwrap();
        }
    }

    fn diff(dir: &TempDir) -> Result<SetDiff> {
        let (a, b) = (dir.0.join("a"), dir.0.join("b"));
        compute_set_diff(&a, &b, 1000.0, &VlmMatch::default(), &[])
    }

    fn compare(names: &[&str], base: &[Run], cand: &[Run]) -> (TempDir, SetDiff) {
        let dir = TempDir::new();
        save(&dir.0.join("a"), "1", names, base);
        save(&dir.0.join("b"), "1", names, cand);
        let set = diff(&dir).unwrap();
        (dir, set)
    }

    fn gate(set: &SetDiff, rules: &str) -> SetGate {
        let mut rules: GateThresholds = toml::from_str(rules).unwrap();
        // The fixtures are too short for the default minimum.
        rules.scored_frames_min.get_or_insert(0);
        evaluate_set_gate(set, &rules, &OverallThresholds::default())
    }

    /// The clips that failed, with the rules they failed.
    fn failures(gate: &SetGate) -> Vec<(&str, Vec<&str>)> {
        gate.clips
            .iter()
            .filter(|c| !c.passed)
            .map(|c| {
                let rules = c
                    .checks
                    .iter()
                    .filter(|c| !c.passed)
                    .map(|c| c.rule.as_str())
                    .collect();
                (c.clip.as_deref().unwrap_or("-"), rules)
            })
            .collect()
    }

    const AGREE: &str = "det_agreement_min = 0.9";

    #[test]
    fn one_bad_clip_fails_the_set_however_good_the_rest_are() {
        let names = ["z", "a", "m"];
        let base = names.map(|n| run(n, Some(0.0)));
        let cand = [
            run("m", Some(70.0)),
            run("z", Some(0.0)),
            run("a", Some(0.0)),
        ];
        let (_dir, set) = compare(&names, &base, &cand);
        // In the config's order, whatever order they ran in.
        assert_eq!(set.names(), names);
        let result = gate(&set, AGREE);
        assert!(!result.passed);
        assert_eq!(failures(&result), [("m", vec!["det_agreement_min"])]);
        let average = set.average();
        let agreement = average.iter().find(|d| d.name == "det_agreement").unwrap();
        assert!((agreement.candidate.unwrap() - 2.0 / 3.0).abs() < 1e-9);

        let (_dir, same) = compare(&names, &base, &base);
        assert!(gate(&same, AGREE).passed);
        assert!(!gate(&same, "").passed, "no rules");
    }

    #[test]
    fn a_clip_missing_from_either_run_or_both_fails_the_gate() {
        let (a, b) = (|| run("a", Some(0.0)), || run("b", Some(0.0)));
        for (base, cand, expected) in [
            (vec![a(), b()], vec![a()], (true, false)),
            (vec![a()], vec![a(), b()], (false, true)),
            // Both stopped before clip b, which only the config still mentions.
            (vec![a()], vec![a()], (false, false)),
        ] {
            let (_dir, set) = compare(&["a", "b"], &base, &cand);
            let missing: Vec<_> = set
                .missing_clips
                .iter()
                .map(|m| (m.clip.as_str(), (m.in_baseline, m.in_candidate)))
                .collect();
            assert_eq!(missing, [("b", expected)]);
            let result = gate(&set, AGREE);
            assert!(!result.passed && result.clips.iter().all(|c| c.passed));
        }
    }

    #[test]
    fn repeats_are_grouped_by_clip_and_older_sets_are_left_out() {
        let dir = TempDir::new();
        let timed = |clip, latency_ms| Run {
            clip: Some(clip),
            x: None,
            latency_ms,
        };
        for db in ["a", "b"] {
            let path = dir.0.join(db);
            save(
                &path,
                "1",
                &["a", "b"],
                &[timed("a", 900.0), timed("b", 900.0)],
            );
            save(
                &path,
                "2",
                &["a", "b"],
                &[
                    timed("a", 10.0),
                    timed("b", 50.0),
                    timed("a", 10.0),
                    timed("b", 50.0),
                ],
            );
        }
        let set = diff(&dir).unwrap();
        let stats: Vec<_> = set
            .clips
            .iter()
            .map(|c| {
                (
                    c.diff.baseline.runs,
                    c.diff.baseline.latency_p95_ms.map(f64::round),
                )
            })
            .collect();
        assert_eq!(stats, [(2, Some(10.0)), (2, Some(50.0))]);
    }

    #[test]
    fn a_set_is_not_compared_with_a_single_video_or_other_clips() {
        let dir = TempDir::new();
        save(&dir.0.join("a"), "1", &["a"], &[run("a", None)]);
        save(
            &dir.0.join("b"),
            "1",
            &[],
            &[Run {
                clip: None,
                ..run("", None)
            }],
        );
        assert!(diff(&dir).unwrap_err().to_string().contains("single video"));
        save(&dir.0.join("b"), "2", &["b"], &[run("b", None)]);
        assert!(
            diff(&dir)
                .unwrap_err()
                .to_string()
                .contains("no clips in common")
        );
        let a = dir.0.join("a");
        assert!(compute_diff(&a, &a, 1000.0, &VlmMatch::default(), &[]).is_err());
    }

    #[test]
    fn empty_clips_pass_detection_rules_only_if_other_clips_have_data() {
        let runs = || [run("busy", Some(0.0)), run("empty", None)];
        let (_dir, set) = compare(&["busy", "empty"], &runs(), &runs());
        let result = gate(&set, AGREE);
        assert!(result.passed);
        let check = |i: usize| {
            result.clips[i]
                .checks
                .iter()
                .find(|c| c.rule == "det_agreement_min")
                .unwrap()
        };
        assert!(!check(0).nothing_to_check && check(1).nothing_to_check);
        // Tracking is off, so this rule has never had any data.
        assert!(!gate(&set, "track_frag_rate_increase = 0.1").passed);

        let nothing = || [run("busy", None), run("empty", None)];
        let (_dir, set) = compare(&["busy", "empty"], &nothing(), &nothing());
        assert!(!gate(&set, AGREE).passed);
    }

    fn labels(x: Option<f32>, first_frame: i64) -> Labels {
        let boxes: Vec<_> = x
            .map(|x| LabelBox {
                class_name: "person".to_string(),
                xyxy: [x, 0.0, x + 20.0, 20.0],
                ignore: Ignore::No,
                track_id: Some(1),
            })
            .into_iter()
            .collect();
        Labels {
            classes: ["person".to_string()].into(),
            frames: (first_frame..first_frame + 5)
                .map(|i| {
                    (
                        i,
                        LabelFrame {
                            size: None,
                            boxes: boxes.clone(),
                        },
                    )
                })
                .collect(),
        }
    }

    const LABEL_RULES: &str = "recall_min = 0.9\nprecision_min = 0.9\nrecall_decrease_max = 0.0\nprecision_decrease_max = 0.0";

    const CLASS_RULES: &str = "class_recall_min = 0.9\nclass_precision_min = 0.9\nclass_recall_decrease_max = 0.0\nclass_precision_decrease_max = 0.0";

    /// Failures when clip "busy" is perfect and clip "other" is as given.
    fn label_failures(base: Option<f32>, cand: Option<f32>, other: Option<Labels>) -> Vec<String> {
        let runs = |x| [run("busy", Some(0.0)), run("other", x)];
        let (dir, mut set) = compare(&["busy", "other"], &runs(base), &runs(cand));
        let mut all = BTreeMap::from([("busy".to_string(), labels(Some(0.0), 0))]);
        all.extend(other.map(|l| ("other".to_string(), l)));
        set.add_labels(&dir.0.join("a"), &dir.0.join("b"), &all)
            .unwrap();
        let result = gate(&set, LABEL_RULES);
        let failed = failures(&result);
        // With one class, the class rules have to agree with the totals.
        let by_class = gate(&set, CLASS_RULES);
        let by_class: Vec<_> = failures(&by_class)
            .into_iter()
            .flat_map(|(_, rules)| rules)
            .collect();
        let expected: Vec<_> = failed
            .iter()
            .flat_map(|(_, rules)| rules)
            .map(|r| format!("class_{r}"))
            .collect();
        assert_eq!(by_class, expected);
        assert_eq!(result.passed, failed.is_empty());
        assert!(failed.iter().all(|(clip, _)| *clip == "other"));
        failed
            .into_iter()
            .flat_map(|(_, rules)| rules)
            .map(str::to_string)
            .collect()
    }

    fn overall(set: &SetDiff, rules: &str) -> SetGate {
        evaluate_set_gate(
            set,
            &GateThresholds::default(),
            &toml::from_str(rules).unwrap(),
        )
    }

    fn failed_overall(gate: &SetGate) -> Vec<&str> {
        gate.overall
            .iter()
            .filter(|c| !c.check.passed)
            .map(|c| c.check.rule.as_str())
            .collect()
    }

    #[test]
    fn overall_rules_add_up_the_clips() {
        let names = ["a", "b", "c", "d"];
        let base = names.map(|n| run(n, Some(0.0)));
        // Clip d is wrong on all 5 of its frames, out of 20.
        let cand = names.map(|n| run(n, Some(if n == "d" { 70.0 } else { 0.0 })));
        let (dir, mut set) = compare(&names, &base, &cand);
        let all = names.map(|n| (n.to_string(), labels(Some(0.0), 0))).into();
        set.add_labels(&dir.0.join("a"), &dir.0.join("b"), &all)
            .unwrap();

        let rules = "recall_min = 0.7\nprecision_min = 0.7\nclass_recall_min = 0.7\nrecall_decrease_max = 0.25\ndet_agreement_min = 0.6";
        let result = overall(&set, rules);
        assert!(
            result.passed && result.quality_checked,
            "{:?}",
            failed_overall(&result)
        );
        let recall = result
            .overall
            .iter()
            .find(|c| c.check.rule == "recall_min")
            .unwrap();
        assert_eq!(
            (recall.check.baseline, recall.check.actual),
            (Some(1.0), Some(0.75))
        );
        assert_eq!(
            recall.candidate_count,
            Some(crate::overall::Tally {
                right: 15.0,
                total: 20.0
            })
        );
        assert_eq!(recall.change, Some(-0.25));
        // 15 objects that both found, and 5 more in each run.
        let agreement = result
            .overall
            .iter()
            .find(|c| c.check.rule == "det_agreement_min")
            .unwrap();
        assert_eq!(agreement.check.actual, Some(0.6));
        assert_eq!(agreement.baseline_count, None);

        let strict = "recall_min = 0.8\nclass_precision_decrease_max = 0.2\nclass_recall_min = 0.7";
        assert_eq!(
            failed_overall(&overall(&set, strict)),
            ["recall_min", "class_precision_decrease_max"]
        );
        // Clip d can't hide from the rules for each clip.
        let both = evaluate_set_gate(
            &set,
            &toml::from_str("recall_min = 0.7\nscored_frames_min = 5").unwrap(),
            &toml::from_str("recall_min = 0.7").unwrap(),
        );
        assert!(!both.passed && both.overall.iter().all(|c| c.check.passed));
        assert_eq!(failures(&both), [("d", vec!["recall_min"])]);
    }

    #[test]
    fn overall_rules_fail_without_enough_to_judge() {
        let names = ["a", "b"];
        let runs = || names.map(|n| run(n, Some(0.0)));
        let (dir, mut set) = compare(&names, &runs(), &runs());
        // No labels at all, then for one clip only.
        assert_eq!(
            failed_overall(&overall(&set, "recall_min = 0.5")),
            ["recall_min", "scored_frames_min", "all_clips_scored"]
        );
        let one = BTreeMap::from([("a".to_string(), labels(Some(0.0), 0))]);
        set.add_labels(&dir.0.join("a"), &dir.0.join("b"), &one)
            .unwrap();
        let result = overall(&set, "recall_min = 0.5\nscored_frames_min = 5");
        assert_eq!(failed_overall(&result), ["all_clips_scored"]);
        assert_eq!(
            result.overall.last().unwrap().check.worst.as_deref(),
            Some("b")
        );
        // 10 frames in all is enough, though each clip only has 5.
        assert!(overall(&set, "det_agreement_min = 0.9").passed);
        // Too few objects leaves the rule with nothing to judge.
        assert!(
            !overall(
                &set,
                "class_recall_min = 0.5\nclass_objects_min = 6\nscored_frames_min = 5"
            )
            .passed
        );
        assert!(!overall(&set, "class_objects_min = 6").passed, "no rules");
        // A clip that one run never recorded.
        let (_dir, set) = compare(&names, &runs(), &runs()[..1]);
        assert!(!overall(&set, "det_agreement_min = 0.1\nscored_frames_min = 1").passed);
    }

    #[test]
    fn overall_rules_still_need_usable_clips() {
        let runs = || [run("a", Some(0.0)), run("b", Some(0.0))];
        let dir = TempDir::new();
        save(&dir.0.join("a"), "1", &["a", "b"], &runs());
        save(&dir.0.join("b"), "1", &["a", "b"], &runs());
        let conn = Connection::open(dir.0.join("b")).unwrap();
        conn.execute_batch(
            "UPDATE frame_events SET dropped = true WHERE frame_idx > 1 AND run_id LIKE '1-1%'",
        )
        .unwrap();
        drop(conn);
        let result = overall(
            &diff(&dir).unwrap(),
            "det_agreement_min = 0.9\nscored_frames_min = 5",
        );
        assert!(!result.passed && failed_overall(&result).is_empty());
        assert_eq!(failures(&result), [("b", vec!["compared_frames_min"])]);
    }

    #[test]
    fn label_rules_skip_a_clip_only_if_it_is_really_empty() {
        let empty = || Some(labels(None, 0));
        assert!(label_failures(None, None, empty()).is_empty());
        // The candidate stopped seeing something that isn't there, which is an improvement.
        assert!(label_failures(Some(0.0), None, empty()).is_empty());
        // The candidate sees something that isn't there.
        assert_eq!(
            label_failures(None, Some(0.0), empty()),
            ["precision_min", "precision_decrease_max"]
        );
        // It misses something that is there.
        let there = label_failures(None, None, Some(labels(Some(0.0), 0)));
        assert!(
            there.contains(&"recall_min".to_string())
                && there.contains(&"precision_min".to_string())
        );
        // The labels don't line up with the video, or are missing.
        assert_eq!(label_failures(None, None, Some(labels(None, 100))).len(), 4);
        assert_eq!(label_failures(None, None, None).len(), 4);
    }

    #[test]
    fn a_false_alarm_in_any_repeat_means_there_is_something_to_check() {
        let dir = TempDir::new();
        let names = ["busy", "empty"];
        let busy = || run("busy", Some(0.0));
        save(&dir.0.join("a"), "1", &names, &[busy(), run("empty", None)]);
        // The earlier repeat saw something in the empty clip. The latest didn't.
        save(
            &dir.0.join("b"),
            "1",
            &names,
            &[busy(), run("empty", Some(0.0)), busy(), run("empty", None)],
        );
        let mut set = diff(&dir).unwrap();
        let all =
            [("busy", Some(0.0)), ("empty", None)].map(|(n, x)| (n.to_string(), labels(x, 0)));
        set.add_labels(&dir.0.join("a"), &dir.0.join("b"), &all.into())
            .unwrap();
        for rule in [
            "det_agreement_min = 0.9",
            "precision_min = 0.9",
            "class_precision_min = 0.9",
        ] {
            let name = rule.split(' ').next().unwrap();
            assert_eq!(failures(&gate(&set, rule)), [("empty", vec![name])]);
        }
    }

    #[test]
    fn tracking_rules_skip_a_clip_only_if_it_is_really_empty() {
        const RULES: &str = "idf1_min = 0.9\nidf1_decrease_max = 0.0\nid_switches_increase_max = 0";
        for (cand, expected) in [
            (None, vec![]),
            (Some(0.0), vec!["idf1_min", "idf1_decrease_max"]),
        ] {
            let runs = |x| [run("busy", Some(0.0)), run("empty", x)];
            let (dir, _) = compare(&["busy", "empty"], &runs(None), &runs(cand));
            let (a, b) = (dir.0.join("a"), dir.0.join("b"));
            for db in [&a, &b] {
                Connection::open(db)
                    .unwrap()
                    .execute_batch("UPDATE detections SET track_id = 1")
                    .unwrap();
            }
            let mut set = diff(&dir).unwrap();
            let all =
                [("busy", Some(0.0)), ("empty", None)].map(|(n, x)| (n.to_string(), labels(x, 0)));
            set.add_labels(&a, &b, &all.into()).unwrap();
            let result = gate(&set, RULES);
            let failed: Vec<_> = failures(&result)
                .into_iter()
                .flat_map(|(_, rules)| rules)
                .collect();
            assert_eq!(failed, expected);
        }
    }

    #[test]
    fn average_precision_rules_skip_a_clip_without_labeled_objects() {
        const RULES: &str = "map50_min = 0.9\nmap50_decrease_max = 0.0\nmap50_95_min = 0.9";
        let runs = || [run("busy", Some(0.0)), run("empty", None)];
        let (dir, _) = compare(&["busy", "empty"], &runs(), &runs());
        let (a, b) = (dir.0.join("a"), dir.0.join("b"));
        let passes = |objects: Option<f32>| {
            let mut set = diff(&dir).unwrap();
            let all = [("busy", Some(0.0)), ("empty", objects)]
                .map(|(n, x)| (n.to_string(), labels(x, 0)));
            set.add_labels(&a, &b, &all.into()).unwrap();
            gate(&set, RULES).passed
        };
        assert!(
            !passes(None),
            "every score is the same, so no clip has data"
        );
        for db in [&a, &b] {
            let sql = "UPDATE detections SET score = 0.9 - frame_idx * 0.1";
            Connection::open(db).unwrap().execute_batch(sql).unwrap();
        }
        assert!(passes(None));
        assert!(!passes(Some(0.0)), "both runs missed what's there");
    }

    #[test]
    fn value_rules_skip_a_clip_whose_answers_are_only_numbers() {
        let runs = || [run("a", None), run("b", None)];
        let (dir, mut set) = compare(&["a", "b"], &runs(), &runs());
        let answers = |value: Value| Answers {
            frames: [(0, serde_json::json!({ "x": value }))].into(),
        };
        let all = |a: Value, b: Value| {
            BTreeMap::from([("a".to_string(), answers(a)), ("b".to_string(), answers(b))])
        };
        let mut failed = |all| {
            set.add_answers(&dir.0.join("a"), &dir.0.join("b"), &all)
                .unwrap();
            let result = gate(&set, "answer_value_recall_decrease_max = 0.0");
            failures(&result)
                .into_iter()
                .map(|(clip, _)| clip.to_string())
                .collect::<Vec<_>>()
        };
        assert!(failed(all(true.into(), 3.into())).is_empty());
        assert_eq!(failed(all(4.into(), 3.into())), ["a", "b"]);
    }

    #[test]
    fn answer_values_are_added_up_over_clips_and_repeats() {
        let names = ["street", "plaza"];
        let dir = TempDir::new();
        let clips = || names.map(|n| run(n, None));
        save(&dir.0.join("a"), "1", &names, &clips());
        // Two repeats of each clip.
        save(
            &dir.0.join("b"),
            "1",
            &names,
            &names
                .repeat(2)
                .iter()
                .map(|n| run(n, None))
                .collect::<Vec<_>>(),
        );
        // The baseline always sees the car. The candidate doesn't in the plaza, and in the street
        // only its latest repeat does.
        for (db, sees_car) in [
            ("a", "TRUE"),
            ("b", "video_sha256 = 'street' AND created_at LIKE '%-002'"),
        ] {
            let sql = format!(
                "INSERT INTO vlm_events (run_id, event_id, frame_start_idx, frame_end_idx, stream_ts_ms, ttft_ms, total_ms, event_type, text, structured_json)
                 SELECT run_id, run_id || frame_idx, frame_idx, frame_idx, 0, 1, 1, 'alert', json, json FROM (
                     SELECT run_id, frame_idx, '{{\"car\": ' || ({sees_car}) || ', \"bike\": false}}' AS json
                     FROM frame_events JOIN runs USING (run_id))"
            );
            Connection::open(dir.0.join(db))
                .unwrap()
                .execute_batch(&sql)
                .unwrap();
        }
        let mut set = diff(&dir).unwrap();
        // Four frames of the street have answers, but only one of the plaza.
        let want = |n: i64| Answers {
            frames: (0..n)
                .map(|i| (i, serde_json::json!({ "car": true, "bike": false })))
                .collect(),
        };
        let all = BTreeMap::from([
            ("street".to_string(), want(4)),
            ("plaza".to_string(), want(1)),
        ]);
        set.add_answers(&dir.0.join("a"), &dir.0.join("b"), &all)
            .unwrap();

        let values = set.values();
        let rows: Vec<_> = values
            .iter()
            .map(|v| {
                (
                    v.total.field.as_str(),
                    v.total.baseline,
                    v.total.candidate,
                    v.total.frames,
                )
            })
            .collect();
        assert_eq!(rows, [("car", 1.0, 0.4, 5), ("bike", 1.0, 1.0, 5)]);
        let drop = ClipDrop {
            clip: "plaza".to_string(),
            baseline: 1.0,
            candidate: 0.0,
        };
        assert_eq!(values[0].biggest_drop, Some(drop));
        assert_eq!(values[1].biggest_drop, None);
    }

    #[test]
    fn warnings_name_their_clips_unless_they_apply_to_all() {
        let (_dir, mut set) = compare(
            &["a", "b"],
            &[run("a", None), run("b", None)],
            &[run("a", None), run("b", None)],
        );
        for c in &mut set.clips {
            c.diff.warnings = vec!["everywhere".to_string()];
        }
        set.clips[1].diff.warnings.push("here".to_string());
        assert_eq!(
            set.warnings(),
            [(vec![], "everywhere"), (vec!["b"], "here")]
        );
    }

    #[test]
    fn label_and_answer_files_are_found_by_clip_name() {
        let dir = TempDir::new();
        let write = |name: &str, text: &str| std::fs::write(dir.0.join(name), text).unwrap();
        // Class 1 is a person and class 3 a car.
        write("a.txt", "1,1,0,0,9,9,1,1,1\n");
        write("b.v2.txt", "1,1,0,0,9,9,1,3,1\n");
        write("b.v2.jsonl", "{\"frame_idx\": 0, \"answer\": \"yes\"}\n");
        let clips = ["a", "b.v2", "c"];
        let rename = |from: &str| [(from.to_string(), "x".to_string())];

        // Only one of the clips has each class.
        let labels = load_clip_labels(&dir.0, &clips, None, &rename("car")).unwrap();
        assert_eq!(labels.keys().collect::<Vec<_>>(), ["a", "b.v2"]);
        assert!(labels["a"].classes.contains("person") && labels["b.v2"].classes.contains("x"));
        let err = load_clip_labels(&dir.0, &clips, None, &rename("cra"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("cra") && err.contains("person"), "{err}");
        assert_eq!(load_clip_answers(&dir.0, &clips).unwrap().len(), 1);

        assert!(
            load_clip_answers(&dir.0, &["c"])
                .unwrap_err()
                .to_string()
                .contains("matches a clip")
        );
        let file = load_clip_labels(&dir.0.join("a.txt"), &clips, None, &[]).unwrap_err();
        assert!(file.to_string().contains("must be a folder"));
        write("a.json", "{}");
        assert!(
            load_clip_labels(&dir.0, &clips, None, &[])
                .unwrap_err()
                .to_string()
                .contains("more than one")
        );
    }
}
