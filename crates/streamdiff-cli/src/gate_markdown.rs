//! The gate's result as Markdown, for a pull request comment or a CI job summary.

use crate::{
    QUALITY_NOT_CHECKED, check_notes, check_rows, fmt_runs, fmt_set_result, md_code, md_text,
    only_overall_rules, overall_notes, overall_rows, set_values_markdown, set_warnings,
    setup_markdown,
};
use streamdiff_core::{DiffReport, GateCheck, OverallCheck, SetDiff, SetGate};

pub fn gate_markdown(set: &SetDiff, result: &SetGate) -> String {
    let mut out = format!(
        "### `streamdiff` gate: {}\n\n",
        if result.passed { "PASS" } else { "FAIL" }
    );
    let is_set = set.single().is_none();
    let no_rules = result
        .clips
        .iter()
        .any(|c| !c.passed && c.checks.iter().all(|c| c.passed));
    if no_rules {
        out += "The rules file sets no thresholds.\n\n";
    } else if is_set {
        out += &format!("{}.\n\n", fmt_set_result(result));
    }

    if !no_rules && !result.quality_checked {
        out += &format!("> **Warning:** {}\n\n", md_text(QUALITY_NOT_CHECKED));
    }
    let warnings = set
        .single()
        .map_or_else(|| set_warnings(set), |report| report.warnings.clone());
    for w in warnings {
        out += &format!("> **Warning:** {}\n\n", md_text(&w));
    }
    let first = &set.clips[0].diff;
    for (side, run) in [
        ("Baseline", &first.baseline),
        ("Candidate", &first.candidate),
    ] {
        let model = md_code(&format!("{} {}", run.model_name, run.model_version));
        out += &format!(
            "- **{side}:** {model} (`{}`, `{}`{})\n",
            run.runtime,
            run.clock_mode,
            fmt_runs(run)
        );
    }
    out += "\n";
    out += &setup_markdown(first);
    if !is_set {
        return out + &checks_markdown(&result.clips[0].checks, first, result.quality_checked);
    }

    if !result.overall.is_empty() {
        out += &overall_markdown(&result.overall);
    }
    out += "| Clip | Result | Failed rules |\n|---|---|---|\n";
    for gate in &result.clips {
        let failed: Vec<String> = gate
            .checks
            .iter()
            .filter(|c| !c.passed)
            .map(|c| md_code(&c.rule))
            .collect();
        let status = match gate.passed {
            true if gate.checks.iter().any(|c| c.within_noise) => "PASS (within noise)",
            true if only_overall_rules(result) => "no rules of its own",
            true => "PASS",
            false => "**FAIL**",
        };
        out += &format!(
            "| {} | {status} | {} |\n",
            md_code(gate.clip.as_deref().unwrap_or("-")),
            failed.join(", ")
        );
    }
    for m in &result.missing_clips {
        out += &format!("| {} | **FAIL** | missing |\n", md_code(&m.clip));
    }
    out += &set_values_markdown(set);
    for (gate, clip) in result.clips.iter().zip(&set.clips) {
        // A pass within noise needs explaining too.
        if gate.checks.iter().any(|c| !c.passed || c.within_noise) {
            out += &format!(
                "\n<details>\n<summary>Clip {}</summary>\n\n{}\n</details>\n",
                md_text(gate.clip.as_deref().unwrap_or("-")),
                checks_markdown(&gate.checks, &clip.diff, result.quality_checked)
            );
        }
    }
    out
}

fn overall_markdown(checks: &[OverallCheck]) -> String {
    let mut out = "#### All Clips Together\n\n".to_string();
    out += "| Rule | Baseline | Actual | Limit | Mistakes | Change | Result |\n|---|---:|---:|---:|---:|---:|---|\n";
    for [
        rule,
        baseline,
        actual,
        limit,
        mistakes,
        change,
        status,
        worst,
    ] in overall_rows(checks)
    {
        let status = status.replacen("FAIL", "**FAIL**", 1);
        let worst = if worst.is_empty() {
            worst
        } else {
            format!(", worst: {}", md_code(&worst))
        };
        out += &format!(
            "| {} | {baseline} | {actual} | {limit} | {mistakes} | {change} | {status}{worst} |\n",
            md_code(&rule)
        );
    }
    for note in overall_notes(checks) {
        out += &format!("\n{}\n", md_text(&note));
    }
    out + "\n#### Each Clip\n\n"
}

fn checks_markdown(checks: &[GateCheck], report: &DiffReport, quality_checked: bool) -> String {
    let (rows, hidden) = check_rows(checks);
    let mut out = String::new();
    if !rows.is_empty() {
        out += "| Rule | Baseline | Actual | Limit | Result |\n|---|---:|---:|---:|---|\n";
        for [rule, baseline, actual, limit, status, worst] in rows {
            let status = status.replacen("FAIL", "**FAIL**", 1);
            let worst = if worst.is_empty() {
                worst
            } else {
                format!(", worst: {}", md_code(&worst))
            };
            out += &format!(
                "| {} | {baseline} | {actual} | {limit} | {status}{worst} |\n",
                md_code(&rule)
            );
        }
        out += "\n";
    }
    if hidden > 0 {
        out += &format!("{hidden} built-in checks passed.\n");
    }
    for note in check_notes(checks, report, quality_checked) {
        // Each line on its own, since Markdown joins them.
        for line in note.lines() {
            out += &format!("\n{}\n", md_text(line));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use streamdiff_core::store::StoreWriter;
    use streamdiff_core::{
        Answers, FrameEvent, GateThresholds, OverallThresholds, RunMeta, VlmEvent, VlmMatch,
        compute_set_diff, evaluate_set_gate,
    };

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("streamdiff-cli-{}-{name}", std::process::id()));
            std::fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Saves a run of 10 frames for each clip, that says whether there's a car.
    fn save(path: &Path, version: &str, clips: &[(Option<&str>, bool)]) {
        for (i, (clip, car)) in clips.iter().enumerate() {
            let run_id = format!("{version}-{i}");
            let store = StoreWriter::open(path).unwrap();
            store
                .write_run(RunMeta {
                    run_id: run_id.clone(),
                    model_name: "vlm".to_string(),
                    model_version: version.to_string(),
                    runtime: "test".to_string(),
                    clock_mode: "deterministic".to_string(),
                    video_uri: "v".to_string(),
                    video_sha256: clip.unwrap_or("video").to_string(),
                    source_width: 100,
                    source_height: 100,
                    frame_width: 100,
                    frame_height: 100,
                    hardware_info: "hw".to_string(),
                    config_json:
                        serde_json::json!({ "runner": { "prompt": format!("a|{version}") } })
                            .to_string(),
                    created_at: i.to_string(),
                    tool_version: "test".to_string(),
                    build_profile: "release".to_string(),
                    model_sha256: None,
                    group_id: "g".to_string(),
                    clip: clip.map(str::to_string),
                })
                .unwrap();
            for frame_idx in 0..10 {
                store
                    .write_frame(FrameEvent {
                        run_id: run_id.clone(),
                        frame_idx,
                        stream_ts_ms: frame_idx as f64 * 100.0,
                        start_ts_ms: 0.0,
                        end_ts_ms: 10.0,
                        latency_ms: Some(10.0),
                        dropped: false,
                        deadline_missed: false,
                    })
                    .unwrap();
                let text = format!("{{\"car\": {car}}}");
                let event = VlmEvent {
                    run_id: run_id.clone(),
                    event_id: frame_idx.to_string(),
                    frame_start_idx: frame_idx,
                    frame_end_idx: frame_idx,
                    stream_ts_ms: 0.0,
                    ttft_ms: 1.0,
                    total_ms: 2.0,
                    event_type: "alert".to_string(),
                    structured_json: Some(text.clone()),
                    text,
                    tokens_out: None,
                    tokens_in: None,
                    cached_tokens: None,
                };
                store.write_vlm_events(vec![event]).unwrap();
            }
            store.finish().unwrap();
        }
    }

    type Clips<'a> = &'a [(Option<&'a str>, bool)];

    /// Every frame should say there's a car.
    fn report(name: &str, base: Clips, cand: Clips, rules: &GateThresholds) -> String {
        overall_report(name, base, cand, rules, &OverallThresholds::default())
    }

    fn overall_report(
        name: &str,
        base: Clips,
        cand: Clips,
        rules: &GateThresholds,
        overall: &OverallThresholds,
    ) -> String {
        let dir = TempDir::new(name);
        let (a, b) = (dir.0.join("a"), dir.0.join("b"));
        save(&a, "v1", base);
        save(&b, "v2", cand);
        let mut set = compute_set_diff(&a, &b, 1000.0, &VlmMatch::default(), &[]).unwrap();
        let answers = Answers {
            frames: (0..10)
                .map(|i| (i, serde_json::json!({ "car": true })))
                .collect(),
        };
        let all: BTreeMap<_, _> = base
            .iter()
            .map(|(c, _)| (c.unwrap_or_default().to_string(), answers.clone()))
            .collect();
        set.add_answers(&a, &b, &all).unwrap();
        gate_markdown(&set, &evaluate_set_gate(&set, rules, overall))
    }

    fn rules() -> GateThresholds {
        GateThresholds {
            answer_accuracy_min: Some(0.9),
            answer_value_recall_min: Some(0.5),
            latency_p95_pct_increase: Some(15.0),
            ..Default::default()
        }
    }

    fn assert_has(text: &str, parts: &[&str]) {
        for part in parts {
            assert!(text.contains(part), "missing {part:?} in:\n{text}");
        }
    }

    #[test]
    fn a_single_video_shows_its_rules_and_what_to_do() {
        let text = report("single-fail", &[(None, true)], &[(None, false)], &rules());
        assert!(text.starts_with("### `streamdiff` gate: FAIL\n"), "{text}");
        assert_has(
            &text,
            &[
                "- **Baseline:** `vlm v1` (`test`, `deterministic`)",
                "| `runner.prompt` | `a\\|v1` | `a\\|v2` |",
                "| Rule | Baseline | Actual | Limit | Result |\n|---|---:|---:|---:|---|",
                "| `answer_accuracy_min` | 1.000 | 0.000 | 0.900 | **FAIL** |",
                "| `answer_value_recall_min` | 1.000 | 0.000 | 0.500 | **FAIL**, worst: `car = true, 10 frames` |",
                "| `latency_p95_pct_increase` | - | 0.000 | 15.000 | PASS |",
                "built-in checks passed",
                "Quality scores rest on: 10 VLM answers compared, 10 frames with expected answers.",
            ],
        );
        let text = report("single-pass", &[(None, true)], &[(None, true)], &rules());
        assert!(
            text.starts_with("### `streamdiff` gate: PASS\n") && !text.contains("FAIL"),
            "{text}"
        );
    }

    #[test]
    fn rules_that_ignore_quality_say_so() {
        let speed = GateThresholds {
            latency_p95_pct_increase: Some(15.0),
            ..Default::default()
        };
        let (street, plaza) = ((Some("street"), false), (Some("plaza"), false));
        for (name, clips) in [
            ("speed-single", &[(None, false)][..]),
            ("speed-set", &[street, plaza][..]),
        ] {
            let text = report(name, clips, clips, &speed);
            assert_has(
                &text,
                &["gate: PASS", "> **Warning:** Quality wasn't checked."],
            );
            assert!(!text.contains("Quality scores rest on"), "{text}");
            let text = report(&format!("{name}-quality"), clips, clips, &rules());
            assert!(!text.contains("Quality wasn't checked"), "{text}");
        }
    }

    #[test]
    fn a_set_lists_every_clip_and_folds_away_the_failed_ones() {
        let clips = |plaza| [(Some("street"), true), (Some("pla|za <1>"), plaza)];
        let text = report("set-fail", &clips(true), &clips(false), &rules());
        assert!(
            text.starts_with("### `streamdiff` gate: FAIL\n\n1 of 2 clips passed.\n"),
            "{text}"
        );
        assert_has(
            &text,
            &[
                "| Clip | Result | Failed rules |\n|---|---|---|",
                "| `street` | PASS |  |",
                "| `pla\\|za <1>` | **FAIL** | `answer_accuracy_min`, `answer_value_recall_min` |",
                "| `car = true` | 100.0% | 50.0% | 20 | pla\\|za &lt;1> (100.0% -> 0.0%) |",
                // The blank line makes GitHub format what's inside.
                "<details>\n<summary>Clip pla|za &lt;1></summary>\n\n| Rule |",
                "</details>",
            ],
        );
        assert_eq!(text.matches("<details>").count(), 1, "{text}");
    }

    #[test]
    fn overall_rules_show_mistakes_and_change_over_all_clips() {
        let names = ["a", "b", "c", "d", "e"];
        let clips = |bad: usize| -> Vec<_> {
            names
                .iter()
                .enumerate()
                .map(|(i, n)| (Some(*n), i >= bad))
                .collect()
        };
        let overall = OverallThresholds {
            answer_accuracy_min: Some(0.5),
            answer_value_recall_decrease_max: Some(0.1),
            ..Default::default()
        };
        let text = overall_report(
            "overall",
            &clips(0),
            &clips(1),
            &GateThresholds::default(),
            &overall,
        );
        assert!(
            text.starts_with("### `streamdiff` gate: FAIL\n\n1 of 2 overall rules passed.\n"),
            "{text}"
        );
        assert_has(
            &text,
            &[
                "| `answer_accuracy_min` | 1.000 | 0.800 | 0.500 | 0 -> 10 of 50 | -20.0 points (",
                " to +0.0) | PASS |",
                "| `answer_value_recall_decrease_max` | 1.000 | 0.200 | 0.100 | 0 -> 10 of 50 |",
                "**FAIL**, worst: `car = true, 50 frames` |",
                "Too close to call: with other clips like these, answer_value_recall_decrease_max could",
                // It has no rules, so it didn't really pass.
                "| `a` | no rules of its own |  |",
            ],
        );
        assert!(!text.contains("Quality wasn't checked"), "{text}");
        // Both kinds of rules at once.
        let text = overall_report("overall-both", &clips(0), &clips(1), &rules(), &overall);
        assert_has(
            &text,
            &[
                "4 of 5 clips passed, 1 of 2 overall rules passed.",
                "| `b` | PASS |",
            ],
        );
    }

    #[test]
    fn missing_clips_and_empty_rules_are_failures() {
        let (street, plaza) = ((Some("street"), true), (Some("plaza"), true));
        let text = report("set-missing", &[street, plaza], &[street], &rules());
        assert_has(
            &text,
            &[
                "gate: FAIL",
                "1 of 2 clips passed",
                "| `plaza` | **FAIL** | missing |",
                "> **Warning:** clip plaza",
            ],
        );
        for (name, clips) in [
            ("empty-single", &[(None, true)][..]),
            ("empty-set", &[street, plaza][..]),
        ] {
            let text = report(name, clips, clips, &GateThresholds::default());
            assert_has(&text, &["gate: FAIL", "The rules file sets no thresholds."]);
            assert!(!text.contains("Quality wasn't checked"), "{text}");
        }
    }
}
