mod gate_markdown;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use streamdiff_core::{
    Accuracy, AccuracyReport, AnswerReport, Answers, BUILD_PROFILE, Clip, DiffReport, EvalConfig,
    GateCheck, GateConfig, IdSwitch, Labels, MIN_CLIPS_FOR_RANGE, MIN_RUNS, MetricDelta, Noise,
    OverallCheck, QueryTable, RunStats, RunSummary, SetDiff, SetGate, SetValueRecall, SetupChange,
    TOOL_VERSION, Tally, ValueRecall, VlmMatch, WrongAnswer, compute_set_diff, evaluate_set_gate,
    hide_passwords, load_clip_answers, load_clip_labels, mark_starting, run_eval, run_query,
    run_query_rounded,
};

#[derive(Parser)]
#[command(
    name = "streamdiff",
    version = TOOL_VERSION,
    about = "Streaming regression and model-vs-model diffing harness for video perception"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a model or stub against a video/RTSP stream and write a .duckdb artifact
    Run {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Override video URI from config
        #[arg(long)]
        video: Option<String>,
        /// Override model version from config
        #[arg(long)]
        model_version: Option<String>,
        /// Override max_frames (measured frames after warmup) from config
        #[arg(long)]
        max_frames: Option<u64>,
        /// Override warmup_frames from config (unrecorded warmup before timing starts)
        #[arg(long)]
        warmup_frames: Option<u64>,
        /// Run this many times, so diff and gate can tell a real latency change from noise
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        repeat: u32,
        /// Add to the latest runs in the output file instead of starting a new set
        #[arg(long)]
        append: bool,
    },
    /// Compare baseline and candidate .duckdb run files
    Diff {
        baseline: PathBuf,
        candidate: PathBuf,
        /// Tumbling window size (e.g. 500ms, 1s, 5s)
        #[arg(long, default_value = "1s")]
        window: String,
        /// For a set of clips, show this one in full instead of a summary (repeatable)
        #[arg(long = "clip", value_name = "NAME")]
        clips: Vec<String>,
        #[command(flatten)]
        vlm: VlmArgs,
        /// Only count this class in det_agreement, its breakdown and worst frames (repeatable)
        #[arg(long = "det-class", value_name = "CLASS")]
        det_classes: Vec<String>,
        #[command(flatten)]
        labels: LabelArgs,
        #[arg(long, value_enum, default_value_t = OutputFormat::Table)]
        format: OutputFormat,
    },
    /// Evaluate regression thresholds and exit non-zero on failure
    Gate {
        baseline: PathBuf,
        candidate: PathBuf,
        #[arg(long)]
        rules: PathBuf,
        #[arg(long, default_value = "1s")]
        window: String,
        #[command(flatten)]
        vlm: VlmArgs,
        /// Only count this class in det_agreement, its breakdown and worst frames (repeatable)
        #[arg(long = "det-class", value_name = "CLASS")]
        det_classes: Vec<String>,
        #[command(flatten)]
        labels: LabelArgs,
        #[arg(long, value_enum, default_value_t = OutputFormat::Table)]
        format: OutputFormat,
    },
    /// Run ad-hoc SQL directly against a .duckdb run file
    Query {
        db: PathBuf,
        sql: String,
        #[arg(long, value_enum, default_value_t = QueryFormat::Table)]
        format: QueryFormat,
    },
}

#[derive(Args)]
struct VlmArgs {
    /// Score both runs against the right VLM answers: JSON Lines with frame_idx and answer.
    /// For a set of clips, a folder with NAME.jsonl for each clip
    #[arg(long, value_name = "PATH")]
    answers: Option<PathBuf>,
    /// VLM JSON field to leave out of the scores, e.g. free text (repeatable, dotted path)
    #[arg(long = "ignore-vlm-field", value_name = "FIELD")]
    ignore_vlm_fields: Vec<String>,
    /// Count numbers in this VLM field as equal if they're at most N apart (repeatable)
    #[arg(long = "vlm-tolerance", value_name = "FIELD=N", value_parser = parse_tolerance)]
    vlm_tolerances: Vec<(String, f64)>,
    /// Ignore the order of the list in this VLM field (repeatable)
    #[arg(long = "vlm-any-order", value_name = "FIELD")]
    vlm_any_order: Vec<String>,
    /// Ignore upper and lower case in VLM answers
    #[arg(long)]
    vlm_ignore_case: bool,
}

impl VlmArgs {
    fn matching(&self) -> VlmMatch {
        VlmMatch {
            ignore_fields: self.ignore_vlm_fields.clone(),
            tolerances: self.vlm_tolerances.clone(),
            any_order: self.vlm_any_order.clone(),
            ignore_case: self.vlm_ignore_case,
        }
    }
}

fn parse_tolerance(raw: &str) -> Result<(String, f64), String> {
    raw.rsplit_once('=')
        .and_then(|(field, n)| Some((field, n.trim().parse::<f64>().ok()?)))
        .filter(|(field, n)| !field.is_empty() && n.is_finite() && *n >= 0.0)
        .map(|(field, n)| (field.to_string(), n))
        .ok_or_else(|| "expected FIELD=N, where N is 0 or more".to_string())
}

#[derive(Args)]
struct LabelArgs {
    /// Score both runs against labels: COCO JSON, or MOTChallenge gt.txt. For a set of clips, a
    /// folder with NAME.json or NAME.txt for each clip
    #[arg(long, value_name = "PATH")]
    labels: Option<PathBuf>,
    /// Match a label class to the model's name for it, e.g. pedestrian=person (repeatable)
    #[arg(long = "label-class", value_name = "LABEL=NAME", requires = "labels", value_parser = parse_rename)]
    label_classes: Vec<(String, String)>,
    /// Number the labels use for the video's first frame [default: 1 for MOT, 0 for COCO frame_id]
    #[arg(long, value_name = "N", requires = "labels")]
    labels_start: Option<i64>,
}

fn parse_rename(raw: &str) -> Result<(String, String), String> {
    match raw.split_once('=') {
        Some((from, to)) if !from.is_empty() && !to.is_empty() => {
            Ok((from.to_string(), to.to_string()))
        }
        _ => Err("expected LABEL=NAME".to_string()),
    }
}

#[derive(Copy, Clone, ValueEnum)]
enum OutputFormat {
    Table,
    Json,
    Markdown,
}

#[derive(Copy, Clone, ValueEnum)]
enum QueryFormat {
    Table,
    Json,
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    match real_main() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {}", hide_passwords(&format!("{err:#}")));
            ExitCode::from(2)
        }
    }
}

fn real_main() -> Result<ExitCode> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Run {
            config,
            out,
            video,
            model_version,
            max_frames,
            warmup_frames,
            repeat,
            append,
        } => {
            // Before anything can fail, so a gate after a failed run can't judge older results.
            if !append {
                mark_starting(&out)?;
            }
            let mut cfg = EvalConfig::from_path(&config)?;
            if let Some(v) = video {
                if !cfg.clips.is_empty() {
                    bail!("--video can't replace the [[clips]] in the config");
                }
                cfg.video_uri = v;
            }
            if let Some(ver) = model_version {
                cfg.model.version = ver;
            }
            if let Some(max) = max_frames {
                cfg.max_frames = Some(max);
            }
            if let Some(w) = warmup_frames {
                cfg.warmup_frames = w;
            }
            if BUILD_PROFILE == "debug" {
                eprintln!(
                    "warning: this is a debug build of streamdiff, so latency will be higher than normal; build with --release"
                );
            }
            cfg.check_clips()?;
            let clips: Vec<Option<&Clip>> = if cfg.clips.is_empty() {
                vec![None]
            } else {
                cfg.clips.iter().map(Some).collect()
            };
            let mut p95s = vec![Vec::new(); clips.len()];
            for i in 0..repeat {
                for (j, clip) in clips.iter().enumerate() {
                    let mut heading = Vec::new();
                    if repeat > 1 {
                        heading.push(format!("{}/{repeat}", i + 1));
                    }
                    if let Some(clip) = clip {
                        heading.push(format!("clip {} ({} of {})", clip.name, j + 1, clips.len()));
                    }
                    if !heading.is_empty() {
                        println!("[{}]", heading.join(", "));
                    }
                    let summary = run_eval(&cfg, *clip, &out, append || i > 0 || j > 0);
                    let summary = match clip {
                        Some(c) => summary.with_context(|| format!("clip '{}' failed", c.name))?,
                        None => summary?,
                    };
                    print_run_summary(&summary);
                    p95s[j].push(summary.latency_p95_ms);
                }
            }
            if repeat > 1 {
                for (clip, p95s) in clips.iter().zip(&p95s) {
                    let min = p95s.iter().copied().fold(f64::INFINITY, f64::min);
                    let max = p95s.iter().copied().fold(0.0, f64::max);
                    let name = clip.map_or(String::new(), |c| format!("{}: ", c.name));
                    println!("{name}{repeat} runs, latency p95 from {min:.2}ms to {max:.2}ms");
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Diff {
            baseline,
            candidate,
            window,
            clips,
            vlm,
            det_classes,
            labels,
            format,
        } => {
            let mut set = compare(&baseline, &candidate, &window, &vlm, &det_classes, &labels)?;
            if !clips.is_empty() {
                let known = set.names().join(", ");
                if let Some(name) = clips.iter().find(|c| !set.names().contains(&c.as_str())) {
                    bail!(
                        "there's no clip called '{name}' to compare; the clips are: {}",
                        if known.is_empty() { "none" } else { &known }
                    );
                }
                set.clips
                    .retain(|c| c.clip.as_ref().is_some_and(|name| clips.contains(name)));
            }
            match (format, set.single()) {
                (OutputFormat::Table, Some(report)) => print_diff_table(report),
                (OutputFormat::Markdown, Some(report)) => print_diff_markdown(report),
                (OutputFormat::Json, Some(report)) => {
                    println!("{}", serde_json::to_string_pretty(report)?);
                }
                (OutputFormat::Json, None) => {
                    println!("{}", serde_json::to_string_pretty(&set_json(&set))?);
                }
                (OutputFormat::Table, None) if !clips.is_empty() => {
                    for c in &set.clips {
                        println!("=== clip {} ===", c.clip.as_deref().unwrap_or("-"));
                        print_diff_table(&c.diff);
                        println!();
                    }
                }
                (OutputFormat::Markdown, None) if !clips.is_empty() => {
                    for c in &set.clips {
                        println!("## Clip `{}`\n", c.clip.as_deref().unwrap_or("-"));
                        print_diff_markdown(&c.diff);
                        println!();
                    }
                }
                (OutputFormat::Table, None) => print_set_table(&set),
                (OutputFormat::Markdown, None) => print_set_markdown(&set),
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Gate {
            baseline,
            candidate,
            rules,
            window,
            vlm,
            det_classes,
            labels,
            format,
        } => {
            let gate_cfg = GateConfig::from_path(&rules)?;
            let set = compare(&baseline, &candidate, &window, &vlm, &det_classes, &labels)?;
            if set.single().is_some() && gate_cfg.overall.has_rules() {
                bail!(
                    "[overall] rules are for sets of clips, but these runs have a single video; put the rules in [thresholds]"
                );
            }
            let result = evaluate_set_gate(&set, &gate_cfg.thresholds, &gate_cfg.overall);

            match (format, set.single()) {
                (OutputFormat::Json, Some(report)) => {
                    let gate = serde_json::json!({
                        "passed": result.passed,
                        "quality_checked": result.quality_checked,
                        "checks": result.clips[0].checks,
                    });
                    let payload = serde_json::json!({ "gate": gate, "diff": report });
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                }
                (OutputFormat::Json, None) => {
                    let payload = serde_json::json!({ "gate": result, "diff": set_json(&set) });
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                }
                (OutputFormat::Markdown, _) => {
                    print!("{}", gate_markdown::gate_markdown(&set, &result))
                }
                (OutputFormat::Table, Some(report)) => {
                    for w in &report.warnings {
                        eprintln!("warning: {w}");
                    }
                    print_checks(&result.clips[0].checks, report, result.quality_checked);
                    if !result.passed && result.clips[0].checks.iter().all(|c| c.passed) {
                        println!("FAIL: the rules file sets no thresholds");
                    } else if !result.quality_checked {
                        println!("\n{QUALITY_NOT_CHECKED}");
                    }
                }
                (OutputFormat::Table, None) => print_set_gate(&set, &result),
            }

            if result.passed {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(1))
            }
        }
        Commands::Query { db, sql, format } => {
            match format {
                QueryFormat::Table => print_query_table(&run_query_rounded(&db, &sql, 4)?),
                QueryFormat::Json => {
                    println!("{}", serde_json::to_string_pretty(&run_query(&db, &sql)?)?)
                }
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}

/// Compares two files, scoring them against labels and answers if there are any.
fn compare(
    baseline: &Path,
    candidate: &Path,
    window: &str,
    vlm: &VlmArgs,
    det_classes: &[String],
    labels: &LabelArgs,
) -> Result<SetDiff> {
    let window_ms = parse_duration_ms(window)?;
    let mut set = compute_set_diff(baseline, candidate, window_ms, &vlm.matching(), det_classes)?;
    if set.single().is_some() {
        let report = &mut set.clips[0].diff;
        if let Some(path) = &labels.labels {
            let labels = Labels::load(path, labels.labels_start, &labels.label_classes)?;
            report.add_labels(baseline, candidate, &labels)?;
        }
        if let Some(path) = &vlm.answers {
            report.add_answers(baseline, candidate, &Answers::load(path)?)?;
        }
        return Ok(set);
    }
    if let Some(dir) = &labels.labels {
        let labels = load_clip_labels(
            dir,
            &set.names(),
            labels.labels_start,
            &labels.label_classes,
        )?;
        set.add_labels(baseline, candidate, &labels)?;
    }
    if let Some(dir) = &vlm.answers {
        let answers = load_clip_answers(dir, &set.names())?;
        set.add_answers(baseline, candidate, &answers)?;
    }
    Ok(set)
}

/// The rules to show, as rule, baseline, actual, limit, status and worst part, and how many built-in checks are left out because they passed.
fn check_rows(checks: &[GateCheck]) -> (Vec<[String; 6]>, usize) {
    let shown: Vec<&GateCheck> = checks.iter().filter(|c| !c.built_in || !c.passed).collect();
    let rows = shown.iter().map(|c| {
        // For change rules (`*_decrease_max`, `*_increase*`), `baseline` is the reference score,
        // not a value comparable to `limit`.
        let is_change = c.rule.ends_with("_decrease_max")
            || c.rule.ends_with("_increase_max")
            || c.rule.ends_with("_increase");
        let baseline_fails = !is_change
            && c.baseline.is_some_and(|b| {
                if c.rule.ends_with("_min") {
                    b < c.limit
                } else {
                    b > c.limit
                }
            });
        let status = match (c.passed, c.actual) {
            (true, _) if c.nothing_to_check => "PASS (nothing to check)",
            (true, _) if c.within_noise => "PASS (within noise)",
            (true, _) => "PASS",
            (false, _) if c.within_noise => "FAIL (within noise)",
            (false, Some(_)) if baseline_fails => "FAIL (baseline fails too)",
            (false, Some(_)) => "FAIL",
            (false, None) => "FAIL (no data)",
        };
        let worst = c.worst.as_deref().map_or(String::new(), shorten);
        let actual = fmt_opt(c.actual, |v| fmt_actual(v, c.limit));
        let baseline = fmt_opt(c.baseline, |v| format!("{v:.3}"));
        [
            c.rule.clone(),
            baseline,
            actual,
            format!("{:.3}", c.limit),
            status.to_string(),
            worst,
        ]
    });
    (rows.collect(), checks.len() - shown.len())
}

/// Prints `actual` to 3 decimals, or more when rounding would hide that it differs from `limit`.
fn fmt_actual(actual: f64, limit: f64) -> String {
    let short = format!("{actual:.3}");
    if short != format!("{limit:.3}") || actual == limit {
        return short;
    }
    for decimals in 4..=6 {
        let more = format!("{actual:.decimals$}");
        if more != format!("{limit:.decimals$}") {
            return more;
        }
    }
    format!("{actual:.6}")
}

/// Rules over all the clips: rule, baseline, actual, limit, mistakes, change, status and worst part.
fn overall_rows(checks: &[OverallCheck]) -> Vec<[String; 8]> {
    let rows = checks.iter().filter_map(|c| {
        let [rule, baseline, actual, limit, status, worst] =
            check_rows(std::slice::from_ref(&c.check)).0.pop()?;
        Some([
            rule,
            baseline,
            actual,
            limit,
            fmt_mistakes(c),
            fmt_change(c),
            status,
            worst,
        ])
    });
    rows.collect()
}

/// `36 -> 64 of 85`, or `3 of 40 -> 5 of 38` if the two sides have different totals.
fn fmt_mistakes(c: &OverallCheck) -> String {
    // Repeats are averaged, so these aren't always whole numbers.
    let number = |v: f64| format!("{}", (v * 10.0).round() / 10.0);
    let wrong = |t: &Tally| number(t.total - t.right);
    match (&c.baseline_count, &c.candidate_count) {
        (Some(b), Some(c)) if b.total == c.total => {
            format!("{} -> {} of {}", wrong(b), wrong(c), number(c.total))
        }
        (Some(b), Some(c)) => {
            format!(
                "{} of {} -> {} of {}",
                wrong(b),
                number(b.total),
                wrong(c),
                number(c.total)
            )
        }
        (None, Some(c)) => format!("{} of {}", wrong(c), number(c.total)),
        _ => "-".to_string(),
    }
}

/// `-3.1 points (-10.0 to +5.2)`
fn fmt_change(c: &OverallCheck) -> String {
    // Adding 0 turns -0.0 into 0.0.
    let points = |v: f64| format!("{:+.1}", (v * 1000.0).round() / 10.0 + 0.0);
    match (c.change, c.change_range) {
        (Some(change), Some([lo, hi])) => format!(
            "{} points ({} to {})",
            points(change),
            points(lo),
            points(hi)
        ),
        (Some(change), None) => format!("{} points", points(change)),
        _ => "-".to_string(),
    }
}

/// What to know about the rules over all the clips.
fn overall_notes(checks: &[OverallCheck]) -> Vec<String> {
    let mut notes = Vec::new();
    for c in checks.iter().filter(|c| !c.check.too_few.is_empty()) {
        let names: Vec<String> = c.check.too_few.iter().map(|n| shorten(n)).collect();
        notes.push(format!(
            "Too few to judge for {}: {}.",
            c.check.rule,
            names.join("; ")
        ));
    }
    if checks.iter().any(|c| c.change_range.is_some()) {
        notes.push(
            "The range is where the change lands in 95% of random draws of these clips. It treats every clip as independent, so it's too narrow if several show the same scene.".to_string()
        );
    } else if checks.iter().any(|c| c.change.is_some()) {
        notes.push(format!(
            "There's no range for the change, since that takes at least {MIN_CLIPS_FOR_RANGE} clips with data for the rule."
        ));
    }
    let too_close: Vec<&str> = checks
        .iter()
        .filter(|c| c.check.rule.ends_with("_decrease_max"))
        // The rule fails below this change.
        .filter(|c| {
            c.change_range
                .is_some_and(|[lo, hi]| lo < -c.check.limit && hi >= -c.check.limit)
        })
        .map(|c| c.check.rule.as_str())
        .collect();
    if !too_close.is_empty() {
        notes.push(format!(
            "Too close to call: with other clips like these, {} could have gone the other way. More clips would help.",
            too_close.join(", ")
        ));
    }
    for c in checks.iter().filter(|c| !c.check.passed) {
        match c.check.rule.as_str() {
            "all_clips_scored" => notes.push(format!(
                "These clips have nothing for some of the overall rules, so the totals would leave them out: {}. Check their labels or expected answers.",
                c.check.worst.as_deref().unwrap_or("-")
            )),
            "scored_frames_min" => notes.push(format!(
                "The overall scores rest on fewer than {} frames, which is too few to trust. Use more frames or labels, or set scored_frames_min in [overall].",
                c.check.limit
            )),
            _ => {}
        }
    }
    notes
}

/// Whether the rules file only has overall rules, so a clip that passes wasn't judged on its own.
fn only_overall_rules(result: &SetGate) -> bool {
    !result.overall.is_empty()
        && result
            .clips
            .iter()
            .flat_map(|c| &c.checks)
            .all(|c| c.built_in)
}

/// `5 of 8 clips passed, 2 of 4 overall rules failed`
fn fmt_set_result(result: &SetGate) -> String {
    let total = result.clips.len() + result.missing_clips.len();
    let passed = result.clips.iter().filter(|c| c.passed).count();
    let clips = if only_overall_rules(result) {
        let unusable = total - passed;
        (unusable > 0).then(|| format!("{unusable} of {total} clips can't be used"))
    } else {
        Some(format!("{passed} of {total} clips passed"))
    };
    let rules: Vec<_> = result
        .overall
        .iter()
        .filter(|c| !c.check.built_in || !c.check.passed)
        .collect();
    let good = rules.iter().filter(|c| c.check.passed).count();
    let overall =
        (!rules.is_empty()).then(|| format!("{good} of {} overall rules passed", rules.len()));
    clips
        .into_iter()
        .chain(overall)
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_overall(checks: &[OverallCheck]) {
    let mut rows = vec![
        [
            "ALL CLIPS",
            "BASELINE",
            "ACTUAL",
            "LIMIT",
            "MISTAKES",
            "CHANGE",
            "STATUS",
            "",
        ]
        .map(str::to_string),
    ];
    rows.extend(overall_rows(checks));
    let width = |i: usize| rows.iter().map(|r| r[i].chars().count()).max().unwrap_or(0);
    let widths: [usize; 6] = std::array::from_fn(width);
    println!();
    for [rule, cells @ .., status, worst] in &rows {
        let cells: Vec<String> = cells
            .iter()
            .zip(&widths[1..])
            .map(|(c, w)| format!("{c:>w$}"))
            .collect();
        let worst = if worst.is_empty() {
            String::new()
        } else {
            format!("  (worst: {worst})")
        };
        println!(
            "{rule:<width$}  {}  {status}{worst}",
            cells.join("  "),
            width = widths[0]
        );
    }
    for note in overall_notes(checks) {
        println!("\n{note}");
    }
}

fn print_checks(checks: &[GateCheck], report: &DiffReport, quality_checked: bool) {
    let (rows, hidden) = check_rows(checks);
    if !rows.is_empty() {
        let width = rows.iter().map(|r| r[0].len()).max().unwrap_or(0).max(28);
        println!(
            "{:<width$} {:>10} {:>10} {:>10}  STATUS",
            "RULE", "BASELINE", "ACTUAL", "LIMIT"
        );
        for [rule, baseline, actual, limit, status, worst] in rows {
            let worst = if worst.is_empty() {
                worst
            } else {
                format!("  (worst: {worst})")
            };
            println!("{rule:<width$} {baseline:>10} {actual:>10} {limit:>10}  {status}{worst}");
        }
    }
    if hidden > 0 {
        println!("{hidden} built-in checks passed. To list them, use --format json.");
    }
    for note in check_notes(checks, report, quality_checked) {
        println!("\n{note}");
    }
}

/// Shown whether the gate passes or fails, unless it has no rules at all.
const QUALITY_NOT_CHECKED: &str = "Quality wasn't checked. These rules would pass a model that gets everything wrong, as long as it's fast enough and doesn't fail. Add one that judges its output, such as det_agreement_min, recall_min or answer_accuracy_min.";

/// How much data the scores rest on, then what to do about checks that need explaining.
fn check_notes(checks: &[GateCheck], report: &DiffReport, quality_checked: bool) -> Vec<String> {
    let evidence = fmt_evidence(report);
    let mut data = Vec::new();
    if quality_checked && !evidence.is_empty() {
        data.push(format!("Quality scores rest on: {evidence}."));
    }
    for c in checks.iter().filter(|c| !c.too_few.is_empty()) {
        let names: Vec<String> = c.too_few.iter().map(|n| shorten(n)).collect();
        data.push(format!(
            "Too few to judge for {}: {}.",
            c.rule,
            names.join("; ")
        ));
    }
    let mut notes = Vec::new();
    if !data.is_empty() {
        notes.push(data.join("\n"));
    }
    let failed = |rule: &str| checks.iter().any(|c| c.rule == rule && !c.passed);
    if failed("vlm_cache_match") {
        notes.push(
            "Some runs reused more of the VLM server's cache than others, so their latency can't be compared. More repeats won't help. Restart the server before each run, or set avoid_prompt_cache = true for both.".to_string()
        );
    } else if let Some(c) = checks.iter().find(|c| c.within_noise) {
        notes.push(format!(
            "Latency is over the limit, but it varies too much between runs to call that a real change.{} More runs would help.",
            if c.passed { "" } else { " It fails because it's more than twice the limit." }
        ));
    }
    if report.baseline.runs.min(report.candidate.runs) < MIN_RUNS
        && !failed("vlm_cache_match")
        && checks
            .iter()
            .any(|c| c.rule == "latency_p95_pct_increase" && !c.passed && c.actual.is_some())
    {
        notes.push(format!(
            "This could be normal variation. Record at least {MIN_RUNS} runs of each, e.g. with `run --repeat 5`, to rule that out."
        ));
    }
    if checks
        .iter()
        .any(|c| c.rule == "drop_rate_max" && c.actual.is_none())
        && report.candidate.clock_mode == "deterministic"
    {
        notes.push(
            "drop_rate_max needs a run with clock_mode = \"realtime\". Deterministic runs never drop frames.".to_string()
        );
    }
    if report.answers.is_some()
        && checks
            .iter()
            .any(|c| c.rule.starts_with("answer_value") && c.actual.is_none() && !c.passed)
    {
        notes.push(
            "answer_value_recall rules need expected answers that are true, false, null or text. Numbers and lists don't count.".to_string()
        );
    }
    if report.accuracy.is_some()
        && checks
            .iter()
            .any(|c| c.rule.starts_with("map50") && c.actual.is_none() && !c.passed)
    {
        notes.push(
            "Average precision needs labeled objects, and detections with real confidence scores. A run where every score is the same doesn't have one.".to_string()
        );
    }
    if report.accuracy.is_some()
        && checks
            .iter()
            .any(|c| c.rule.starts_with("id") && c.actual.is_none() && !c.passed)
    {
        notes.push(
            "Tracking rules need a track_id on the runs' detections, used only once per class in a frame, and labels that give every object in a frame its own ID.".to_string()
        );
    }
    for what in ["runtime", "hardware"] {
        if checks
            .iter()
            .any(|c| c.rule == format!("same_{what}") && !c.passed)
        {
            notes.push(format!(
                "The runs didn't use the same {what}, which changes latency. If that's what you're testing, set allow_{what}_mismatch = true."
            ));
        }
    }
    if failed("different_runs") {
        notes.push("The same recorded run is in both files, so this doesn't test a new model. Check the file paths.".to_string());
    }
    if failed("different_model_file") {
        notes.push(
            "The runs are labeled as different models but used the same model file. If only the settings changed, set allow_same_model_file = true.".to_string()
        );
    }
    if let Some(c) = checks
        .iter()
        .find(|c| c.rule == "scored_frames_min" && !c.passed)
    {
        notes.push(format!(
            "The quality scores rest on fewer than {} frames, which is too few to trust. Use more frames or labels, or set scored_frames_min.",
            c.limit
        ));
    }
    if failed("same_score_cutoffs") {
        notes.push(
            "The runs saved detections down to different scores, which changes average precision. Record both with the same conf_threshold and tracking settings.".to_string()
        );
    }
    if let Some(c) = checks
        .iter()
        .find(|c| c.rule == "compared_frames_min" && !c.passed)
    {
        notes.push(format!(
            "Too many frames were dropped or failed in one of the runs to judge quality. To accept fewer, set compared_frames_min (now {}).",
            c.limit
        ));
    }
    notes
}

fn set_json(set: &SetDiff) -> serde_json::Value {
    serde_json::json!({
        "missing_clips": set.missing_clips,
        "average": set.average(),
        "values": set.values(),
        "clips": set.clips,
    })
}

/// Metrics for the table of clips, with whether to show the baseline's value too. Agreement only
/// has one value.
const SET_METRICS: [(&str, bool); 13] = [
    ("latency_p95_ms", true),
    ("drop_rate", true),
    ("error_rate", true),
    ("det_agreement", false),
    ("recall", true),
    ("precision", true),
    ("map50", true),
    ("map50_95", true),
    ("idf1", true),
    ("id_switches", true),
    ("vlm_ttft_p95_ms", true),
    ("vlm_event_agreement", false),
    ("answer_accuracy", true),
];

/// A header and one row per clip, then the average. Leaves out metrics that no clip has.
fn set_rows(set: &SetDiff) -> Vec<Vec<String>> {
    let average = set.average();
    let shown: Vec<_> = SET_METRICS
        .into_iter()
        .filter(|(name, _)| match *name {
            // Zero everywhere unless frames were dropped.
            "drop_rate" => set
                .clips
                .iter()
                .any(|c| c.diff.baseline.frames_dropped + c.diff.candidate.frames_dropped > 0),
            _ => set
                .clips
                .iter()
                .any(|c| c.diff.deltas.iter().any(|d| d.name == *name)),
        })
        .collect();
    let row = |name: &str, deltas: &[MetricDelta]| {
        let cells = shown.iter().map(|(metric, both)| {
            let digits = if metric.ends_with("_ms") || *metric == "id_switches" {
                1
            } else {
                3
            };
            let show = |v| fmt_opt(v, |v| format!("{v:.digits$}"));
            match deltas.iter().find(|d| d.name == *metric) {
                Some(d) if *both => format!("{} -> {}", show(d.baseline), show(d.candidate)),
                Some(d) => show(d.candidate),
                None => "-".to_string(),
            }
        });
        std::iter::once(name.to_string())
            .chain(cells)
            .collect::<Vec<_>>()
    };
    let mut rows = vec![
        std::iter::once("clip".to_string())
            .chain(shown.iter().map(|(m, _)| m.to_string()))
            .collect(),
    ];
    rows.extend(
        set.clips
            .iter()
            .map(|c| row(c.clip.as_deref().unwrap_or("-"), &c.diff.deltas)),
    );
    if set.clips.len() > 1 {
        rows.push(row("(average)", &average));
    }
    rows
}

/// Everything there is to warn about, including clips that are missing.
fn set_warnings(set: &SetDiff) -> Vec<String> {
    let missing = set.missing_clips.iter().map(|m| {
        let side = match (m.in_baseline, m.in_candidate) {
            (true, _) => "the candidate has",
            (_, true) => "the baseline has",
            _ => "both files have",
        };
        format!(
            "clip {}: {side} no run of it, so it wasn't compared",
            m.clip
        )
    });
    let rest = set
        .warnings()
        .into_iter()
        .map(|(clips, text)| match &clips[..] {
            [] => text.to_string(),
            [clip] => format!("clip {clip}: {text}"),
            _ => format!("clips {}: {text}", clips.join(", ")),
        });
    missing.chain(rest).collect()
}

/// Value, baseline, candidate, frames and the clip with the biggest drop.
fn set_value_rows(values: &[SetValueRecall]) -> Vec<[String; 5]> {
    let percent = |v: f64| format!("{:.1}%", v * 100.0);
    values
        .iter()
        .map(
            |SetValueRecall {
                 total: v,
                 biggest_drop,
             }| {
                let drop = biggest_drop.as_ref().map_or("-".to_string(), |d| {
                    format!(
                        "{} ({} -> {})",
                        d.clip,
                        percent(d.baseline),
                        percent(d.candidate)
                    )
                });
                [
                    fmt_value(v),
                    percent(v.baseline),
                    percent(v.candidate),
                    v.frames.to_string(),
                    drop,
                ]
            },
        )
        .collect()
}

fn print_set_table(set: &SetDiff) {
    for w in set_warnings(set) {
        println!("warning: {w}");
    }
    let first = &set.clips[0].diff;
    for (side, run) in [
        ("baseline: ", &first.baseline),
        ("candidate:", &first.candidate),
    ] {
        println!(
            "{side} {} {} ({}, {}, {} clips{})",
            run.model_name,
            run.model_version,
            run.runtime,
            run.clock_mode,
            set.clips.len(),
            fmt_runs(run)
        );
    }
    println!();
    if !first.setup_changes.is_empty() {
        println!("{:<30} {:<46} CANDIDATE", "SETUP DIFFERENCE", "BASELINE");
        for [setting, b, c] in first.setup_changes.iter().map(setup_row) {
            println!("{setting:<30} {b:<46} {c}");
        }
        println!();
    }
    let rows = set_rows(set);
    let widths: Vec<usize> = (0..rows[0].len())
        .map(|i| rows.iter().map(|r| r[i].chars().count()).max().unwrap_or(0))
        .collect();
    for (i, row) in rows.iter().enumerate() {
        let cells: Vec<String> = row
            .iter()
            .zip(&widths)
            .enumerate()
            .map(|(j, (cell, w))| {
                let cell = if i == 0 {
                    cell.to_uppercase()
                } else {
                    cell.clone()
                };
                if j == 0 {
                    format!("{cell:<w$}")
                } else {
                    format!("{cell:>w$}")
                }
            })
            .collect();
        println!("{}", cells.join("  "));
    }
    let values = set_value_rows(&set.values());
    if !values.is_empty() {
        println!(
            "\nHow often each expected value was given over all clips, worst for the candidate first:"
        );
        println!(
            "{:<22} {:>10} {:>10} {:>8}  BIGGEST DROP",
            "VALUE", "BASELINE", "CANDIDATE", "FRAMES"
        );
        for [value, b, c, frames, drop] in values.iter().take(MAX_VALUES) {
            println!("{value:<22} {b:>10} {c:>10} {frames:>8}  {drop}");
        }
        if values.len() > MAX_VALUES {
            println!("  and {} more", values.len() - MAX_VALUES);
        }
    }
    println!("\nTo see one clip in full, add --clip NAME.");
}

fn print_set_markdown(set: &SetDiff) {
    println!("### `streamdiff` comparison\n");
    for w in set_warnings(set) {
        println!("> **Warning:** {w}\n");
    }
    let first = &set.clips[0].diff;
    for (side, run) in [
        ("Baseline", &first.baseline),
        ("Candidate", &first.candidate),
    ] {
        println!(
            "- **{side}:** `{} {}` (`{}`, `{}`, {} clips{})",
            run.model_name,
            run.model_version,
            run.runtime,
            run.clock_mode,
            set.clips.len(),
            fmt_runs(run)
        );
    }
    println!();
    print!("{}", setup_markdown(first));
    for (i, row) in set_rows(set).iter().enumerate() {
        let cells: Vec<String> = row.iter().map(|c| c.replace('|', "\\|")).collect();
        println!("| {} |", cells.join(" | "));
        if i == 0 {
            println!("|---{}|", "|---:".repeat(row.len() - 1));
        }
    }
    print!("{}", set_values_markdown(set));
}

/// How often each expected answer was given over all the clips. Empty without expected answers.
fn set_values_markdown(set: &SetDiff) -> String {
    let values = set_value_rows(&set.values());
    if values.is_empty() {
        return String::new();
    }
    let mut out = "\n#### Accuracy By Expected Value, All Clips\n\n".to_string();
    out += "| Value | Baseline | Candidate | Frames | Biggest drop |\n|---|---:|---:|---:|---|\n";
    for [value, b, c, frames, drop] in values.iter().take(MAX_VALUES) {
        let (value, drop) = (md_code(value), md_text(drop).replace('|', "\\|"));
        out += &format!("| {value} | {b} | {c} | {frames} | {drop} |\n");
    }
    if values.len() > MAX_VALUES {
        out += &format!("\nAnd {} more.\n", values.len() - MAX_VALUES);
    }
    out
}

fn print_set_gate(set: &SetDiff, result: &SetGate) {
    for w in set_warnings(set) {
        eprintln!("warning: {w}");
    }
    let width = set
        .clips
        .iter()
        .filter_map(|c| c.clip.as_ref())
        .chain(set.missing_clips.iter().map(|m| &m.clip));
    let width = width.map(|n| n.chars().count()).max().unwrap_or(0).max(4);
    println!("{:<width$}  RESULT", "CLIP");
    for (gate, clip) in result.clips.iter().zip(&set.clips) {
        let failed: Vec<&str> = gate
            .checks
            .iter()
            .filter(|c| !c.passed)
            .map(|c| c.rule.as_str())
            .collect();
        let status = match gate.passed {
            true if gate.checks.iter().any(|c| c.within_noise) => "PASS (within noise)".to_string(),
            true if only_overall_rules(result) => "no rules of its own".to_string(),
            true => "PASS".to_string(),
            false if failed.is_empty() => "FAIL (no rules)".to_string(),
            false => format!("FAIL: {}", failed.join(", ")),
        };
        let evidence =
            Some(fmt_evidence(&clip.diff)).filter(|e| result.quality_checked && !e.is_empty());
        let evidence = evidence.map_or(String::new(), |e| format!("  ({e})"));
        println!(
            "{:<width$}  {status}{evidence}",
            gate.clip.as_deref().unwrap_or("-")
        );
    }
    for m in &result.missing_clips {
        println!("{:<width$}  FAIL: missing", m.clip);
    }
    for (gate, clip) in result.clips.iter().zip(&set.clips) {
        // A pass within noise needs explaining too.
        if gate.checks.iter().any(|c| !c.passed || c.within_noise) {
            println!("\nClip {}:", gate.clip.as_deref().unwrap_or("-"));
            print_checks(&gate.checks, &clip.diff, result.quality_checked);
        }
    }
    if !result.overall.is_empty() {
        print_overall(&result.overall);
    }
    if result
        .clips
        .iter()
        .any(|c| !c.passed && c.checks.iter().all(|c| c.passed))
    {
        println!("\nFAIL: the rules file sets no thresholds");
    } else {
        if !result.quality_checked {
            println!("\n{QUALITY_NOT_CHECKED}");
        }
        println!(
            "\n{}: {}",
            if result.passed { "PASS" } else { "FAIL" },
            fmt_set_result(result)
        );
    }
}

fn print_run_summary(summary: &RunSummary) {
    println!("Run {} complete -> {}", summary.run_id, summary.output_path);
    if summary.warmup_frames > 0 {
        println!(
            "  warmup: {} frames (excluded from metrics)",
            summary.warmup_frames
        );
    }
    println!(
        "  frames: {} total, {} processed, {} skipped, {} dropped, {} deadline misses",
        summary.frames_total,
        summary.frames_processed,
        summary.frames_skipped,
        summary.frames_dropped,
        summary.deadline_misses
    );
    println!(
        "  latency: p50={:.2}ms  p95={:.2}ms",
        summary.latency_p50_ms, summary.latency_p95_ms
    );
    println!(
        "  outputs: {} detections, {} vlm events",
        summary.detections_total, summary.vlm_events_total
    );
    if let Some(err) = &summary.first_error {
        eprintln!(
            "warning: failed frames: {}, first error: {err}",
            summary.frames_failed
        );
    }
}

fn parse_duration_ms(raw: &str) -> Result<f64> {
    let s = raw.trim();
    if let Some(ms) = s.strip_suffix("ms") {
        let v: f64 = ms.parse().context("invalid ms duration")?;
        if v <= 0.0 {
            bail!("window duration must be > 0");
        }
        return Ok(v);
    }
    if let Some(sec) = s.strip_suffix('s') {
        let v: f64 = sec.parse().context("invalid seconds duration")?;
        if v <= 0.0 {
            bail!("window duration must be > 0");
        }
        return Ok(v * 1000.0);
    }
    let v: f64 = s
        .parse()
        .with_context(|| format!("invalid window duration '{raw}' (use e.g. 500ms or 1s)"))?;
    if v <= 0.0 {
        bail!("window duration must be > 0");
    }
    Ok(v)
}

fn fmt_opt(value: Option<f64>, fmt: impl Fn(f64) -> String) -> String {
    value.map(fmt).unwrap_or_else(|| "-".to_string())
}

/// `(class, labeled, baseline recall, precision, AP50, then the same for the candidate)`, with a
/// total first.
fn accuracy_rows(acc: &AccuracyReport) -> Vec<[String; 8]> {
    let pct = |v: Option<f64>| fmt_opt(v, |v| format!("{:.1}%", v * 100.0));
    let (b, c) = (&acc.baseline, &acc.candidate);
    let mut rows = vec![[
        "all".to_string(),
        (b.matches.matched + b.matches.missed).to_string(),
        pct(b.recall),
        pct(b.precision),
        pct(b.average_precision.as_ref().map(|a| a.map50)),
        pct(c.recall),
        pct(c.precision),
        pct(c.average_precision.as_ref().map(|a| a.map50)),
    ]];
    let names: std::collections::BTreeSet<&str> = b
        .classes
        .iter()
        .chain(&c.classes)
        .map(|x| x.class_name.as_str())
        .collect();
    for name in names {
        let (b, c) = (
            b.classes.iter().find(|x| x.class_name == name),
            c.classes.iter().find(|x| x.class_name == name),
        );
        rows.push([
            name.to_string(),
            b.or(c).map_or(0, |x| x.labeled).to_string(),
            pct(b.and_then(|x| x.recall)),
            pct(b.and_then(|x| x.precision)),
            pct(b.and_then(|x| x.average_precision).map(|a| a.ap50)),
            pct(c.and_then(|x| x.recall)),
            pct(c.and_then(|x| x.precision)),
            pct(c.and_then(|x| x.average_precision).map(|a| a.ap50)),
        ]);
    }
    rows
}

/// Says so if a run's confidence threshold was too high for a full average precision.
fn ap_note(acc: &AccuracyReport) -> Option<String> {
    const LOW_ENOUGH: f64 = 0.05;
    let lowest = |a: &Accuracy| a.average_precision.as_ref().and_then(|a| a.lowest_score);
    let (b, c) = (lowest(&acc.baseline), lowest(&acc.candidate));
    if b.into_iter().chain(c).all(|score| score <= LOW_ENOUGH) {
        return None;
    }
    let show = |score| fmt_opt(score, |v| format!("{v:.3}"));
    Some(format!(
        "AP only covers saved detections. The lowest score is {} in the baseline and {} in the candidate; for a full AP, record with conf_threshold = 0.001.",
        show(b),
        show(c)
    ))
}

/// The candidate's first few ID switches, if the runs were scored against labeled tracks.
fn id_switches(report: &DiffReport) -> &[IdSwitch] {
    let tracking = report
        .accuracy
        .as_ref()
        .and_then(|a| a.candidate.tracking.as_ref());
    tracking.map_or(&[], |t| &t.switches[..t.switches.len().min(5)])
}

/// `(setting, baseline, candidate)`. Long values, such as prompts, are cut to where they differ.
fn setup_row(change: &SetupChange) -> [String; 3] {
    const MAX: usize = 40;
    const LEAD: usize = 10;
    let text = |value: &Option<serde_json::Value>| match value {
        Some(serde_json::Value::String(s)) => s.replace('\n', "\\n"),
        Some(other) => other.to_string(),
        None => "-".to_string(),
    };
    let (b, c) = (text(&change.baseline), text(&change.candidate));
    let max_len = b.chars().count().max(c.chars().count());
    let same = b.chars().zip(c.chars()).take_while(|(b, c)| b == c).count();
    let start = if max_len > MAX {
        let raw = same.saturating_sub(LEAD).min(max_len.saturating_sub(MAX));
        // If cutting inside a path, snap forward to a separator so segments stay readable.
        let b_chars: Vec<char> = b.chars().collect();
        b_chars[raw..same]
            .iter()
            .position(|&ch| ch == '/')
            .map_or(raw, |off| raw + off)
    } else {
        0
    };
    let cut = |s: &str| {
        let shown: String = s.chars().skip(start).take(MAX).collect();
        let before = if start > 0 { "..." } else { "" };
        let after = if s.chars().count() > start + MAX {
            "..."
        } else {
            ""
        };
        format!("{before}{shown}{after}")
    };
    [change.setting.clone(), cut(&b), cut(&c)]
}

fn fmt_noise(noise: Noise) -> String {
    let side = if noise.within_noise {
        "within"
    } else {
        "beyond"
    };
    format!("{side} noise of {:.1}%", noise.margin_pct)
}

/// How much a metric varies between repeated runs, if that's known.
fn fmt_spread(d: &MetricDelta) -> Option<String> {
    d.noise.map(fmt_noise).or_else(|| {
        d.candidate_range
            .map(|(lo, hi)| format!("candidate's repeats: {lo:.3} to {hi:.3}"))
    })
}

const REPEATS_NOTE: &str =
    "These metrics average all the repeats. The details below are from the latest one.";

/// How much data the quality scores rest on.
fn fmt_evidence(report: &DiffReport) -> String {
    let mut parts = Vec::new();
    if report.baseline.detections_total + report.candidate.detections_total > 0 {
        parts.push(format!(
            "{} frames compared",
            report.detection_agreement.frames_compared
        ));
    }
    if report.vlm_aligned_events > 0 {
        parts.push(format!(
            "{} VLM answers compared",
            report.vlm_aligned_events
        ));
    }
    if let Some(acc) = &report.accuracy {
        let matches = &acc.baseline.matches;
        let objects = matches.matched + matches.missed;
        parts.push(format!(
            "{} labeled frames with {objects} objects",
            acc.frames_scored
        ));
    }
    if let Some(ans) = &report.answers {
        parts.push(format!(
            "{} frames with expected answers",
            ans.frames_scored
        ));
    }
    let repeats = 1 + report.other_repeats.len();
    if repeats > 1 && !parts.is_empty() {
        parts.push(format!("{repeats} repeats"));
    }
    parts.join(", ")
}

fn fmt_runs(run: &RunStats) -> String {
    if run.runs > 1 {
        format!(", average of {} runs", run.runs)
    } else {
        String::new()
    }
}

fn fmt_classes(names: &[String]) -> String {
    if names.is_empty() {
        "-".to_string()
    } else {
        names.join(", ")
    }
}

fn fmt_class_filter(classes: &[String]) -> String {
    if classes.is_empty() {
        String::new()
    } else {
        format!("only {}; ", classes.join(", "))
    }
}

fn print_diff_table(report: &DiffReport) {
    for w in &report.warnings {
        println!("warning: {w}");
    }
    println!(
        "baseline:  {} {} ({}, {}{})",
        report.baseline.model_name,
        report.baseline.model_version,
        report.baseline.runtime,
        report.baseline.clock_mode,
        fmt_runs(&report.baseline)
    );
    println!(
        "candidate: {} {} ({}, {}{})\n",
        report.candidate.model_name,
        report.candidate.model_version,
        report.candidate.runtime,
        report.candidate.clock_mode,
        fmt_runs(&report.candidate)
    );
    if !report.setup_changes.is_empty() {
        println!("{:<30} {:<46} CANDIDATE", "SETUP DIFFERENCE", "BASELINE");
        for [setting, b, c] in report.setup_changes.iter().map(setup_row) {
            println!("{setting:<30} {b:<46} {c}");
        }
        println!();
    }
    println!(
        "{:<22} {:>12} {:>12} {:>12} {:>10}",
        "METRIC", "BASELINE", "CANDIDATE", "DELTA", "PCT"
    );
    for d in &report.deltas {
        let pct = d
            .pct_change
            .map(|p| format!("{p:+.1}%"))
            .unwrap_or_else(|| "-".to_string());
        let spread = fmt_spread(d).map(|s| format!("  {s}")).unwrap_or_default();
        println!(
            "{:<22} {:>12} {:>12} {:>12} {:>10}{spread}",
            d.name,
            fmt_opt(d.baseline, |v| format!("{v:.3}")),
            fmt_opt(d.candidate, |v| format!("{v:.3}")),
            fmt_opt(d.delta, |v| format!("{v:+.3}")),
            pct
        );
    }
    if !report.other_repeats.is_empty() {
        println!("\n{REPEATS_NOTE}");
    }
    if let Some(acc) = &report.accuracy {
        println!(
            "\nAccuracy against labels ({}{} of {} labeled frames scored):",
            fmt_class_filter(&report.det_classes),
            acc.frames_scored,
            acc.frames_labeled
        );
        println!(
            "{:<22} {:>8} {:>12} {:>10} {:>7} {:>12} {:>10} {:>7}",
            "CLASS",
            "LABELED",
            "BASE RECALL",
            "PRECISION",
            "AP50",
            "CAND RECALL",
            "PRECISION",
            "AP50"
        );
        for [name, labeled, br, bp, ba, cr, cp, ca] in accuracy_rows(acc) {
            println!("{name:<22} {labeled:>8} {br:>12} {bp:>10} {ba:>7} {cr:>12} {cp:>10} {ca:>7}");
        }
        if let Some(note) = ap_note(acc) {
            println!("{note}");
        }
        if !acc.candidate.matches.worst_frames.is_empty() {
            println!("\nFrames where the candidate is most wrong:");
            for f in acc.candidate.matches.worst_frames.iter().take(5) {
                println!(
                    "  frame {:<6} {:>8.2}s  missed: {}  wrong: {}",
                    f.frame_idx,
                    f.stream_ts_ms / 1000.0,
                    fmt_classes(&f.missed),
                    fmt_classes(&f.extra)
                );
            }
        }
    }
    let switches = id_switches(report);
    if !switches.is_empty() {
        println!("\nWhere the candidate's track IDs changed:");
        for s in switches {
            println!(
                "  frame {:<6} {:>8.2}s  {} went from ID {} to {}",
                s.frame_idx,
                s.stream_ts_ms / 1000.0,
                s.class_name,
                s.from,
                s.to
            );
        }
    }
    if let Some(ans) = report.answers.as_ref().filter(|a| a.frames_scored > 0) {
        println!(
            "\nVLM accuracy against expected answers ({}):",
            fmt_answer_frames(ans, &report.vlm_match)
        );
        println!(
            "{:<22} {:>10} {:>10} {:>8}",
            "FIELD", "BASELINE", "CANDIDATE", "FRAMES"
        );
        for f in &ans.fields {
            println!(
                "{:<22} {:>9.1}% {:>9.1}% {:>8}",
                f.field,
                f.baseline * 100.0,
                f.candidate * 100.0,
                f.frames
            );
        }
        if !ans.values.is_empty() {
            println!("\nHow often each expected value was given, worst for the candidate first:");
            println!(
                "{:<22} {:>10} {:>10} {:>8}",
                "VALUE", "BASELINE", "CANDIDATE", "FRAMES"
            );
            for v in ans.values.iter().take(MAX_VALUES) {
                println!(
                    "{:<22} {:>9.1}% {:>9.1}% {:>8}",
                    fmt_value(v),
                    v.baseline * 100.0,
                    v.candidate * 100.0,
                    v.frames
                );
            }
            if ans.values.len() > MAX_VALUES {
                println!("  and {} more", ans.values.len() - MAX_VALUES);
            }
        }
        if !ans.wrong.is_empty() {
            println!("\nWrong answers from the candidate:");
            for w in ans.wrong.iter().take(5) {
                let [field, expected, b, c] = wrong_row(w);
                println!(
                    "  frame {:<6} {field}: expected {expected}, got {c} (baseline: {b})",
                    w.frame_idx
                );
            }
        }
    }
    let det = &report.detection_agreement;
    if !det.classes.is_empty() {
        println!(
            "\nDetection agreement by class ({}{} frames compared, matched box IoU {}):",
            fmt_class_filter(&report.det_classes),
            det.frames_compared,
            fmt_opt(det.mean_iou, |v| format!("{v:.3}"))
        );
        println!(
            "{:<22} {:>10} {:>9} {:>9} {:>9}",
            "CLASS", "AGREEMENT", "MATCHED", "MISSED", "EXTRA"
        );
        for c in &det.classes {
            println!(
                "{:<22} {:>9.1}% {:>9} {:>9} {:>9}",
                c.class_name,
                c.agreement * 100.0,
                c.matched,
                c.missed,
                c.extra
            );
        }
    }
    if !det.worst_frames.is_empty() {
        println!("\nFrames with the most detection differences:");
        for f in det.worst_frames.iter().take(5) {
            println!(
                "  frame {:<6} {:>8.2}s  missed: {}  extra: {}",
                f.frame_idx,
                f.stream_ts_ms / 1000.0,
                fmt_classes(&f.missed),
                fmt_classes(&f.extra)
            );
        }
    }
    if !report.vlm_field_agreement.is_empty() {
        println!(
            "\nVLM agreement by field{}:",
            fmt_matching(&report.vlm_match, " (", ")")
        );
        for f in &report.vlm_field_agreement {
            println!(
                "{:<22} {:>6.1}%  ({} events)",
                f.field,
                f.agreement * 100.0,
                f.compared
            );
        }
    }
    if !report.worst_windows.is_empty() {
        println!("\nWorst windows (by p95 latency delta):");
        println!(
            "{:<18} {:>12} {:>12} {:>12}",
            "WINDOW (s)", "BASE p95", "CAND p95", "DELTA"
        );
        for w in report.worst_windows.iter().take(5) {
            println!(
                "{:>6.2} - {:<8.2} {:>12} {:>12} {:>12}",
                w.window_start_ms / 1000.0,
                w.window_end_ms / 1000.0,
                fmt_opt(w.baseline_p95_ms, |v| format!("{v:.2}")),
                fmt_opt(w.candidate_p95_ms, |v| format!("{v:.2}")),
                fmt_opt(w.delta_p95_ms, |v| format!("{v:+.2}"))
            );
        }
    }
}

/// Settings that differ, as a Markdown table. Empty if there are none.
fn setup_markdown(report: &DiffReport) -> String {
    if report.setup_changes.is_empty() {
        return String::new();
    }
    let mut out = "| Setup difference | Baseline | Candidate |\n|---|---|---|\n".to_string();
    for row in report.setup_changes.iter().map(setup_row) {
        let [setting, b, c] = row.map(|cell| md_code(&cell));
        out += &format!("| {setting} | {b} | {c} |\n");
    }
    out + "\n"
}

/// Text for a Markdown table cell, as code.
fn md_code(text: &str) -> String {
    format!("`{}`", text.replace('|', "\\|").replace('`', "'"))
}

/// Text that mustn't be read as HTML, on one line.
fn md_text(text: &str) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    text.replace('&', "&amp;").replace('<', "&lt;")
}

fn print_diff_markdown(report: &DiffReport) {
    println!("### `streamdiff` comparison\n");
    for w in &report.warnings {
        println!("> **Warning:** {w}\n");
    }
    println!(
        "- **Baseline:** `{} {}` (`{}`, `{}`{})",
        report.baseline.model_name,
        report.baseline.model_version,
        report.baseline.runtime,
        report.baseline.clock_mode,
        fmt_runs(&report.baseline)
    );
    println!(
        "- **Candidate:** `{} {}` (`{}`, `{}`{})\n",
        report.candidate.model_name,
        report.candidate.model_version,
        report.candidate.runtime,
        report.candidate.clock_mode,
        fmt_runs(&report.candidate)
    );
    print!("{}", setup_markdown(report));
    println!("| Metric | Baseline | Candidate | Delta | % |");
    println!("|---|---:|---:|---:|---:|");
    for d in &report.deltas {
        let pct = d
            .pct_change
            .map(|p| format!("{p:+.1}%"))
            .unwrap_or_else(|| "—".to_string());
        println!(
            "| `{}` | {} | {} | {} | {pct}{} |",
            d.name,
            fmt_opt(d.baseline, |v| format!("{v:.3}")),
            fmt_opt(d.candidate, |v| format!("{v:.3}")),
            fmt_opt(d.delta, |v| format!("{v:+.3}")),
            fmt_spread(d).map(|s| format!(" ({s})")).unwrap_or_default()
        );
    }
    if !report.other_repeats.is_empty() {
        println!("\n{REPEATS_NOTE}");
    }
    if let Some(acc) = &report.accuracy {
        println!("\n#### Accuracy Against Labels\n");
        println!(
            "{}{} of {} labeled frames scored\n",
            fmt_class_filter(&report.det_classes),
            acc.frames_scored,
            acc.frames_labeled
        );
        println!(
            "| Class | Labeled | Base recall | Base precision | Base AP50 | Cand recall | Cand precision | Cand AP50 |"
        );
        println!("|---|---:|---:|---:|---:|---:|---:|---:|");
        for [name, labeled, br, bp, ba, cr, cp, ca] in accuracy_rows(acc) {
            println!("| `{name}` | {labeled} | {br} | {bp} | {ba} | {cr} | {cp} | {ca} |");
        }
        if let Some(note) = ap_note(acc) {
            println!("\n{note}");
        }
    }
    let switches = id_switches(report);
    if !switches.is_empty() {
        println!("\n#### Where The Candidate's Track IDs Changed\n");
        println!("| Frame | Time (s) | Class | From ID | To ID |");
        println!("|---:|---:|---|---:|---:|");
        for s in switches {
            println!(
                "| {} | {:.2} | `{}` | {} | {} |",
                s.frame_idx,
                s.stream_ts_ms / 1000.0,
                s.class_name,
                s.from,
                s.to
            );
        }
    }
    if let Some(ans) = report.answers.as_ref().filter(|a| a.frames_scored > 0) {
        println!("\n#### VLM Accuracy Against Expected Answers\n");
        println!("{}\n", fmt_answer_frames(ans, &report.vlm_match));
        println!("| Field | Baseline | Candidate | Frames |");
        println!("|---|---:|---:|---:|");
        for f in &ans.fields {
            println!(
                "| `{}` | {:.1}% | {:.1}% | {} |",
                f.field,
                f.baseline * 100.0,
                f.candidate * 100.0,
                f.frames
            );
        }
        if !ans.values.is_empty() {
            println!("\n#### Accuracy By Expected Value\n");
            println!("| Value | Baseline | Candidate | Frames |");
            println!("|---|---:|---:|---:|");
            for v in ans.values.iter().take(MAX_VALUES) {
                println!(
                    "| `{}` | {:.1}% | {:.1}% | {} |",
                    fmt_value(v).replace('|', "\\|").replace('`', "'"),
                    v.baseline * 100.0,
                    v.candidate * 100.0,
                    v.frames
                );
            }
            if ans.values.len() > MAX_VALUES {
                println!("\nAnd {} more.", ans.values.len() - MAX_VALUES);
            }
        }
        if !ans.wrong.is_empty() {
            println!("\n#### Wrong Answers From The Candidate\n");
            println!("| Frame | Field | Expected | Baseline | Candidate |");
            println!("|---:|---|---|---|---|");
            for w in ans.wrong.iter().take(5) {
                let [field, expected, b, c] =
                    wrong_row(w).map(|cell| cell.replace('|', "\\|").replace('`', "'"));
                println!(
                    "| {} | `{field}` | `{expected}` | `{b}` | `{c}` |",
                    w.frame_idx
                );
            }
        }
    }
    let det = &report.detection_agreement;
    if !det.classes.is_empty() {
        println!("\n#### Detection Agreement By Class\n");
        println!(
            "{}{} frames compared, matched box IoU {}\n",
            fmt_class_filter(&report.det_classes),
            det.frames_compared,
            fmt_opt(det.mean_iou, |v| format!("{v:.3}"))
        );
        println!("| Class | Agreement | Matched | Missed | Extra |");
        println!("|---|---:|---:|---:|---:|");
        for c in &det.classes {
            println!(
                "| `{}` | {:.1}% | {} | {} | {} |",
                c.class_name,
                c.agreement * 100.0,
                c.matched,
                c.missed,
                c.extra
            );
        }
    }
    if !det.worst_frames.is_empty() {
        println!("\n#### Frames With The Most Detection Differences\n");
        println!("| Frame | Time (s) | Missed | Extra |");
        println!("|---:|---:|---|---|");
        for f in det.worst_frames.iter().take(5) {
            println!(
                "| {} | {:.2} | {} | {} |",
                f.frame_idx,
                f.stream_ts_ms / 1000.0,
                fmt_classes(&f.missed),
                fmt_classes(&f.extra)
            );
        }
    }
    if !report.vlm_field_agreement.is_empty() {
        println!("\n#### VLM Agreement By Field\n");
        print!("{}", fmt_matching(&report.vlm_match, "", "\n\n"));
        println!("| Field | Agreement | Events |");
        println!("|---|---:|---:|");
        for f in &report.vlm_field_agreement {
            println!(
                "| `{}` | {:.1}% | {} |",
                f.field,
                f.agreement * 100.0,
                f.compared
            );
        }
    }
    if !report.worst_windows.is_empty() {
        println!("\n#### Worst Windows (p95 latency)\n");
        println!("| Window (s) | Base p95 (ms) | Cand p95 (ms) | Delta (ms) |");
        println!("|---|---:|---:|---:|");
        for w in report.worst_windows.iter().take(5) {
            println!(
                "| {:.2}–{:.2} | {} | {} | {} |",
                w.window_start_ms / 1000.0,
                w.window_end_ms / 1000.0,
                fmt_opt(w.baseline_p95_ms, |v| format!("{v:.2}")),
                fmt_opt(w.candidate_p95_ms, |v| format!("{v:.2}")),
                fmt_opt(w.delta_p95_ms, |v| format!("{v:+.2}"))
            );
        }
    }
}

/// How answers were matched, between `before` and `after`. Empty if values had to be equal.
fn fmt_matching(m: &VlmMatch, before: &str, after: &str) -> String {
    if m.is_exact() {
        return String::new();
    }
    let mut parts: Vec<String> = m
        .tolerances
        .iter()
        .map(|(field, n)| format!("{field} within {n}"))
        .collect();
    parts.extend(
        m.any_order
            .iter()
            .map(|field| format!("{field} in any order")),
    );
    parts.extend(m.ignore_case.then(|| "ignoring case".to_string()));
    format!("{before}{}{after}", parts.join(", "))
}

fn fmt_answer_frames(ans: &AnswerReport, m: &VlmMatch) -> String {
    format!(
        "{} of {} frames with answers scored{}",
        ans.frames_scored,
        ans.frames_with_answers,
        fmt_matching(m, "; ", "")
    )
}

/// How many expected values a report lists.
const MAX_VALUES: usize = 10;

fn fmt_value(v: &ValueRecall) -> String {
    shorten(&format!("{} = {}", v.field, v.value))
}

fn shorten(text: &str) -> String {
    if text.chars().count() > 60 {
        format!("{}...", text.chars().take(57).collect::<String>())
    } else {
        text.to_string()
    }
}

/// Field, expected, baseline and candidate, on one line each and cut if long.
fn wrong_row(w: &WrongAnswer) -> [String; 4] {
    let show = |value: Option<&serde_json::Value>| {
        value.map_or("nothing".to_string(), |v| shorten(&v.to_string()))
    };
    [
        w.field.clone(),
        show(Some(&w.expected)),
        show(w.baseline.as_ref()),
        show(w.candidate.as_ref()),
    ]
}

fn print_query_table(table: &QueryTable) {
    if table.columns.is_empty() {
        return;
    }
    let mut widths: Vec<usize> = table.columns.iter().map(|c| c.len()).collect();
    for row in &table.rows {
        for (i, cell) in row.iter().enumerate() {
            if i < widths.len() {
                widths[i] = widths[i].max(cell.len());
            }
        }
    }
    let header: Vec<String> = table
        .columns
        .iter()
        .enumerate()
        .map(|(i, c)| format!("{:<width$}", c, width = widths[i]))
        .collect();
    println!("{}", header.join(" | "));
    let sep: Vec<String> = widths.iter().map(|w| "-".repeat(*w)).collect();
    println!("{}", sep.join("-+-"));
    for row in &table.rows {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(i, v)| format!("{:<width$}", v, width = widths[i]))
            .collect();
        println!("{}", cells.join(" | "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use streamdiff_core::ClipDrop;

    fn check(
        rule: &str,
        baseline: Option<f64>,
        actual: f64,
        limit: f64,
        passed: bool,
    ) -> GateCheck {
        GateCheck {
            rule: rule.to_string(),
            limit,
            actual: Some(actual),
            baseline,
            passed,
            built_in: false,
            within_noise: false,
            nothing_to_check: false,
            worst: None,
            too_few: Vec::new(),
        }
    }

    #[test]
    fn the_gate_shows_the_baseline_and_hides_built_in_checks_that_passed() {
        let built_in = |rule, passed| GateCheck {
            built_in: true,
            ..check(rule, None, 1.0, 1.0, passed)
        };
        let checks = [
            check("recall_min", Some(0.95), 0.5, 0.9, false),
            GateCheck {
                worst: Some("car, 9 labeled".to_string()),
                ..check("class_recall_min", Some(0.1), 0.2, 0.9, false)
            },
            check("vlm_ttft_p95_ms_max", Some(900.0), 950.0, 800.0, false),
            check("precision_min", Some(0.1), 0.95, 0.9, true),
            check("recall_decrease_max", Some(0.8), 0.45, 0.02, false),
            check("idf1_decrease_max", Some(0.514), 0.0203, 0.02, false),
            built_in("same_video", true),
            built_in("same_frames", false),
            built_in("complete_runs", true),
        ];
        let (rows, hidden) = check_rows(&checks);
        let rows: Vec<Vec<&str>> = rows
            .iter()
            .map(|r| r.iter().map(String::as_str).collect())
            .collect();
        assert_eq!(
            rows,
            [
                ["recall_min", "0.950", "0.500", "0.900", "FAIL", ""],
                [
                    "class_recall_min",
                    "0.100",
                    "0.200",
                    "0.900",
                    "FAIL (baseline fails too)",
                    "car, 9 labeled"
                ],
                [
                    "vlm_ttft_p95_ms_max",
                    "900.000",
                    "950.000",
                    "800.000",
                    "FAIL (baseline fails too)",
                    ""
                ],
                ["precision_min", "0.100", "0.950", "0.900", "PASS", ""],
                ["recall_decrease_max", "0.800", "0.450", "0.020", "FAIL", ""],
                ["idf1_decrease_max", "0.514", "0.0203", "0.020", "FAIL", ""],
                ["same_frames", "-", "1.000", "1.000", "FAIL", ""],
            ]
        );
        assert_eq!(hidden, 2);
    }

    #[test]
    fn answers_over_all_clips_name_the_clip_that_dropped_most() {
        let value = |value, baseline, candidate| ValueRecall {
            field: "car".to_string(),
            value,
            baseline,
            candidate,
            frames: 85,
        };
        let drop = ClipDrop {
            clip: "plaza".to_string(),
            baseline: 2.0 / 3.0,
            candidate: 0.0,
        };
        let rows = set_value_rows(&[
            SetValueRecall {
                total: value(json!(true), 0.576, 0.247),
                biggest_drop: Some(drop),
            },
            SetValueRecall {
                total: value(json!(false), 1.0, 1.0),
                biggest_drop: None,
            },
        ]);
        assert_eq!(
            rows[0],
            [
                "car = true",
                "57.6%",
                "24.7%",
                "85",
                "plaza (66.7% -> 0.0%)"
            ]
        );
        assert_eq!(rows[1], ["car = false", "100.0%", "100.0%", "85", "-"]);
    }

    #[test]
    fn tolerances_need_a_field_and_a_usable_number() {
        assert_eq!(parse_tolerance("a.b=0.05"), Ok(("a.b".to_string(), 0.05)));
        for bad in ["a", "=1", "a=", "a=x", "a=-1", "a=nan", "a=inf"] {
            assert!(parse_tolerance(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn long_setup_values_are_cut_around_the_difference() {
        let row = |b, c| {
            setup_row(&SetupChange {
                setting: "s".to_string(),
                baseline: b,
                candidate: c,
            })
        };
        assert_eq!(row(Some(json!(0.25)), None), ["s", "0.25", "-"]);
        assert_eq!(
            row(Some(json!("a\nb")), Some(json!("a"))),
            ["s", "a\\nb", "a"]
        );

        let long = |end: &str| Some(json!(format!("{}{end}", "é".repeat(200))));
        let [_, b, c] = row(long("one"), long("two"));
        assert!(
            b.starts_with("...") && b.ends_with("one") && b.chars().count() <= 46,
            "{b}"
        );
        assert!(
            c.starts_with("...") && c.ends_with("two") && c.chars().count() <= 46,
            "{c}"
        );
        let [_, b, _] = row(
            Some(json!(format!("x{}", "a".repeat(200)))),
            Some(json!("y")),
        );
        assert!(
            b.starts_with('x') && b.ends_with("...") && b.chars().count() <= 46,
            "{b}"
        );
        let [_, b, c] = row(
            Some(json!(
                "/Users/pravella/vlm-eval-harness/models/yolo11n.onnx"
            )),
            Some(json!(
                "/Users/pravella/vlm-eval-harness/models/yolo11s.onnx"
            )),
        );
        assert_eq!(b, ".../vlm-eval-harness/models/yolo11n.onnx");
        assert_eq!(c, ".../vlm-eval-harness/models/yolo11s.onnx");
    }
}
