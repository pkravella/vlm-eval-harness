use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::process::ExitCode;
use streamdiff_core::{
    AccuracyReport, AnswerReport, Answers, DiffReport, EvalConfig, GateConfig, Labels, Noise, QueryTable, RunStats, RunSummary, SetupChange, BUILD_PROFILE, MIN_RUNS, TOOL_VERSION, VlmMatch, WrongAnswer,
    compute_diff, evaluate_gate, hide_passwords, run_eval,
    run_query,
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
    /// Score both runs against the right VLM answers: JSON Lines with frame_idx and answer
    #[arg(long, value_name = "FILE")]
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
    /// Score both runs against labels: COCO JSON, or MOTChallenge gt.txt
    #[arg(long, value_name = "FILE")]
    labels: Option<PathBuf>,
    /// Match a label class to the model's name for it, e.g. pedestrian=person (repeatable)
    #[arg(long = "label-class", value_name = "LABEL=NAME", requires = "labels", value_parser = parse_rename)]
    label_classes: Vec<(String, String)>,
    /// Number the labels use for the video's first frame [default: 1 for MOT, 0 for COCO frame_id]
    #[arg(long, value_name = "N", requires = "labels")]
    labels_start: Option<i64>,
}

impl LabelArgs {
    fn load(&self) -> Result<Option<Labels>> {
        self.labels
            .as_ref()
            .map(|path| Labels::load(path, self.labels_start, &self.label_classes))
            .transpose()
    }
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
            let mut cfg = EvalConfig::from_path(&config)?;
            if let Some(v) = video {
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
            let mut p95s = Vec::new();
            for i in 0..repeat {
                if repeat > 1 {
                    println!("[{}/{repeat}]", i + 1);
                }
                let summary = run_eval(&cfg, &out, append || i > 0)?;
                print_run_summary(&summary);
                p95s.push(summary.latency_p95_ms);
            }
            if repeat > 1 {
                let min = p95s.iter().copied().fold(f64::INFINITY, f64::min);
                let max = p95s.iter().copied().fold(0.0, f64::max);
                println!("{repeat} runs, latency p95 from {min:.2}ms to {max:.2}ms");
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Diff {
            baseline,
            candidate,
            window,
            vlm,
            det_classes,
            labels,
            format,
        } => {
            let window_ms = parse_duration_ms(&window)?;
            let mut report =
                compute_diff(&baseline, &candidate, window_ms, &vlm.matching(), &det_classes)?;
            if let Some(labels) = labels.load()? {
                report.add_labels(&baseline, &candidate, &labels)?;
            }
            if let Some(path) = &vlm.answers {
                report.add_answers(&baseline, &candidate, &Answers::load(path)?)?;
            }
            match format {
                OutputFormat::Table => print_diff_table(&report),
                OutputFormat::Json => println!("{}", serde_json::to_string_pretty(&report)?),
                OutputFormat::Markdown => print_diff_markdown(&report),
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
            let window_ms = parse_duration_ms(&window)?;
            let gate_cfg = GateConfig::from_path(&rules)?;
            let mut report =
                compute_diff(&baseline, &candidate, window_ms, &vlm.matching(), &det_classes)?;
            if let Some(labels) = labels.load()? {
                report.add_labels(&baseline, &candidate, &labels)?;
            }
            if let Some(path) = &vlm.answers {
                report.add_answers(&baseline, &candidate, &Answers::load(path)?)?;
            }
            let result = evaluate_gate(&report, &gate_cfg.thresholds);

            match format {
                OutputFormat::Json => {
                    let payload = serde_json::json!({
                        "gate": result,
                        "diff": report,
                    });
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                }
                OutputFormat::Table | OutputFormat::Markdown => {
                    for w in &report.warnings {
                        eprintln!("warning: {w}");
                    }
                    println!(
                        "{:<28} {:>10} {:>10}  {}",
                        "RULE", "ACTUAL", "LIMIT", "STATUS"
                    );
                    for c in &result.checks {
                        let status = match (c.passed, c.actual) {
                            (true, _) if c.within_noise => "PASS (within noise)",
                            (true, _) => "PASS",
                            (false, _) if c.within_noise => "FAIL (within noise)",
                            (false, Some(_)) => "FAIL",
                            (false, None) => "FAIL (no data)",
                        };
                        println!(
                            "{:<28} {:>10} {:>10.3}  {}",
                            c.rule,
                            fmt_opt(c.actual, |v| format!("{v:.3}")),
                            c.limit,
                            status
                        );
                    }
                    if let Some(c) = result.checks.iter().find(|c| c.within_noise) {
                        println!(
                            "\nLatency is over the limit, but it varies too much between runs to call that a real change.{} More runs would help.",
                            if c.passed { "" } else { " It fails because it's more than twice the limit." }
                        );
                    }
                    if report.baseline.runs.min(report.candidate.runs) < MIN_RUNS
                        && result
                            .checks
                            .iter()
                            .any(|c| c.rule == "latency_p95_pct_increase" && !c.passed && c.actual.is_some())
                    {
                        println!(
                            "\nThis could be normal variation. Record at least {MIN_RUNS} runs of each, e.g. with `run --repeat 5`, to rule that out."
                        );
                    }
                    if result.checks.iter().any(|c| c.rule == "drop_rate_max" && c.actual.is_none())
                        && report.candidate.clock_mode == "deterministic"
                    {
                        println!(
                            "\ndrop_rate_max needs a run with clock_mode = \"realtime\". Deterministic runs never drop frames."
                        );
                    }
                    for what in ["runtime", "hardware"] {
                        if result.checks.iter().any(|c| c.rule == format!("same_{what}") && !c.passed) {
                            println!(
                                "\nThe runs didn't use the same {what}, which changes latency. If that's what you're testing, set allow_{what}_mismatch = true."
                            );
                        }
                    }
                    if let Some(c) =
                        result.checks.iter().find(|c| c.rule == "compared_frames_min" && !c.passed)
                    {
                        println!(
                            "\nToo many frames were dropped or failed in one of the runs to judge quality. To accept fewer, set compared_frames_min (now {}).",
                            c.limit
                        );
                    }
                    if !result.passed && result.checks.iter().all(|c| c.passed) {
                        println!("FAIL: the rules file sets no thresholds");
                    }
                }
            }

            if result.passed {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(1))
            }
        }
        Commands::Query { db, sql, format } => {
            let table = run_query(&db, &sql)?;
            match format {
                QueryFormat::Table => print_query_table(&table),
                QueryFormat::Json => println!("{}", serde_json::to_string_pretty(&table)?),
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn print_run_summary(summary: &RunSummary) {
    println!("Run {} complete -> {}", summary.run_id, summary.output_path);
    if summary.warmup_frames > 0 {
        println!("  warmup: {} frames (excluded from metrics)", summary.warmup_frames);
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
        eprintln!("warning: failed frames: {}, first error: {err}", summary.frames_failed);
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

/// `(class, labeled, baseline recall, precision, candidate recall, precision)`, with a total first.
fn accuracy_rows(acc: &AccuracyReport) -> Vec<[String; 6]> {
    let pct = |v: Option<f64>| fmt_opt(v, |v| format!("{:.1}%", v * 100.0));
    let (b, c) = (&acc.baseline, &acc.candidate);
    let mut rows = vec![[
        "all".to_string(),
        (b.matches.matched + b.matches.missed).to_string(),
        pct(b.recall),
        pct(b.precision),
        pct(c.recall),
        pct(c.precision),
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
            pct(c.and_then(|x| x.recall)),
            pct(c.and_then(|x| x.precision)),
        ]);
    }
    rows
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
    let same = b.chars().zip(c.chars()).take_while(|(b, c)| b == c).count();
    let start = if b.chars().count().max(c.chars().count()) > MAX { same.saturating_sub(LEAD) } else { 0 };
    let cut = |s: &str| {
        let shown: String = s.chars().skip(start).take(MAX).collect();
        let before = if start > 0 { "..." } else { "" };
        let after = if s.chars().count() > start + MAX { "..." } else { "" };
        format!("{before}{shown}{after}")
    };
    [change.setting.clone(), cut(&b), cut(&c)]
}

fn fmt_noise(noise: Noise) -> String {
    let side = if noise.within_noise { "within" } else { "beyond" };
    format!("{side} noise of {:.1}%", noise.margin_pct)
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
        let noise = d.noise.map(|n| format!("  {}", fmt_noise(n))).unwrap_or_default();
        println!(
            "{:<22} {:>12} {:>12} {:>12} {:>10}{noise}",
            d.name,
            fmt_opt(d.baseline, |v| format!("{v:.3}")),
            fmt_opt(d.candidate, |v| format!("{v:.3}")),
            fmt_opt(d.delta, |v| format!("{v:+.3}")),
            pct
        );
    }
    if let Some(acc) = &report.accuracy {
        println!(
            "\nAccuracy against labels ({}{} of {} labeled frames scored):",
            fmt_class_filter(&report.det_classes),
            acc.frames_scored,
            acc.frames_labeled
        );
        println!(
            "{:<22} {:>8} {:>12} {:>10} {:>12} {:>10}",
            "CLASS", "LABELED", "BASE RECALL", "PRECISION", "CAND RECALL", "PRECISION"
        );
        for [name, labeled, br, bp, cr, cp] in accuracy_rows(acc) {
            println!("{name:<22} {labeled:>8} {br:>12} {bp:>10} {cr:>12} {cp:>10}");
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
    if let Some(ans) = report.answers.as_ref().filter(|a| a.frames_scored > 0) {
        println!("\nVLM accuracy against expected answers ({}):", fmt_answer_frames(ans, &report.vlm_match));
        println!("{:<22} {:>10} {:>10} {:>8}", "FIELD", "BASELINE", "CANDIDATE", "FRAMES");
        for f in &ans.fields {
            println!(
                "{:<22} {:>9.1}% {:>9.1}% {:>8}",
                f.field,
                f.baseline * 100.0,
                f.candidate * 100.0,
                f.frames
            );
        }
        if !ans.wrong.is_empty() {
            println!("\nWrong answers from the candidate:");
            for w in ans.wrong.iter().take(5) {
                let [field, expected, b, c] = wrong_row(w);
                println!("  frame {:<6} {field}: expected {expected}, got {c} (baseline: {b})", w.frame_idx);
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
        println!("\nVLM agreement by field{}:", fmt_matching(&report.vlm_match, " (", ")"));
        for f in &report.vlm_field_agreement {
            println!("{:<22} {:>6.1}%  ({} events)", f.field, f.agreement * 100.0, f.compared);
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
    if !report.setup_changes.is_empty() {
        println!("| Setup difference | Baseline | Candidate |");
        println!("|---|---|---|");
        for row in report.setup_changes.iter().map(setup_row) {
            let [setting, b, c] = row.map(|cell| cell.replace('|', "\\|").replace('`', "'"));
            println!("| `{setting}` | `{b}` | `{c}` |");
        }
        println!();
    }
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
            d.noise.map(|n| format!(" ({})", fmt_noise(n))).unwrap_or_default()
        );
    }
    if let Some(acc) = &report.accuracy {
        println!("\n#### Accuracy Against Labels\n");
        println!(
            "{}{} of {} labeled frames scored\n",
            fmt_class_filter(&report.det_classes),
            acc.frames_scored,
            acc.frames_labeled
        );
        println!("| Class | Labeled | Base recall | Base precision | Cand recall | Cand precision |");
        println!("|---|---:|---:|---:|---:|---:|");
        for [name, labeled, br, bp, cr, cp] in accuracy_rows(acc) {
            println!("| `{name}` | {labeled} | {br} | {bp} | {cr} | {cp} |");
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
        if !ans.wrong.is_empty() {
            println!("\n#### Wrong Answers From The Candidate\n");
            println!("| Frame | Field | Expected | Baseline | Candidate |");
            println!("|---:|---|---|---|---|");
            for w in ans.wrong.iter().take(5) {
                let [field, expected, b, c] =
                    wrong_row(w).map(|cell| cell.replace('|', "\\|").replace('`', "'"));
                println!("| {} | `{field}` | `{expected}` | `{b}` | `{c}` |", w.frame_idx);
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
            println!("| `{}` | {:.1}% | {} |", f.field, f.agreement * 100.0, f.compared);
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
    let mut parts: Vec<String> =
        m.tolerances.iter().map(|(field, n)| format!("{field} within {n}")).collect();
    parts.extend(m.any_order.iter().map(|field| format!("{field} in any order")));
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

/// Field, expected, baseline and candidate, on one line each and cut if long.
fn wrong_row(w: &WrongAnswer) -> [String; 4] {
    let show = |value: Option<&serde_json::Value>| {
        let text = value.map_or("nothing".to_string(), |v| v.to_string());
        if text.chars().count() > 60 {
            format!("{}...", text.chars().take(57).collect::<String>())
        } else {
            text
        }
    };
    [w.field.clone(), show(Some(&w.expected)), show(w.baseline.as_ref()), show(w.candidate.as_ref())]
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
            setup_row(&SetupChange { setting: "s".to_string(), baseline: b, candidate: c })
        };
        assert_eq!(row(Some(json!(0.25)), None), ["s", "0.25", "-"]);
        assert_eq!(row(Some(json!("a\nb")), Some(json!("a"))), ["s", "a\\nb", "a"]);

        let long = |end: &str| Some(json!(format!("{}{end}", "é".repeat(200))));
        let [_, b, c] = row(long("one"), long("two"));
        assert!(b.starts_with("...") && b.ends_with("one") && b.chars().count() <= 46, "{b}");
        assert!(c.starts_with("...") && c.ends_with("two") && c.chars().count() <= 46, "{c}");
        let [_, b, _] = row(Some(json!(format!("x{}", "a".repeat(200)))), Some(json!("y")));
        assert!(b.starts_with('x') && b.ends_with("...") && b.chars().count() <= 46, "{b}");
    }
}
