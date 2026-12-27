//! Compares VLM answers with each other and with the right answers.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// The field name for answers that are plain text.
pub const TEXT_FIELD: &str = "(text)";

/// What counts as the same answer. By default values must be equal.
///
/// Fields are dotted paths, and a path also covers everything under it.
#[derive(Debug, Clone, Default, Serialize)]
pub struct VlmMatch {
    pub ignore_fields: Vec<String>,
    /// Largest difference between two numbers in a field that still counts as equal.
    pub tolerances: Vec<(String, f64)>,
    /// Fields whose lists match in any order. Lists inside those lists keep their order.
    pub any_order: Vec<String>,
    pub ignore_case: bool,
}

pub(crate) fn covers(path: &str, field: &str) -> bool {
    field
        .strip_prefix(path)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
}

impl VlmMatch {
    pub fn is_exact(&self) -> bool {
        self.tolerances.is_empty() && self.any_order.is_empty() && !self.ignore_case
    }

    pub(crate) fn same(&self, field: &str, a: &Value, b: &Value) -> bool {
        // The longest path is the most specific one.
        let tolerance = self
            .tolerances
            .iter()
            .filter(|(path, _)| covers(path, field))
            .max_by_key(|(path, _)| path.len())
            .map_or(0.0, |(_, t)| *t);
        match (a, b) {
            (Value::Array(a), Value::Array(b))
                if self.any_order.iter().any(|p| covers(p, field)) =>
            {
                a.len() == b.len() && pairs_up(a, b, |a, b| self.values_eq(a, b, tolerance))
            }
            _ => self.values_eq(a, b, tolerance),
        }
    }

    fn values_eq(&self, a: &Value, b: &Value, tolerance: f64) -> bool {
        match (a, b) {
            // 1 and 1.0 are the same number.
            (Value::Number(x), Value::Number(y)) => {
                x == y
                    || x.as_f64().zip(y.as_f64()).is_some_and(|(x, y)| {
                        // 0.92 - 0.91 comes out slightly over 0.01.
                        let rounding = 4.0 * f64::EPSILON * x.abs().max(y.abs());
                        x == y || (tolerance > 0.0 && (x - y).abs() <= tolerance + rounding)
                    })
            }
            (Value::String(x), Value::String(y)) => {
                x == y || (self.ignore_case && x.to_lowercase() == y.to_lowercase())
            }
            (Value::Array(x), Value::Array(y)) => {
                x.len() == y.len()
                    && x.iter()
                        .zip(y)
                        .all(|(x, y)| self.values_eq(x, y, tolerance))
            }
            (Value::Object(x), Value::Object(y)) => {
                x.len() == y.len()
                    && x.iter().all(|(k, v)| {
                        y.get(k)
                            .is_some_and(|other| self.values_eq(v, other, tolerance))
                    })
            }
            _ => a == b,
        }
    }

    /// The value to group equal answers by, or `None` for numbers and lists, which rarely repeat.
    fn category(&self, value: &Value) -> Option<Value> {
        match value {
            Value::String(s) if self.ignore_case => Some(Value::String(s.to_lowercase())),
            Value::Bool(_) | Value::String(_) | Value::Null => Some(value.clone()),
            _ => None,
        }
    }

    pub(crate) fn fields(&self, json: Option<&Value>) -> BTreeMap<String, Value> {
        let mut out = BTreeMap::new();
        if let Some(value) = json {
            flatten_json(String::new(), value.clone(), &self.ignore_fields, &mut out);
        }
        out
    }
}

/// Whether every item of `a` can be paired with its own item of `b`. With a tolerance, an item can
/// match several others, so taking the first match could miss a valid pairing.
fn pairs_up(a: &[Value], b: &[Value], same: impl Fn(&Value, &Value) -> bool) -> bool {
    fn place(
        i: usize,
        options: &[Vec<usize>],
        tried: &mut [bool],
        taken: &mut [Option<usize>],
    ) -> bool {
        options[i].iter().any(|&j| {
            if std::mem::replace(&mut tried[j], true) {
                return false;
            }
            let free = taken[j].is_none_or(|other| place(other, options, tried, taken));
            if free {
                taken[j] = Some(i);
            }
            free
        })
    }
    let options: Vec<Vec<usize>> = a
        .iter()
        .map(|x| (0..b.len()).filter(|&j| same(x, &b[j])).collect())
        .collect();
    let mut taken = vec![None; b.len()];
    (0..a.len()).all(|i| place(i, &options, &mut vec![false; b.len()], &mut taken))
}

/// Flattens JSON into dotted leaf paths. Arrays count as a single field.
pub(crate) fn flatten_json(
    path: String,
    value: Value,
    ignore: &[String],
    out: &mut BTreeMap<String, Value>,
) {
    if ignore.contains(&path) {
        return;
    }
    match value {
        Value::Object(map) if !map.is_empty() => {
            for (key, child) in map {
                let child_path = if path.is_empty() {
                    key
                } else {
                    format!("{path}.{key}")
                };
                flatten_json(child_path, child, ignore, out);
            }
        }
        leaf => {
            let name = if path.is_empty() {
                "(root)".to_string()
            } else {
                path
            };
            out.insert(name, leaf);
        }
    }
}

/// What a model answered on one frame.
#[derive(Debug, Clone)]
pub(crate) struct Reply {
    pub json: Option<Value>,
    pub text: String,
}

/// The right answers, by video frame starting at 0.
#[derive(Debug, Clone, Default)]
pub struct Answers {
    pub frames: BTreeMap<i64, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnswerLine {
    frame_idx: u64,
    answer: Value,
}

impl Answers {
    /// Reads JSON Lines such as `{"frame_idx": 0, "answer": {"hazard": true}}`.
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read answers file {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid answers file {}", path.display()))
    }

    fn parse(text: &str) -> Result<Self> {
        let mut frames = BTreeMap::new();
        for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let n = i + 1;
            let AnswerLine { frame_idx, answer } =
                serde_json::from_str(line).with_context(|| format!("line {n}"))?;
            match &answer {
                Value::Object(map) if map.is_empty() => bail!("line {n}: the answer has no fields"),
                Value::Object(_) | Value::Array(_) | Value::String(_) => {}
                _ => bail!("line {n}: an answer must be an object, a list or text in quotes"),
            }
            let frame_idx = i64::try_from(frame_idx).with_context(|| format!("line {n}"))?;
            if frames.insert(frame_idx, answer).is_some() {
                bail!("line {n}: frame {frame_idx} already has an answer");
            }
        }
        if frames.is_empty() {
            bail!("there are no answers in it");
        }
        Ok(Self { frames })
    }
}

/// Both runs scored against the right answers, on the frames that both processed.
#[derive(Debug, Clone, Serialize)]
pub struct AnswerReport {
    pub frames_with_answers: u64,
    pub frames_scored: u64,
    /// Like `DiffReport::compared_share`, for frames with answers only.
    pub compared_share: Option<f64>,
    /// Share of the expected fields that were right, averaged over frames.
    pub baseline: Option<f64>,
    pub candidate: Option<f64>,
    pub fields: Vec<FieldAccuracy>,
    /// Each value that `true`/`false`, text and null fields should have had. Worst for the
    /// candidate first.
    pub values: Vec<ValueRecall>,
    /// The candidate's first wrong answers, starting with the ones the baseline got right.
    pub wrong: Vec<WrongAnswer>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FieldAccuracy {
    pub field: String,
    pub baseline: f64,
    pub candidate: f64,
    pub frames: u64,
}

/// Of the frames where `field` should have been `value`, the share each run got right.
#[derive(Debug, Clone, Serialize)]
pub struct ValueRecall {
    pub field: String,
    pub value: Value,
    pub baseline: f64,
    pub candidate: f64,
    pub frames: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct WrongAnswer {
    pub frame_idx: i64,
    pub field: String,
    pub expected: Value,
    /// `None` when the run's answer doesn't have this field.
    pub baseline: Option<Value>,
    pub candidate: Option<Value>,
    pub baseline_right: bool,
}

const MAX_WRONG: usize = 10;

/// Only fields in the right answer count, so an answer can leave out free text. A frame without a
/// reply gets every field wrong.
pub(crate) fn score_answers<'a>(
    answers: impl Iterator<Item = (i64, &'a Value)>,
    baseline: &BTreeMap<i64, Reply>,
    candidate: &BTreeMap<i64, Reply>,
    matching: &VlmMatch,
) -> AnswerReport {
    let mut scores = [0.0; 2];
    let mut frames_scored = 0u64;
    let mut by_field: BTreeMap<String, ([u64; 2], u64)> = BTreeMap::new();
    let mut by_value: BTreeMap<(String, String), (Value, [u64; 2], u64)> = BTreeMap::new();
    let mut wrong = Vec::new();
    for (frame_idx, answer) in answers {
        let is_text = answer.is_string();
        let expected = if is_text {
            BTreeMap::from([(
                TEXT_FIELD.to_string(),
                trimmed(answer.as_str().unwrap_or_default()),
            )])
        } else {
            matching.fields(Some(answer))
        };
        if expected.is_empty() {
            continue;
        }
        frames_scored += 1;
        let mut found = [baseline, candidate].map(|run| match run.get(&frame_idx) {
            Some(r) if is_text => BTreeMap::from([(TEXT_FIELD.to_string(), trimmed(&r.text))]),
            Some(r) => matching.fields(r.json.as_ref()),
            None => BTreeMap::new(),
        });
        let total = expected.len() as f64;
        let mut matched = [0u64; 2];
        for (field, want) in expected {
            let [b, c] = found.each_mut().map(|f| f.remove(&field));
            let right = [&b, &c].map(|got| {
                got.as_ref()
                    .is_some_and(|got| matching.same(&field, &want, got))
            });
            let counts = by_field.entry(field.clone()).or_default();
            counts.1 += 1;
            for i in 0..2 {
                counts.0[i] += right[i] as u64;
                matched[i] += right[i] as u64;
            }
            if let Some(value) = matching.category(&want) {
                let key = (field.clone(), value.to_string());
                let (_, matched, frames) = by_value.entry(key).or_insert((value, [0; 2], 0));
                *frames += 1;
                for i in 0..2 {
                    matched[i] += right[i] as u64;
                }
            }
            if !right[1] {
                wrong.push(WrongAnswer {
                    frame_idx,
                    field,
                    expected: want,
                    baseline: b,
                    candidate: c,
                    baseline_right: right[0],
                });
            }
        }
        for i in 0..2 {
            scores[i] += matched[i] as f64 / total;
        }
    }
    // Stable, so each half stays in frame order.
    wrong.sort_by_key(|w| !w.baseline_right);
    wrong.truncate(MAX_WRONG);
    let mut values: Vec<ValueRecall> = by_value
        .into_iter()
        .map(|((field, _), (value, [b, c], frames))| ValueRecall {
            field,
            value,
            baseline: b as f64 / frames as f64,
            candidate: c as f64 / frames as f64,
            frames,
        })
        .collect();
    values.sort_by(|a, b| a.candidate.total_cmp(&b.candidate));
    let [baseline, candidate] =
        scores.map(|s| (frames_scored > 0).then_some(s / frames_scored as f64));
    AnswerReport {
        frames_with_answers: 0,
        frames_scored,
        compared_share: None,
        baseline,
        candidate,
        fields: by_field
            .into_iter()
            .map(|(field, ([b, c], frames))| FieldAccuracy {
                field,
                baseline: b as f64 / frames as f64,
                candidate: c as f64 / frames as f64,
                frames,
            })
            .collect(),
        values,
        wrong,
    }
}

fn trimmed(text: &str) -> Value {
    Value::String(text.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tolerance_only_loosens_its_own_field() {
        let m = VlmMatch {
            tolerances: vec![
                ("score".into(), 0.01),
                ("box".into(), 5.0),
                ("box.x".into(), 1.0),
            ],
            ..Default::default()
        };
        assert!(m.same("score", &json!(0.91), &json!(0.92)));
        assert!(!m.same("score", &json!(0.91), &json!(0.93)));
        assert!(!m.same("scores", &json!(0.91), &json!(0.92)));
        assert!(!m.same("score", &json!("0.91"), &json!(0.91)));
        assert!(m.same("box.y", &json!(10), &json!(15)));
        assert!(!m.same("box.x", &json!(10), &json!(15)));
        assert!(m.same("box", &json!([10, 20]), &json!([12, 16.5])));
        // Large ids stay exact without a tolerance.
        assert!(!m.same(
            "id",
            &json!(9007199254740991i64),
            &json!(9007199254740990i64)
        ));
        assert!(m.same("id", &json!(1), &json!(1.0)));
    }

    #[test]
    fn case_and_list_order_only_matter_unless_allowed() {
        let exact = VlmMatch::default();
        let loose = VlmMatch {
            any_order: vec!["tags".into()],
            ignore_case: true,
            ..Default::default()
        };
        assert!(!exact.same("a", &json!("Red"), &json!("red")));
        assert!(loose.same("a", &json!("Red"), &json!("red")));
        assert!(!exact.same("tags", &json!(["a", "b"]), &json!(["b", "a"])));
        assert!(loose.same("tags", &json!(["a", "b"]), &json!(["B", "a"])));
        assert!(!loose.same("other", &json!(["a", "b"]), &json!(["b", "a"])));
        assert!(!loose.same("tags", &json!(["a", "a", "b"]), &json!(["a", "b", "b"])));
        assert!(!loose.same("tags", &json!(["a"]), &json!(["a", "a"])));
        // A box inside a list keeps its order.
        assert!(!loose.same("tags", &json!([[1, 2]]), &json!([[2, 1]])));
    }

    #[test]
    fn any_order_finds_a_pairing_when_items_match_more_than_one() {
        let m = VlmMatch {
            tolerances: vec![("n".into(), 1.0)],
            any_order: vec!["n".into()],
            ..Default::default()
        };
        // 2 fits both 1 and 3, but 1 only fits 1 or 2.
        assert!(m.same("n", &json!([2, 1]), &json!([1, 3])));
        assert!(!m.same("n", &json!([2, 1]), &json!([3, 3])));
    }

    #[test]
    fn bad_answer_files_are_rejected() {
        for (text, expected) in [
            ("", "no answers"),
            ("{\"frame_idx\": 0, \"answer\": {}}", "no fields"),
            ("{\"frame_idx\": 0, \"answer\": 3}", "quotes"),
            (
                "{\"frame_idx\": 0, \"answer\": \"a\"}\n\n{\"frame_idx\": 0, \"answer\": \"b\"}",
                "line 3",
            ),
            ("{\"frame_idx\": -1, \"answer\": \"a\"}", "line 1"),
            (
                "{\"frame_idx\": 0, \"answer\": \"a\", \"extra\": 1}",
                "extra",
            ),
        ] {
            let err = format!("{:#}", Answers::parse(text).unwrap_err());
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn a_perfect_run_scores_exactly_one() {
        for n in 1..60 {
            let text = Value::from_iter((0..n).map(|i| (format!("f{i}"), i))).to_string();
            let answer: Value = serde_json::from_str(&text).unwrap();
            let run = BTreeMap::from([(
                0,
                Reply {
                    json: Some(answer.clone()),
                    text,
                },
            )]);
            let r = score_answers([(0, &answer)].into_iter(), &run, &run, &VlmMatch::default());
            assert_eq!(r.candidate, Some(1.0), "{n} fields");
        }
    }

    #[test]
    fn values_are_scored_one_by_one() {
        let answers = Answers::parse(
            r#"{"frame_idx": 0, "answer": {"color": "Red", "n": 1, "tags": ["a"]}}
{"frame_idx": 1, "answer": {"color": "red", "zone": null}}
{"frame_idx": 2, "answer": {"color": "blue"}}
{"frame_idx": 3, "answer": " Clear "}"#,
        )
        .unwrap();
        let reply = |v: Value| Reply {
            text: v.to_string(),
            json: Some(v),
        };
        let base = BTreeMap::from([
            (0, reply(json!({"color": "red"}))),
            (2, reply(json!({"color": "blue"}))),
        ]);
        let cand = BTreeMap::from([
            (0, reply(json!({"color": "red"}))),
            (1, reply(json!({"color": "RED", "zone": null}))),
            (
                3,
                Reply {
                    text: "Clear".to_string(),
                    json: None,
                },
            ),
        ]);
        let score = |ignore_case| {
            let m = VlmMatch {
                ignore_case,
                ..Default::default()
            };
            let r = score_answers(
                answers.frames.iter().map(|(i, a)| (*i, a)),
                &base,
                &cand,
                &m,
            );
            r.values
                .into_iter()
                .map(|v| {
                    (
                        v.field,
                        v.value.to_string(),
                        v.frames,
                        v.baseline,
                        v.candidate,
                    )
                })
                .collect::<Vec<_>>()
        };
        let row = |f: &str, v: &str, n, b, c| (f.to_string(), v.to_string(), n, b, c);
        // Numbers and lists aren't categories. The worst for the candidate come first.
        assert_eq!(
            score(true),
            [
                row("color", "\"blue\"", 1, 1.0, 0.0),
                row("(text)", "\"clear\"", 1, 0.0, 1.0),
                row("color", "\"red\"", 2, 0.5, 1.0),
                row("zone", "null", 1, 0.0, 1.0),
            ]
        );
        assert_eq!(score(false).len(), 5, "Red and red are different");
    }

    #[test]
    fn only_expected_fields_are_scored() {
        let reply = |text: &str| Reply {
            json: crate::vlm::extract_structured_json(text)
                .map(|j| serde_json::from_str(&j).unwrap()),
            text: text.to_string(),
        };
        let answers = Answers::parse(
            "{\"frame_idx\": 0, \"answer\": {\"hazard\": true, \"count\": 2}}\n{\"frame_idx\": 1, \"answer\": \"Clear\"}\n{\"frame_idx\": 2, \"answer\": {\"hazard\": false}}",
        )
        .unwrap();
        let base = BTreeMap::from([
            (0, reply(r#"{"hazard": true, "count": 2, "summary": "x"}"#)),
            (1, reply(" Clear ")),
        ]);
        let cand = BTreeMap::from([
            (0, reply(r#"{"hazard": true, "count": 3}"#)),
            (1, reply("Clear")),
            (2, reply(r#"{"hazard": false}"#)),
        ]);
        let r = score_answers(
            answers.frames.iter().map(|(i, a)| (*i, a)),
            &base,
            &cand,
            &VlmMatch::default(),
        );
        assert_eq!(r.frames_scored, 3);
        assert!((r.baseline.unwrap() - 2.0 / 3.0).abs() < 1e-9);
        assert!((r.candidate.unwrap() - 2.5 / 3.0).abs() < 1e-9);
        assert_eq!(r.wrong.len(), 1);
        let w = &r.wrong[0];
        assert_eq!(
            (w.frame_idx, w.field.as_str(), w.baseline_right),
            (0, "count", true)
        );
        assert_eq!((&w.expected, &w.candidate), (&json!(2), &Some(json!(3))));
        let hazard = r.fields.iter().find(|f| f.field == "hazard").unwrap();
        assert_eq!(
            (hazard.baseline, hazard.candidate, hazard.frames),
            (0.5, 1.0, 2)
        );
    }
}
