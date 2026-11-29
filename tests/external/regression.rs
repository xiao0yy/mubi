use crate::{
    engine::{Args, ResultRow, Session},
    ime::{Composition, Key, PAGE_SIZE},
    lexicon::Lexicon,
    llm_search::Error,
    presentation::choices_by_score,
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufRead, BufWriter, Write},
    path::Path,
};

#[derive(Parser)]
struct Options {
    #[command(flatten)]
    engine: Args,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    dataset: String,
    keys: String,
    context: String,
    text: String,
    baseline_rank: usize,
    local_edit: bool,
}

fn check_local(case: &Case, baseline: &ResultRow, lexicon: &Lexicon) -> Result<(), Error> {
    let primary = baseline
        .score_breakdown
        .iter()
        .map(|s| (s.text.as_str(), s.word))
        .collect();
    let mut state = Composition::new();
    for key in case.keys.chars() {
        state.handle(Key::Text(key.to_string()));
    }
    let choices = choices_by_score(&case.keys, &baseline.candidates, lexicon, &primary);
    assert!(state.update_choices(&case.keys, choices), "{}", case.id);
    let index = state
        .candidates
        .iter()
        .position(|c| c == &case.text)
        .ok_or("答案不在菜单里")?;
    if case.keys.len() <= 4 {
        // One frozen case is an entire dictionary entry with no surrounding sentence.
        let target = baseline
            .candidates
            .iter()
            .find(|c| c.text == case.text)
            .unwrap();
        assert_eq!(target.segments.len(), 1);
        assert_eq!(target.segments[0].code, case.keys);
        assert!(state.word_edit(index).is_none());
    } else {
        let edit = state.word_edit(index).ok_or("答案没有局部改词入口")?;
        let first = &state.candidates[0];
        let prefix = &first[..edit.range.start];
        let suffix = &first[edit.range.end..];
        assert!(!prefix.is_empty() || !suffix.is_empty());
        assert_ne!(first[edit.range.clone()], edit.replacement);
        assert_eq!(
            format!("{prefix}{}{suffix}", edit.replacement),
            case.text,
            "{}",
            case.id
        );
    }
    for _ in 0..index / PAGE_SIZE {
        state.handle(Key::PageDown);
    }
    let action = state.handle(Key::Text((index % PAGE_SIZE + 1).to_string()));
    assert_eq!(
        action.commit.as_deref(),
        Some(case.text.as_str()),
        "{}",
        case.id
    );
    assert!(state.keys.is_empty(), "{}", case.id);
    Ok(())
}

#[derive(Default, Serialize)]
struct Counts {
    total: usize,
    correct: usize,
    fixed: usize,
    broken: usize,
}

impl Counts {
    fn record(&mut self, before: bool, after: bool) {
        self.total += 1;
        self.correct += usize::from(after);
        self.fixed += usize::from(!before && after);
        self.broken += usize::from(before && !after);
    }
}

#[test]
#[ignore = "requires tools/prepare-external-regression and build/prepare-resources"]
fn external_baseline() -> Result<(), Error> {
    let dir = Path::new("target/external-regression");
    let input = io::BufReader::new(fs::File::open(dir.join("cases.jsonl"))?);
    let mut args = Options::parse_from(["regression", "--mode", "hybrid-search"]).engine;
    args.ranker = Some("target/resources/models/word-ranker.json".into());
    let mut session = Session::load(&args)?;
    let lexicon = Lexicon::from_table(session.decoder.code_table());
    let mut output = tempfile::NamedTempFile::new_in(dir)?;
    let mut rows = BufWriter::new(output.as_file_mut());
    let mut results: BTreeMap<String, BTreeMap<&str, Counts>> = BTreeMap::new();
    let (mut local, mut short, mut promoted) = (0, 0, 0);
    let mut regressions = Vec::new();
    let mut lost_from_top10 = Vec::new();
    for line in input.lines() {
        let case: Case = serde_json::from_str(&line?)?;
        session.reset(&case.context)?;
        let base = session.decode(&case.context, &case.keys)?;
        let top = &base.candidates.first().ok_or("缺少首选")?.text;
        let correct = *top == case.text;
        let counts = results.entry(case.dataset.clone()).or_default();
        counts
            .entry("baseline")
            .or_default()
            .record(case.baseline_rank == 1, correct);
        if case.baseline_rank == 1 && !correct {
            regressions.push(case.id.clone());
        }
        if (1..=10).contains(&case.baseline_rank)
            && !base.candidates.iter().take(10).any(|c| c.text == case.text)
        {
            lost_from_top10.push(case.id.clone());
        }
        if case.local_edit {
            if correct {
                promoted += 1;
            } else {
                check_local(&case, &base, &lexicon).map_err(|e| format!("{}: {e}", case.id))?;
                if case.keys.len() <= 4 {
                    short += 1;
                } else {
                    local += 1;
                }
            }
        }
        let row = serde_json::json!({"id":case.id,"gold":case.text,"baseline":top});
        serde_json::to_writer(&mut rows, &row)?;
        writeln!(rows)?;
    }
    rows.flush()?;
    drop(rows);
    output.persist(dir.join("baseline.jsonl"))?;
    assert_eq!(results["shu"]["baseline"].total, 2484);
    assert_eq!(results["wan"]["baseline"].total, 246);
    assert_eq!(local + short + promoted, 107);
    let summary = serde_json::json!({
        "datasets": results, "local_edits_verified": local, "whole_entry_verified":short, "already_top1": promoted
    });
    let summary = serde_json::to_string_pretty(&summary)?;
    fs::write(dir.join("baseline-summary.json"), &summary)?;
    println!("{summary}");
    assert!(
        regressions.is_empty(),
        "此前正确的首选变错: {regressions:?}"
    );
    assert!(
        lost_from_top10.is_empty(),
        "正确答案跌出前十: {lost_from_top10:?}"
    );
    Ok(())
}
