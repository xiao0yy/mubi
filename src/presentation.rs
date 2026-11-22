//! Candidate selection is separate from the search pool and offline recall.
use crate::{lexicon::Lexicon, llm_search::LlmCandidate};
use std::collections::HashSet;

pub struct Choice {
    pub text: String,
    pub consumed: usize,
    pub completion: Option<String>,
}

/// Show leading sentences, legal word-boundary prefixes, then remaining sentences.
/// The score gap is a display policy, not a calibrated probability.
pub fn choices(keys: &str, candidates: &[LlmCandidate], lexicon: &Lexicon) -> Vec<Choice> {
    choices_by_score(keys, candidates, lexicon, &HashMap::new())
}

use std::collections::HashMap;

/// Hybrid decoding uses its primary word probability to judge alternative coverage;
/// neural rescoring must not hide a plausible word alternative on its own.
pub fn choices_by_score(
    keys: &str,
    candidates: &[LlmCandidate],
    lexicon: &Lexicon,
    primary: &HashMap<&str, f64>,
) -> Vec<Choice> {
    if keys.len() <= 4 {
        return candidates
            .iter()
            .map(|c| Choice {
                text: c.text.clone(),
                consumed: keys.len(),
                completion: c.completion.clone(),
            })
            .collect();
    }
    let Some(first) = candidates.first() else {
        return Vec::new();
    };
    let mut result = Vec::new();
    let mut remaining = Vec::new();
    let mut seen = HashSet::new();
    let first_score = primary
        .get(first.text.as_str())
        .copied()
        .unwrap_or(first.score);
    for (rank, candidate) in candidates.iter().enumerate() {
        if !seen.insert((candidate.text.clone(), keys.len())) {
            continue;
        }
        let score = primary
            .get(candidate.text.as_str())
            .copied()
            .unwrap_or(candidate.score);
        let choice = Choice {
            text: candidate.text.clone(),
            consumed: keys.len(),
            completion: candidate.completion.clone(),
        };
        if rank < 3 && first_score - score <= 3.0 {
            result.push(choice);
        } else {
            remaining.push(choice);
        }
    }
    let boundaries = lexicon.word_ends(&first.text);
    let mut prefixes = Vec::new();
    let mut text = String::new();
    let mut position = 0;
    for segment in &first.segments {
        // Never infer a code offset from Chinese character count.
        if segment.start != position
            || keys.get(segment.start..segment.end) != Some(segment.code.as_str())
        {
            break;
        }
        position = segment.end;
        text.push_str(&segment.text);
        if position < keys.len() && boundaries.contains(&text.len()) && text.chars().count() >= 2 {
            prefixes.push(Choice {
                text: text.clone(),
                consumed: position,
                completion: None,
            });
        }
    }
    for prefix in prefixes.into_iter().rev().take(4) {
        if seen.insert((prefix.text.clone(), prefix.consumed)) {
            result.push(prefix);
        }
    }
    result.extend(remaining);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CodeTable, decoder::CodeGraphEdge};
    use std::io::Cursor;

    #[test]
    fn low_scoring_sentences_remain_selectable_after_prefixes() {
        let table = CodeTable::from_reader(
            Cursor::new("ab\t查看\t20\nc\t文\ncd\t文件\t20\ne\t件\n"),
            false,
        )
        .unwrap();
        let lexicon = Lexicon::from_table(&table);
        let first = LlmCandidate {
            text: "查看文件".into(),
            completion: None,
            score: -4.,
            segments: vec![
                CodeGraphEdge {
                    start: 0,
                    end: 2,
                    code: "ab".into(),
                    text: "查看".into(),
                },
                CodeGraphEdge {
                    start: 2,
                    end: 3,
                    code: "c".into(),
                    text: "文".into(),
                },
                CodeGraphEdge {
                    start: 3,
                    end: 5,
                    code: "de".into(),
                    text: "件".into(),
                },
            ],
        };
        let mut bad = first.clone();
        bad.text = "乱码拼接".into();
        bad.score = -20.;
        let pool = vec![first, bad];
        let shown = choices("abcde", &pool, &lexicon);
        assert_eq!(pool.len(), 2);
        assert_eq!(
            shown
                .iter()
                .map(|c| (c.text.as_str(), c.consumed))
                .collect::<Vec<_>>(),
            [("查看文件", 5), ("查看", 2), ("乱码拼接", 5)]
        );
        assert_eq!(choices("ab", &pool, &lexicon).len(), 2);
        let primary = [(pool[0].text.as_str(), -5.), (pool[1].text.as_str(), -6.)]
            .into_iter()
            .collect();
        let shown = choices_by_score("abcde", &pool, &lexicon, &primary);
        assert_eq!(shown[1].text, "乱码拼接");
    }
}
