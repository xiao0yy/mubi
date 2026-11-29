//! Candidate selection is separate from the search pool and offline recall.
use crate::{lexicon::Lexicon, llm_search::LlmCandidate};
use std::{collections::HashSet, ops::Range};

pub struct Choice {
    pub text: String,
    pub consumed: usize,
    pub completion: Option<String>,
    pub edit: Option<WordEdit>,
}

#[derive(Clone, Debug)]
pub struct WordEdit {
    pub(crate) range: Range<usize>,
    pub(crate) replacement: String,
}

impl WordEdit {
    pub(crate) fn apply(&self, sentence: &str) -> String {
        let mut edited = sentence.to_owned();
        edited.replace_range(self.range.clone(), &self.replacement);
        edited
    }

    pub(crate) fn matches(&self, base: &str, target: &str) -> bool {
        let (Some(prefix), Some(suffix)) =
            (base.get(..self.range.start), base.get(self.range.end..))
        else {
            return false;
        };
        target
            .strip_prefix(prefix)
            .and_then(|s| s.strip_suffix(suffix))
            == Some(self.replacement.as_str())
    }

    fn between(keys: &str, first: &LlmCandidate, other: &LlmCandidate) -> Option<Self> {
        if first.completion.is_some()
            || other.completion.is_some()
            || first.segments.len() != other.segments.len()
        {
            return None;
        }
        let (mut key_end, mut offset, mut edit) = (0, 0, None);
        for (a, b) in first.segments.iter().zip(&other.segments) {
            if a.start != key_end
                || (a.start, a.end, &a.code) != (b.start, b.end, &b.code)
                || keys.get(a.start..a.end) != Some(a.code.as_str())
                || !first.text.get(offset..)?.starts_with(&a.text)
            {
                return None;
            }
            let end = offset + a.text.len();
            if a.text != b.text {
                if edit.is_some() {
                    return None;
                }
                edit = Some(Self {
                    range: offset..end,
                    replacement: b.text.clone(),
                });
            }
            key_end = a.end;
            offset = end;
        }
        edit.filter(|e| {
            key_end == keys.len()
                && offset == first.text.len()
                && e.matches(&first.text, &other.text)
        })
    }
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
                edit: None,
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
            edit: if rank == 0 {
                None
            } else {
                WordEdit::between(keys, first, candidate)
            },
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
                edit: None,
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
    fn word_edit_preserves_repeated_words_and_requires_the_same_exact_key_path() {
        let keys = "abbcd";
        let table = CodeTable::from_reader(Cursor::new("a\t甲\nbb\t甲\nbb\t乙丙\ncd\t丁\n"), false)
            .unwrap();
        let lexicon = Lexicon::from_table(&table);
        let first = LlmCandidate {
            text: "甲甲丁".into(),
            completion: None,
            score: 0.,
            segments: [(0, 1, "甲"), (1, 3, "甲"), (3, 5, "丁")]
                .into_iter()
                .map(|(start, end, text)| CodeGraphEdge {
                    start,
                    end,
                    code: keys[start..end].into(),
                    text: text.into(),
                })
                .collect(),
        };
        let mut other = first.clone();
        other.segments[1].text = "乙丙".into();
        other.text = "甲乙丙丁".into();
        let mut state = crate::ime::Composition::new();
        state.keys = keys.into();
        assert!(state.update_choices(
            keys,
            choices(keys, &[first.clone(), other.clone()], &lexicon)
        ));
        assert_eq!(state.candidate_label(1), "第2字起　甲 → 乙丙");
        assert_eq!(
            state
                .handle(crate::ime::Key::Text("2".into()))
                .commit
                .as_deref(),
            Some("甲乙丙丁")
        );
        assert_eq!(state.context, "甲乙丙丁");

        other.completion = Some("abbcde".into());
        assert!(WordEdit::between(keys, &first, &other).is_none());
        other.completion = None;
        other.segments[0].text = "乙".into();
        other.text = "乙乙丙丁".into();
        assert!(WordEdit::between(keys, &first, &other).is_none());
        other.segments.remove(0);
        assert!(WordEdit::between(keys, &first, &other).is_none());
    }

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
