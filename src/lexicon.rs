//! Dictionary frequency and adjacent-word evidence. These are lexical priors,
//! not corpus frequencies or a grammaticality classifier.
use crate::CodeTable;
use std::collections::HashMap;

#[derive(Default)]
pub struct Lexicon {
    words: HashMap<String, u64>,
    pairs: HashMap<String, HashMap<String, u64>>,
}

impl Lexicon {
    pub fn from_table(table: &CodeTable) -> Self {
        let mut result = Self::default();
        for entry in table.entries() {
            let frequency = result.words.entry(entry.text.clone()).or_default();
            *frequency = (*frequency).max(entry.frequency);
        }
        // Longer dictionary phrases provide limited evidence for adjacent words.
        // Exclude the complete phrase when splitting, otherwise no pairs emerge.
        for (phrase, frequency) in &result.words {
            if !(3..=24).contains(&phrase.chars().count()) {
                continue;
            }
            let words = result.split(phrase, true);
            for pair in words.windows(2) {
                if result.words.contains_key(pair[0]) && result.words.contains_key(pair[1]) {
                    *result
                        .pairs
                        .entry(pair[0].into())
                        .or_default()
                        .entry(pair[1].into())
                        .or_default() += frequency.max(&1);
                }
            }
        }
        result
    }

    fn split<'a>(&self, text: &'a str, exclude_whole: bool) -> Vec<&'a str> {
        let boundaries: Vec<_> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(text.len()))
            .collect();
        let n = boundaries.len() - 1;
        let mut best = vec![(f64::NEG_INFINITY, 0); n + 1];
        best[0].0 = 0.;
        for end in 1..=n {
            for start in end.saturating_sub(8)..end {
                if exclude_whole && start == 0 && end == n {
                    continue;
                }
                let word = &text[boundaries[start]..boundaries[end]];
                let frequency = self.words.get(word);
                if frequency.is_none() && end != start + 1 {
                    continue;
                }
                let reward = frequency.map_or(0., |f| {
                    0.25 * (end - start - 1) as f64 + 0.04 * (*f as f64).ln_1p().min(6.)
                });
                let score = best[start].0 + reward;
                if score > best[end].0 {
                    best[end] = (score, start);
                }
            }
        }
        let mut words = Vec::new();
        let mut end = n;
        while end > 0 {
            let start = best[end].1;
            words.push(&text[boundaries[start]..boundaries[end]]);
            end = start;
        }
        words.reverse();
        words
    }

    pub fn adjustment(&self, context: &str, text: &str) -> f64 {
        let words = self.split(text, false);
        let mut score = words
            .iter()
            .map(|word| {
                self.words.get(*word).map_or(0., |f| {
                    0.25 * word.chars().count().saturating_sub(1) as f64
                        + 0.04 * (*f as f64).ln_1p().min(6.)
                })
            })
            .sum::<f64>();
        let context_words = self.split(context, false);
        let mut previous = context_words.last().copied();
        for word in words {
            if let Some(count) = previous
                .and_then(|p| self.pairs.get(p))
                .and_then(|pairs| pairs.get(word))
            {
                score += 0.08 * (*count as f64).ln_1p().min(6.);
            }
            previous = Some(word);
        }
        // Dictionary-derived counts are weak evidence, especially for names.
        0.1 * score
    }

    pub fn word_ends(&self, text: &str) -> Vec<usize> {
        let mut end = 0;
        self.split(text, false)
            .into_iter()
            .map(|word| {
                end += word.len();
                end
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn phrases_frequencies_and_context_pairs_add_evidence_without_banning_unknowns() {
        let table = CodeTable::from_reader(
            Cursor::new("a\t查看\t50\nb\t文件\t40\nc\t全集\t1\nd\t查看文件\t20\n"),
            false,
        )
        .unwrap();
        let lexicon = Lexicon::from_table(&table);
        assert!(lexicon.adjustment("", "查看") > lexicon.adjustment("", "全集"));
        assert!(lexicon.adjustment("查看", "文件") > lexicon.adjustment("全集", "文件"));
        assert!(lexicon.adjustment("", "查看文件") > lexicon.adjustment("", "查全看集"));
        assert_eq!(lexicon.adjustment("", "龘靐"), 0.);
    }
}
