//! z 前缀拼音反查；只查单字，不参与五笔模型评分。

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::CodeTable;

pub struct ReverseLookup {
    syllables: BTreeMap<String, Vec<(String, String, u64)>>,
}

impl ReverseLookup {
    pub fn new(wubi: &CodeTable, pinyin: &CodeTable) -> Self {
        let mut codes: HashMap<&str, Vec<&str>> = HashMap::new();
        for entry in wubi.entries() {
            if entry.text.chars().count() == 1 && entry.code.len() <= 4 {
                codes.entry(&entry.text).or_default().push(&entry.code);
            }
        }
        for codes in codes.values_mut() {
            codes.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            codes.dedup();
        }
        let mut syllables: BTreeMap<String, Vec<(String, String, u64)>> = BTreeMap::new();
        for entry in pinyin.entries().filter(|e| e.text.chars().count() == 1) {
            let annotation = codes
                .get(entry.text.as_str())
                .map(|c| c.join(" / "))
                .unwrap_or_default();
            syllables.entry(entry.code.clone()).or_default().push((
                entry.text.clone(),
                annotation,
                entry.frequency,
            ));
        }
        Self { syllables }
    }

    /// 完整音节优先，随后显示该拼音前缀的补全；多音字只出现一次。
    pub fn candidates(&self, keys: &str) -> (Vec<String>, Vec<String>) {
        let Some(pinyin) = keys.strip_prefix('z') else {
            return (Vec::new(), Vec::new());
        };
        let exact = pinyin.ends_with('\'');
        let pinyin = pinyin.trim_end_matches('\'');
        if pinyin.is_empty() || !pinyin.bytes().all(|b| b.is_ascii_lowercase()) {
            return (Vec::new(), Vec::new());
        }
        let mut matches: Vec<_> = self
            .syllables
            .range(pinyin.to_owned()..)
            .take_while(|(syllable, _)| syllable.starts_with(pinyin))
            .filter(|(syllable, _)| !exact || syllable.as_str() == pinyin)
            .flat_map(|(syllable, rows)| {
                rows.iter()
                    .map(move |row| (syllable.as_str() == pinyin, row))
            })
            .collect();
        matches.sort_by(|(exact_a, a), (exact_b, b)| {
            exact_b
                .cmp(exact_a)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut seen = HashSet::new();
        let mut texts = Vec::new();
        let mut codes = Vec::new();
        for (_, (text, code, _)) in matches {
            if seen.insert(text) {
                texts.push(text.clone());
                codes.push(code.clone());
            }
        }
        (texts, codes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_lookup_uses_full_wubi_codes_and_retains_missing_characters() {
        let table =
            CodeTable::from_reader(std::io::Cursor::new("wq\t你\nwqiy\t你\nwqi\t你\n"), false)
                .unwrap();
        let pinyin = CodeTable::from_reader(
            std::io::Cursor::new("ni\t你\t10\nni\t泥\t5\nnian\t年\t9\n"),
            false,
        )
        .unwrap();
        let lookup = ReverseLookup::new(&table, &pinyin);
        let (texts, codes) = lookup.candidates("zni'");
        let position = texts.iter().position(|t| t == "你").unwrap();
        assert_eq!(codes[position], "wqiy / wqi / wq");
        assert!(texts.contains(&"泥".into()));
        assert!(!texts.contains(&"年".into()));
        assert_eq!(texts.len(), texts.iter().collect::<HashSet<_>>().len());
        assert!(lookup.candidates("zn").0.contains(&"年".into()));
        for keys in ["z", "ni", "z?", "zNI"] {
            assert!(lookup.candidates(keys).0.is_empty());
        }
    }
}
