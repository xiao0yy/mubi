//! z 前缀拼音反查，候选显示对应的五笔编码。

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::CodeTable;

struct Candidate {
    text: String,
    wubi: String,
    frequency: u64,
}

pub struct ReverseLookup {
    syllables: BTreeMap<String, Vec<Candidate>>,
    phrases: HashMap<String, Vec<(Vec<usize>, Candidate)>>,
}

fn spelling(reading: &str) -> (String, Vec<usize>) {
    let mut letters = String::new();
    let mut boundaries = Vec::new();
    for syllable in reading.split([' ', '\'']).filter(|s| !s.is_empty()) {
        if !letters.is_empty() {
            boundaries.push(letters.len());
        }
        letters.push_str(syllable);
    }
    (letters, boundaries)
}

impl ReverseLookup {
    pub fn new(wubi: &CodeTable, pinyin: &CodeTable) -> Self {
        let mut codes: HashMap<&str, Vec<&str>> = HashMap::new();
        for entry in wubi.entries() {
            if entry.code.len() <= 4 {
                codes.entry(&entry.text).or_default().push(&entry.code);
            }
        }
        for codes in codes.values_mut() {
            codes.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            codes.dedup();
        }
        let mut index = Self {
            syllables: BTreeMap::new(),
            phrases: HashMap::new(),
        };
        for entry in pinyin.entries() {
            let candidate = Candidate {
                text: entry.text.clone(),
                wubi: codes
                    .get(entry.text.as_str())
                    .map(|c| c.join(" / "))
                    .unwrap_or_default(),
                frequency: entry.frequency,
            };
            if entry.text.chars().count() == 1 {
                index
                    .syllables
                    .entry(entry.code.clone())
                    .or_default()
                    .push(candidate);
            } else {
                let (letters, boundaries) = spelling(&entry.code);
                index
                    .phrases
                    .entry(letters)
                    .or_default()
                    .push((boundaries, candidate));
            }
        }
        index
    }

    /// 完整读音优先，单字也提供前缀补全。显式分音符必须落在词典的音节边界。
    pub fn candidates(&self, keys: &str) -> (Vec<String>, Vec<String>) {
        let Some(pinyin) = keys.strip_prefix('z') else {
            return (Vec::new(), Vec::new());
        };
        let exact = pinyin.ends_with('\'');
        let pinyin = pinyin.strip_suffix('\'').unwrap_or(pinyin);
        if !pinyin
            .split('\'')
            .all(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase()))
        {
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
        let (letters, boundaries) = spelling(pinyin);
        if let Some(phrases) = self.phrases.get(&letters) {
            matches.extend(
                phrases
                    .iter()
                    .filter(|(word_bounds, _)| boundaries.iter().all(|b| word_bounds.contains(b)))
                    .map(|(_, row)| (true, row)),
            );
        }
        matches.sort_by(|(exact_a, a), (exact_b, b)| {
            exact_b
                .cmp(exact_a)
                .then_with(|| b.frequency.cmp(&a.frequency))
                .then_with(|| a.text.cmp(&b.text))
        });
        let mut seen = HashSet::new();
        let mut texts = Vec::new();
        let mut codes = Vec::new();
        for (_, row) in matches {
            if seen.insert(&row.text) {
                texts.push(row.text.clone());
                codes.push(row.wubi.clone());
            }
        }
        (texts, codes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phrases_use_dictionary_readings_and_whole_word_wubi_codes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pinyin.dict.yaml");
        std::fs::write(&path, "---\n...\n先\txian\t20\n西安\txi an\t10\n你好\tni hao\t30\n你好\tni hao\t25\n输入法\tshu ru fa\t30\n").unwrap();
        let table = CodeTable::from_reader(std::io::Cursor::new("wqvb\t你好\n"), false).unwrap();
        assert!(
            CodeTable::from_path(&path)
                .unwrap()
                .lookup("ni hao")
                .is_empty()
        );
        let lookup = ReverseLookup::new(&table, &CodeTable::from_pinyin_path(&path).unwrap());
        for keys in ["znihao", "zni'hao", "znihao'"] {
            assert_eq!(
                lookup.candidates(keys),
                (vec!["你好".into()], vec!["wqvb".into()])
            );
        }
        assert_eq!(lookup.candidates("zxian").0, ["先", "西安"]);
        assert_eq!(
            lookup.candidates("zxi'an"),
            (vec!["西安".into()], vec![String::new()])
        );
        assert_eq!(lookup.candidates("zshuru'fa").0, ["输入法"]);
        assert!(lookup.candidates("zn'ihao").0.is_empty());
    }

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
