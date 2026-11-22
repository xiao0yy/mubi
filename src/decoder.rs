//! 码格子构造与 Beam Search 解码。

use std::collections::{HashMap, HashSet};

use crate::{CodeEntry, CodeTable, DecoderConfig, LanguageModel, config::ConfigError};

/// 候选句中的一段编码解释。
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// 在原始键串中的起始字节位置。
    pub start: usize,

    /// 在原始键串中的结束字节位置。
    pub end: usize,

    /// 消费的编码。
    pub code: String,

    /// 该编码输出的字或词。
    pub text: String,

    /// 这条边对总分的贡献。
    pub score: f64,
}

/// 一条完整解码候选。
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// 输出文本。
    pub text: String,

    /// 越大越好的未归一化总分。
    pub score: f64,

    /// 从左到右的编码解释，供调试和学习使用。
    pub segments: Vec<Segment>,
}

/// 一条码表边。偏移只计已敲按键，code 保留词条的完整编码。
#[derive(Clone, Debug, serde::Serialize)]
pub struct CodeGraphEdge {
    pub start: usize,
    pub end: usize,
    pub code: String,
    pub text: String,
}

impl CodeGraphEdge {
    pub fn completes_tail(&self, keys: &str) -> bool {
        keys.len() > 4
            && self.start > 0
            && self.end == keys.len()
            && keys.get(self.start..self.end).is_some_and(|tail| {
                !tail.is_empty()
                    && self.code.len() <= 4
                    && self.code.len() == tail.len() + 1
                    && self.code.starts_with(tail)
                    && self.code.as_bytes()[tail.len()].is_ascii_lowercase()
            })
    }
}

#[derive(Clone, Debug)]
struct Hypothesis {
    text: String,
    score: f64,
    previous: Option<char>,
    segments: Vec<Segment>,
}

/// 连续五笔解码器。
pub struct Decoder {
    table: CodeTable,
    language_model: LanguageModel,
    config: DecoderConfig,
}

impl Decoder {
    /// 使用码表、字符模型和显式参数构造解码器。
    pub fn new(
        table: CodeTable,
        language_model: LanguageModel,
        config: DecoderConfig,
    ) -> Result<Self, DecodeError> {
        config.validate()?;
        Ok(Self {
            table,
            language_model,
            config,
        })
    }

    /// 解码连续键串，返回配置中指定数量的候选。
    pub fn decode(&self, keys: &str) -> Result<Vec<Candidate>, DecodeError> {
        self.decode_top_k(keys, self.config.top_k)
    }

    /// 解码连续键串并显式指定候选数量。
    pub fn decode_top_k(&self, keys: &str, top_k: usize) -> Result<Vec<Candidate>, DecodeError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        if !keys.is_ascii() || !keys.bytes().all(|byte| byte.is_ascii_alphabetic()) {
            return Err(DecodeError::InvalidKeys);
        }
        let keys = keys.to_ascii_lowercase();
        let mut beams: Vec<Vec<Hypothesis>> = vec![Vec::new(); keys.len() + 1];
        beams[0].push(Hypothesis {
            text: String::new(),
            score: 0.0,
            previous: None,
            segments: Vec::new(),
        });

        for position in 0..keys.len() {
            self.prune(&mut beams[position]);
            if beams[position].is_empty() {
                continue;
            }
            let current_beam = std::mem::take(&mut beams[position]);
            let max_end = (position + self.config.max_code_length).min(keys.len());
            for end in position + 1..=max_end {
                let code = &keys[position..end];
                for entry in self.table.lookup(code) {
                    let base_score = self.entry_score(entry);
                    for hypothesis in &current_beam {
                        let next = self.extend(hypothesis, entry, position, end, base_score);
                        beams[end].push(next);
                    }
                }
                if beams[end].len() > self.config.beam_width * 8 {
                    self.prune(&mut beams[end]);
                }
            }
        }

        self.prune(&mut beams[keys.len()]);
        let mut by_text: HashMap<String, Candidate> = HashMap::new();
        for hypothesis in beams.pop().unwrap_or_default() {
            let candidate = Candidate {
                text: hypothesis.text,
                score: hypothesis.score,
                segments: hypothesis.segments,
            };
            match by_text.get(&candidate.text) {
                Some(existing) if existing.score >= candidate.score => {}
                _ => {
                    by_text.insert(candidate.text.clone(), candidate);
                }
            }
        }
        let mut candidates: Vec<_> = by_text.into_values().collect();
        candidates.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then(left.text.cmp(&right.text))
        });
        candidates.truncate(top_k);
        Ok(candidates)
    }

    /// 构造完整合法编码图，由外部模型在搜索过程中评分。
    pub fn code_graph(&self, keys: &str) -> Result<Vec<CodeGraphEdge>, DecodeError> {
        if !keys.is_ascii() || !keys.bytes().all(|byte| byte.is_ascii_alphabetic()) {
            return Err(DecodeError::InvalidKeys);
        }
        let keys = keys.to_ascii_lowercase();
        let mut edges = Vec::new();
        for start in 0..keys.len() {
            for end in start + 1..=(start + self.config.max_code_length).min(keys.len()) {
                let code = &keys[start..end];
                for entry in self.table.lookup(code) {
                    edges.push(CodeGraphEdge {
                        start,
                        end,
                        code: code.to_owned(),
                        text: entry.text.clone(),
                    });
                }
            }
        }
        Ok(edges)
    }

    /// 连打额外允许最后一个词条少敲一码，之前的分段仍须精确命中。
    pub fn code_graph_with_tail(&self, keys: &str) -> Result<Vec<CodeGraphEdge>, DecodeError> {
        let mut edges = self.code_graph(keys)?;
        if keys.len() > 4 {
            let keys = keys.to_ascii_lowercase();
            for length in 1..self.config.max_code_length.min(4) {
                let start = keys.len() - length;
                for entry in self.table.one_key_completions(&keys[start..]) {
                    edges.push(CodeGraphEdge {
                        start,
                        end: keys.len(),
                        code: entry.code.clone(),
                        text: entry.text.clone(),
                    });
                }
            }
        }
        Ok(edges)
    }

    /// 按完整编码返回码表原始候选，不切分、不使用语言模型评分。
    pub fn lookup_exact(&self, keys: &str) -> Result<Vec<Candidate>, DecodeError> {
        if !keys.is_ascii() || !keys.bytes().all(|byte| byte.is_ascii_alphabetic()) {
            return Err(DecodeError::InvalidKeys);
        }
        let keys = keys.to_ascii_lowercase();
        Ok(self
            .table
            .lookup_ordered(&keys)
            .into_iter()
            .map(|entry| Candidate {
                text: entry.text.clone(),
                score: 0.0,
                segments: vec![Segment {
                    start: 0,
                    end: keys.len(),
                    code: keys.clone(),
                    text: entry.text.clone(),
                    score: 0.0,
                }],
            })
            .collect())
    }

    /// 传统短码候选与未完成编码提示，不用于连续码格子的分段。
    pub fn lookup_wubi(&self, keys: &str) -> Result<Vec<CodeEntry>, DecodeError> {
        if !keys.is_ascii()
            || !keys.bytes().all(|byte| byte.is_ascii_alphabetic())
            || keys.len() > 4
        {
            return Err(DecodeError::InvalidKeys);
        }
        Ok(self
            .table
            .lookup_wubi(&keys.to_ascii_lowercase())
            .into_iter()
            .cloned()
            .collect())
    }

    /// 当前码表的编码数和映射条数。
    pub fn table_size(&self) -> (usize, usize) {
        (self.table.code_count(), self.table.entry_count())
    }

    /// 当前加载的码表，供拼音反查显示对应的五笔编码。
    pub fn code_table(&self) -> &CodeTable {
        &self.table
    }

    fn entry_score(&self, entry: &CodeEntry) -> f64 {
        self.config.length_score(entry.code.len())
            - self.config.rank_penalty * ((entry.rank + 1) as f64).ln()
            + self.config.frequency_weight * (entry.frequency as f64 + 1.0).ln()
            + self.config.phrase_extra_character_score
                * entry.text.chars().count().saturating_sub(1) as f64
    }

    fn extend(
        &self,
        hypothesis: &Hypothesis,
        entry: &CodeEntry,
        start: usize,
        end: usize,
        base_score: f64,
    ) -> Hypothesis {
        let mut previous = entry.text.chars().next_back().or(hypothesis.previous);
        let language_score: f64 = if self.language_model.total_characters() == 0 {
            0.0
        } else {
            previous = hypothesis.previous;
            entry
                .text
                .chars()
                .map(|current| {
                    let score = self.language_model.score(previous, current);
                    previous = Some(current);
                    score
                })
                .sum()
        };
        let edge_score = base_score + self.config.language_model_weight * language_score;

        let mut text = hypothesis.text.clone();
        text.push_str(&entry.text);
        let mut segments = hypothesis.segments.clone();
        segments.push(Segment {
            start,
            end,
            code: entry.code.clone(),
            text: entry.text.clone(),
            score: edge_score,
        });
        Hypothesis {
            text,
            score: hypothesis.score + edge_score,
            previous,
            segments,
        }
    }

    fn prune(&self, beam: &mut Vec<Hypothesis>) {
        beam.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.text.cmp(&right.text))
        });
        // 同一键位置、相同文字的状态具有相同语言模型上下文，保留最高分路径。
        let mut seen = HashSet::new();
        beam.retain(|hypothesis| seen.insert(hypothesis.text.clone()));
        beam.truncate(self.config.beam_width);
    }
}

/// 输入或配置导致的解码错误。
#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("keys must contain ASCII letters only")]
    InvalidKeys,

    #[error(transparent)]
    Config(#[from] ConfigError),
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::{CodeTable, DecoderConfig, LanguageModel};

    use super::Decoder;

    #[test]
    fn language_model_resolves_mixed_length_segmentation() {
        let table =
            CodeTable::from_reader(Cursor::new("a\t甲\nab\t丁\nb\t乙\nbc\t丙\nc\t乙\n"), false)
                .unwrap();
        let mut model = LanguageModel::default();
        for _ in 0..20 {
            model.observe_sentence("甲丙");
        }
        model.observe_sentence("丁乙");
        let decoder = Decoder::new(table, model, DecoderConfig::default()).unwrap();

        let candidates = decoder.decode("abc").unwrap();

        assert_eq!(candidates[0].text, "甲丙");
        assert_eq!(candidates[0].segments[0].code, "a");
        assert_eq!(candidates[0].segments[1].code, "bc");
    }

    #[test]
    fn exact_lookup_preserves_table_candidates_without_segmentation() {
        let table =
            CodeTable::from_reader(Cursor::new("q\t我\nq\t金\nqqqq\t金\nqqqq\t词组\n"), false)
                .unwrap();
        let decoder =
            Decoder::new(table, LanguageModel::default(), DecoderConfig::default()).unwrap();
        assert_eq!(
            decoder
                .lookup_exact("Q")
                .unwrap()
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>(),
            vec!["我", "金"]
        );
        assert_eq!(
            decoder
                .lookup_exact("qqqq")
                .unwrap()
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>(),
            vec!["金", "词组"]
        );
        assert!(decoder.lookup_exact("qq").unwrap().is_empty());
        assert!(decoder.lookup_exact("1").is_err());
    }

    #[test]
    fn code_graph_preserves_all_exact_matches_including_short_code_alternatives() {
        let table = CodeTable::from_reader(
            Cursor::new("q\t我\nq\t金\nqqqq\t金\nqqqq\t其他\nimya\t测试\ng\t一\ng\t王\ngh\t下\nxfjs\t结果\n"),
            false,
        ).unwrap();
        let decoder =
            Decoder::new(table, LanguageModel::default(), DecoderConfig::default()).unwrap();
        let graph = decoder.code_graph("qimyagghxfjs").unwrap();
        for (start, end, text) in [
            (0, 1, "我"),
            (0, 1, "金"),
            (1, 5, "测试"),
            (5, 6, "一"),
            (5, 6, "王"),
            (6, 8, "下"),
            (8, 12, "结果"),
        ] {
            assert!(
                graph
                    .iter()
                    .any(|e| e.start == start && e.end == end && e.text == text)
            );
        }
        assert!(
            graph
                .iter()
                .all(|e| e.end > e.start && e.end - e.start <= 4)
        );
        assert!(decoder.code_graph("q1").is_err());
        assert!(decoder.decode("q").unwrap().iter().any(|c| c.text == "金"));
    }

    #[test]
    fn supports_phrase_codes_as_regular_edges() {
        let table =
            CodeTable::from_reader(Cursor::new("abcd\t甲乙\nab\t甲\ncd\t乙\n"), false).unwrap();
        let decoder =
            Decoder::new(table, LanguageModel::default(), DecoderConfig::default()).unwrap();

        let candidates = decoder.decode("abcd").unwrap();

        assert!(candidates.iter().any(|candidate| candidate.text == "甲乙"));
    }

    #[test]
    fn duplicate_segmentations_do_not_consume_beam_slots() {
        let table = CodeTable::from_reader(
            Cursor::new("a\t甲\nb\t乙\nab\t甲乙\nab\t丙\nc\t丁\n"),
            false,
        )
        .unwrap();
        let config = DecoderConfig {
            beam_width: 2,
            rank_penalty: 0.0,
            phrase_extra_character_score: 0.0,
            length_1_score: 0.0,
            length_2_score: 0.0,
            ..DecoderConfig::default()
        };
        let decoder = Decoder::new(table, LanguageModel::default(), config).unwrap();
        let candidates = decoder.decode_top_k("abc", 2).unwrap();
        assert_eq!(candidates.len(), 2);
        assert!(candidates.iter().any(|candidate| candidate.text == "丙丁"));
        assert!(
            candidates
                .iter()
                .any(|candidate| candidate.text == "甲乙丁")
        );
    }

    #[test]
    fn equal_scores_have_stable_order_at_the_candidate_cutoff() {
        let table = CodeTable::from_reader(Cursor::new("ab\t乙\nab\t甲\nab\t丙\n"), false).unwrap();
        let config = DecoderConfig {
            rank_penalty: 0.0,
            ..DecoderConfig::default()
        };
        let decoder = Decoder::new(table, LanguageModel::default(), config).unwrap();
        let mut expected = ["乙", "甲", "丙"];
        expected.sort();
        for _ in 0..16 {
            let candidates = decoder.decode_top_k("ab", 2).unwrap();
            assert_eq!(
                candidates
                    .iter()
                    .map(|c| c.text.as_str())
                    .collect::<Vec<_>>(),
                expected[..2]
            );
        }
    }
}
