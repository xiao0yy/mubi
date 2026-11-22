//! 可训练、可检查的字符 bigram 语言模型。

use std::{
    collections::HashMap,
    fs,
    io::{self, BufRead, BufReader},
    path::Path,
};

use serde::{Deserialize, Serialize};

const DEFAULT_ALPHA: f64 = 2.0;
const UNKNOWN_LOG_PROBABILITY: f64 = -14.0;

#[derive(Clone, Debug, Deserialize, Serialize)]
struct BigramCount {
    previous: Option<char>,
    current: char,
    count: u64,
}

#[derive(Debug, Deserialize, Serialize)]
struct StoredLanguageModel {
    version: u32,
    unigram: HashMap<char, u64>,
    bigrams: Vec<BigramCount>,
    total: u64,
}

/// 字符 unigram + bigram 语言模型。
#[derive(Clone, Debug, Default)]
pub struct LanguageModel {
    unigram: HashMap<char, u64>,
    bigram_index: HashMap<(Option<char>, char), u64>,
    context_totals: HashMap<Option<char>, u64>,
    total: u64,
}

impl LanguageModel {
    /// 从 UTF-8 纯文本训练模型；每个非空行视为一个独立句子，空白会被忽略。
    pub fn train_from_corpus(path: impl AsRef<Path>) -> Result<Self, LanguageModelError> {
        let reader = BufReader::new(fs::File::open(path)?);
        let mut model = Self::default();
        for line in reader.lines() {
            model.observe_sentence(&line?);
        }
        Ok(model)
    }

    /// 将一句正确文本加入统计。
    pub fn observe_sentence(&mut self, sentence: &str) {
        let mut previous = None;
        for current in sentence
            .chars()
            .filter(|character| !character.is_whitespace())
        {
            *self.unigram.entry(current).or_default() += 1;
            self.total += 1;
            *self.bigram_index.entry((previous, current)).or_default() += 1;
            *self.context_totals.entry(previous).or_default() += 1;
            previous = Some(current);
        }
    }

    /// 保存为可版本控制、可检查的 JSON 文件。
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), LanguageModelError> {
        let mut bigrams: Vec<_> = self
            .bigram_index
            .iter()
            .map(|(&(previous, current), &count)| BigramCount {
                previous,
                current,
                count,
            })
            .collect();
        bigrams.sort_by_key(|item| (item.previous, item.current));
        let stored = StoredLanguageModel {
            version: 1,
            unigram: self.unigram.clone(),
            bigrams,
            total: self.total,
        };
        fs::write(path, serde_json::to_vec_pretty(&stored)?)?;
        Ok(())
    }

    /// 读取之前训练的模型。
    pub fn load(path: impl AsRef<Path>) -> Result<Self, LanguageModelError> {
        let stored: StoredLanguageModel = serde_json::from_slice(&fs::read(path)?)?;
        if stored.version != 1 {
            return Err(LanguageModelError::UnsupportedVersion(stored.version));
        }
        let mut model = Self {
            unigram: stored.unigram,
            total: stored.total,
            ..Self::default()
        };
        for item in stored.bigrams {
            model
                .bigram_index
                .insert((item.previous, item.current), item.count);
            *model.context_totals.entry(item.previous).or_default() += item.count;
        }
        Ok(model)
    }

    /// 语料中观察到的字符总数。
    pub fn total_characters(&self) -> u64 {
        self.total
    }

    /// 语料中的字符种类数。
    pub fn vocabulary_size(&self) -> usize {
        self.unigram.len()
    }

    /// 计算一个字符在给定前文后的平滑对数概率。
    pub fn score(&self, previous: Option<char>, current: char) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let vocabulary = self.unigram.len().max(1) as f64;
        let unigram_count = *self.unigram.get(&current).unwrap_or(&0) as f64;
        let unigram_probability = (unigram_count + 0.1) / (self.total as f64 + 0.1 * vocabulary);
        let context_total = *self.context_totals.get(&previous).unwrap_or(&0) as f64;
        let bigram_count = *self.bigram_index.get(&(previous, current)).unwrap_or(&0) as f64;
        let probability = if context_total > 0.0 {
            (bigram_count + DEFAULT_ALPHA * unigram_probability) / (context_total + DEFAULT_ALPHA)
        } else if unigram_count > 0.0 {
            unigram_probability
        } else {
            return UNKNOWN_LOG_PROBABILITY;
        };
        probability.ln()
    }
}

/// 语言模型文件错误。
#[derive(Debug, thiserror::Error)]
pub enum LanguageModelError {
    #[error("cannot read or write language model: {0}")]
    Io(#[from] io::Error),

    #[error("invalid language model JSON: {0}")]
    Json(#[from] serde_json::Error),

    #[error("unsupported language model version: {0}")]
    UnsupportedVersion(u32),
}

#[cfg(test)]
mod tests {
    use super::LanguageModel;

    #[test]
    fn learned_bigram_beats_unseen_transition() {
        let mut model = LanguageModel::default();
        for _ in 0..5 {
            model.observe_sentence("甲乙");
        }
        model.observe_sentence("甲丙");

        assert!(model.score(Some('甲'), '乙') > model.score(Some('甲'), '丙'));
    }
}
