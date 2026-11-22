//! 可重复的离线评测。

use std::{
    fs::File,
    io::{self, BufRead, BufReader},
    path::Path,
};

use crate::{DecodeError, Decoder};

/// 一份测试集上的核心指标。
#[derive(Clone, Debug, Default)]
pub struct EvaluationReport {
    /// 有效测试样本数量。
    pub samples: usize,

    /// 第一候选完整正确的样本数。
    pub top1_hits: usize,

    /// 正确句子出现在前 K 条的样本数。
    pub topk_hits: usize,

    /// 按 Levenshtein 距离计算的总体字符错误率。
    pub character_error_rate: f64,

    /// 正确候选倒数排名的平均值。
    pub mean_reciprocal_rank: f64,
}

impl EvaluationReport {
    /// 第一候选整句准确率。
    pub fn top1_accuracy(&self) -> f64 {
        ratio(self.top1_hits, self.samples)
    }

    /// 前 K 条整句命中率。
    pub fn topk_accuracy(&self) -> f64 {
        ratio(self.topk_hits, self.samples)
    }
}

/// 评测 `连续键串<TAB>期望文本` 格式的数据集。
pub fn evaluate_file(
    decoder: &Decoder,
    path: impl AsRef<Path>,
    top_k: usize,
) -> Result<EvaluationReport, EvaluationError> {
    let reader = BufReader::new(File::open(path)?);
    let mut report = EvaluationReport::default();
    let mut edit_errors = 0usize;
    let mut expected_characters = 0usize;
    let mut reciprocal_rank = 0.0;

    for (line_number, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((keys, expected)) = line.split_once('\t') else {
            return Err(EvaluationError::InvalidLine(line_number + 1));
        };
        let candidates = decoder.decode_top_k(keys.trim(), top_k)?;
        report.samples += 1;
        if candidates.first().is_some_and(|item| item.text == expected) {
            report.top1_hits += 1;
        }
        if let Some(index) = candidates.iter().position(|item| item.text == expected) {
            report.topk_hits += 1;
            reciprocal_rank += 1.0 / (index + 1) as f64;
        }
        let actual = candidates
            .first()
            .map(|item| item.text.as_str())
            .unwrap_or("");
        edit_errors += edit_distance(actual, expected);
        expected_characters += expected.chars().count();
    }

    report.character_error_rate = ratio(edit_errors, expected_characters);
    report.mean_reciprocal_rank = if report.samples == 0 {
        0.0
    } else {
        reciprocal_rank / report.samples as f64
    };
    Ok(report)
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn edit_distance(actual: &str, expected: &str) -> usize {
    let actual: Vec<_> = actual.chars().collect();
    let expected: Vec<_> = expected.chars().collect();
    let mut previous: Vec<_> = (0..=expected.len()).collect();
    let mut current = vec![0; expected.len() + 1];
    for (i, left) in actual.iter().enumerate() {
        current[0] = i + 1;
        for (j, right) in expected.iter().enumerate() {
            current[j + 1] = (previous[j + 1] + 1)
                .min(current[j] + 1)
                .min(previous[j] + usize::from(left != right));
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[expected.len()]
}

/// 评测文件或解码错误。
#[derive(Debug, thiserror::Error)]
pub enum EvaluationError {
    #[error("cannot read evaluation set: {0}")]
    Io(#[from] io::Error),

    #[error("invalid evaluation line {0}: expected keys<TAB>text")]
    InvalidLine(usize),

    #[error(transparent)]
    Decode(#[from] DecodeError),
}

#[cfg(test)]
mod tests {
    use super::edit_distance;

    #[test]
    fn computes_unicode_edit_distance() {
        assert_eq!(edit_distance("我们好", "我们很好"), 1);
        assert_eq!(edit_distance("甲乙", "甲丙"), 1);
    }
}
