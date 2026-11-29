//! 从合法困难候选学习通用字符特征；独立验证通过后才输出发布权重。

use crate::{
    engine::{Args, Mode, Sample, Session, TinyBackend, latency, samples},
    feedback::legal_text,
    llm_search::Error,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::Read,
    path::Path,
};

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ranker {
    version: u32,
    binding: Option<Binding>,
    weights: BTreeMap<u64, f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    #[serde(default)]
    word_model: Option<String>,
    #[serde(default)]
    neural_weight: Option<u64>,
    model: String,
    table: String,
    lm: Option<String>,
    mode: Mode,
    backend: TrainingBackend,
    beam_width: usize,
    pool_size: usize,
    raw_unk: bool,
    no_tiny_cache: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum TrainingBackend {
    Cpu,
    Mlx,
}

// 内容指纹用于防止混用实验配置，不代替发行签名。
fn fingerprint(path: &Path) -> Result<String, Error> {
    let mut file = fs::File::open(path)?;
    let mut hash = 14695981039346656037u64;
    let mut buffer = [0u8; 16384];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        for &byte in &buffer[..count] {
            hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
        }
    }
    Ok(format!("fnv1a64:{hash:016x}"))
}

impl Binding {
    fn from_args(args: &Args) -> Result<Self, Error> {
        Ok(Self {
            word_model: matches!(args.mode, Mode::WordSearch | Mode::HybridSearch)
                .then(|| fingerprint(&args.word_model))
                .transpose()?,
            neural_weight: (args.mode == Mode::HybridSearch)
                .then_some(args.neural_weight.to_bits()),
            model: fingerprint(&args.tiny_model)?,
            table: {
                let source = crate::code_table::CodeTable::source_from_path(&args.table)?;
                let hash = source.bytes().fold(14695981039346656037u64, |hash, byte| {
                    (hash ^ u64::from(byte)).wrapping_mul(1099511628211)
                });
                format!("fnv1a64:{hash:016x}")
            },
            lm: args.lm.as_deref().map(fingerprint).transpose()?,
            mode: args.mode,
            backend: match args.tiny_backend {
                TinyBackend::Cpu => TrainingBackend::Cpu,
                #[cfg(all(feature = "mlx", target_os = "macos"))]
                TinyBackend::Mlx => TrainingBackend::Mlx,
            },
            beam_width: args.beam_width,
            pool_size: args.pool_size,
            raw_unk: args.raw_unk,
            no_tiny_cache: args.no_tiny_cache,
        })
    }
}

// 固定 FNV 哈希保证跨运行、跨平台一致；权重不保存原始输入或整句索引。
fn features(context: &str, text: &str) -> BTreeMap<u64, f64> {
    let prefix: Vec<char> = context
        .chars()
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let start = prefix.len();
    let chars: Vec<char> = prefix.into_iter().chain(text.chars()).collect();
    let mut result = BTreeMap::new();
    result.insert(0, (chars.len() - start) as f64);
    for end in start..chars.len() {
        for length in 1..=3.min(end + 1) {
            let mut hash = 14695981039346656037u64;
            for ch in &chars[end + 1 - length..=end] {
                for byte in (*ch as u32).to_le_bytes() {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
                }
            }
            *result.entry(hash | 1).or_default() += 1.0;
        }
    }
    result
}

impl Ranker {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let ranker: Self = serde_json::from_slice(&fs::read(path)?)?;
        if ranker.version != 2
            || ranker.binding.is_none()
            || ranker.weights.values().any(|w| !w.is_finite())
        {
            return Err("排序权重版本或数值非法".into());
        }
        Ok(ranker)
    }

    pub fn load_compatible(path: &Path, args: &Args) -> Result<Self, Error> {
        let ranker = Self::load(path)?;
        let mut expected = Binding::from_args(args)?;
        // Hybrid correction features and corpus search are device independent.
        // Keep the training backend as provenance, while allowing the CPU fallback.
        if let Some(binding) = &ranker.binding {
            if args.mode == Mode::HybridSearch {
                expected.backend = binding.backend;
            }
            if args.mode != Mode::TinySearch {
                expected.beam_width = binding.beam_width;
            }
        }
        if ranker.binding.as_ref() != Some(&expected) {
            return Err("排序权重与当前模型、码表或搜索配置不匹配；请重新训练验证".into());
        }
        Ok(ranker)
    }

    pub fn adjustment(&self, context: &str, text: &str) -> f64 {
        features(context, text)
            .iter()
            .map(|(key, value)| self.weights.get(key).copied().unwrap_or(0.0) * value)
            .sum()
    }

    fn fit(pairs: &[(f64, BTreeMap<u64, f64>)]) -> Self {
        let mut ranker = Self {
            version: 2,
            ..Self::default()
        };
        for _ in 0..40 {
            for (base, difference) in pairs {
                let margin = base
                    + difference
                        .iter()
                        .map(|(key, value)| ranker.weights.get(key).copied().unwrap_or(0.0) * value)
                        .sum::<f64>();
                let gradient = 0.05 / (1.0 + margin.clamp(-30.0, 30.0).exp());
                for (&key, &value) in difference {
                    let weight = ranker.weights.entry(key).or_default();
                    *weight = *weight * 0.9999 + gradient * value;
                }
            }
        }
        ranker
    }
}

#[derive(Default, Serialize)]
struct Metrics {
    samples: usize,
    top1: usize,
    top5: usize,
    top10: usize,
    latency: serde_json::Value,
    cases: Vec<serde_json::Value>,
}

fn validate(session: &mut Session, dataset: &[Sample]) -> Result<Metrics, Error> {
    let mut metrics = Metrics::default();
    let mut times = Vec::new();
    for sample in dataset {
        session.reset(&sample.context)?;
        let row = session.decode(&sample.context, &sample.keys)?;
        let rank = row.candidates.iter().position(|c| c.text == sample.text);
        metrics.samples += 1;
        metrics.top1 += usize::from(rank == Some(0));
        metrics.top5 += usize::from(rank.is_some_and(|r| r < 5));
        metrics.top10 += usize::from(rank.is_some());
        metrics
            .cases
            .push(serde_json::json!({"id": sample.id, "keys": sample.keys,
            "expected": sample.text, "rank": rank.map(|r| r + 1),
            "top1": row.candidates.first().map(|c| &c.text)}));
        times.push(row.total_ms);
    }
    metrics.latency = latency(times);
    Ok(metrics)
}

pub fn upgrade(
    args: Args,
    training: &Path,
    validation: &Path,
    output: &Path,
    report: &Path,
) -> Result<(), Error> {
    if !matches!(
        args.mode,
        Mode::TinySearch | Mode::TinyRerank | Mode::HybridSearch
    ) || args.ranker.is_some()
    {
        return Err(
            "升级训练要求原始 tiny-search/tiny-rerank/hybrid-search，不能加载已有排序权重".into(),
        );
    }
    if [training, validation, report].contains(&output)
        || report == training
        || report == validation
    {
        return Err("训练、验证、报告和权重输出路径不能互相覆盖".into());
    }
    let training = samples(training)?;
    let validation = samples(validation)?;
    let texts: HashSet<_> = training.iter().map(|s| s.text.as_str()).collect();
    if validation.iter().any(|s| texts.contains(s.text.as_str())) {
        return Err("训练与验证包含相同答案；同一句不同编码也必须放在同一侧".into());
    }
    let mut session = Session::load(&args)?;
    for sample in training.iter().chain(&validation) {
        if sample.keys.len() <= 4 || !legal_text(&session.decoder, &sample.keys, &sample.text) {
            return Err(format!(
                "样本不是合法连续五笔路径：{}",
                sample.id.as_deref().unwrap_or(&sample.keys)
            )
            .into());
        }
    }
    let mut pairs = Vec::new();
    for sample in &training {
        session.reset(&sample.context)?;
        let candidates = session.training_candidates(
            &sample.context,
            &sample.keys,
            &sample.text,
            sample.previous_first.as_deref(),
        )?;
        let positive = candidates
            .iter()
            .find(|(text, _)| *text == sample.text)
            .ok_or("训练答案未评分")?;
        let positive_features = features(&sample.context, &sample.text);
        for (text, score) in &candidates {
            if text == &sample.text || *score <= -1e8 {
                continue;
            }
            let mut difference = positive_features.clone();
            for (key, value) in features(&sample.context, text) {
                *difference.entry(key).or_default() -= value;
            }
            difference.retain(|_, value| *value != 0.0);
            pairs.push((positive.1 - score, difference));
        }
    }
    if pairs.is_empty() {
        return Err("没有合法困难负候选，无法训练".into());
    }
    eprintln!(
        "训练 {} 条反馈、{} 对候选；验证 {} 条独立输入",
        training.len(),
        pairs.len(),
        validation.len()
    );
    let baseline = validate(&mut session, &validation)?;
    let training_baseline = validate(&mut session, &training)?;
    let mut ranker = Ranker::fit(&pairs);
    ranker.binding = Some(Binding::from_args(&args)?);
    session.set_ranker(Some(ranker.clone()));
    let proposed = validate(&mut session, &validation)?;
    let training_proposed = validate(&mut session, &training)?;
    // 同步独立解码延迟门禁；实际逐键/宿主响应仍须另跑 replay/native 验证。
    let accepted = proposed.top1 > baseline.top1
        && proposed.top5 >= baseline.top5
        && proposed.top10 >= baseline.top10
        && proposed.latency["p95_ms"].as_f64().unwrap_or(f64::INFINITY)
            <= (baseline.latency["p95_ms"].as_f64().unwrap_or(0.0) * 1.2).max(50.0);
    fs::write(
        report,
        serde_json::to_vec_pretty(&serde_json::json!({
            "accepted": accepted, "training_samples": training.len(), "pairs": pairs.len(),
            "binding": ranker.binding,
        "baseline": baseline, "proposed": proposed,
        "training_baseline": training_baseline, "training_proposed": training_proposed,
            "gate": "Top1 strictly improves; Top5/10 do not regress; decode P95 <= max(50ms, baseline*1.2)",
            "scope": "validation gate only; not proof of release quality"
        }))?,
    )?;
    if !accepted {
        return Err("新权重未通过独立验证，未写入权重输出；详见报告".into());
    }
    let temporary = output.with_extension("json.tmp");
    fs::write(&temporary, serde_json::to_vec(&ranker)?)?;
    fs::rename(temporary, output)?;
    eprintln!("验证通过，已生成通用排序权重：{}", output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learned_features_transfer_to_unseen_sentence() {
        let positive = features("", "候选位置");
        let mut difference = positive;
        for (key, value) in features("", "修造位置") {
            *difference.entry(key).or_default() -= value;
        }
        let ranker = Ranker::fit(&[(-4.0, difference)]);
        assert!(ranker.adjustment("", "候选不对") > ranker.adjustment("", "修造不对"));
        assert!(ranker.adjustment("前文", "") == 0.0);
    }
    #[test]
    fn word_order_corrections_are_not_bag_of_words() {
        let correct = "测试一下怎么样";
        let wrong = "测试怎么样一下";
        let mut difference = features("再", correct);
        for (key, value) in features("再", wrong) {
            *difference.entry(key).or_default() -= value;
        }
        let ranker = Ranker::fit(&[(0.0, difference)]);
        assert!(ranker.adjustment("再", correct) > ranker.adjustment("再", wrong));
    }

    #[test]
    fn binding_rejects_changed_resources_and_search_parameters() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: Args,
        }
        let directory = tempfile::tempdir().unwrap();
        let mut args = Cli::parse_from(["test"]).args;
        args.table = directory.path().join("table");
        args.tiny_model = directory.path().join("model");
        args.lm = None;
        fs::write(&args.table, "table").unwrap();
        fs::write(&args.tiny_model, "model").unwrap();
        let ranker = Ranker {
            version: 2,
            binding: Some(Binding::from_args(&args).unwrap()),
            ..Ranker::default()
        };
        let path = directory.path().join("ranker.json");
        fs::write(&path, serde_json::to_vec(&ranker).unwrap()).unwrap();
        assert!(Ranker::load_compatible(&path, &args).is_ok());
        args.beam_width += 1;
        assert!(Ranker::load_compatible(&path, &args).is_err());
        args.beam_width -= 1;
        fs::write(&args.tiny_model, "another model").unwrap();
        assert!(Ranker::load_compatible(&path, &args).is_err());
        fs::write(&args.tiny_model, "model").unwrap();
        fs::write(&args.table, "another table").unwrap();
        assert!(Ranker::load_compatible(&path, &args).is_err());

        args.table = directory.path().join("main.dict.yaml");
        fs::write(
            &args.table,
            "---\nimport_tables:\n  - extra\n...\n发\tv\t20\n",
        )
        .unwrap();
        let extra = directory.path().join("extra.dict.yaml");
        fs::write(&extra, "---\n...\n女\tv\t10\n").unwrap();
        let mut ranker = ranker;
        ranker.binding = Some(Binding::from_args(&args).unwrap());
        fs::write(&path, serde_json::to_vec(&ranker).unwrap()).unwrap();
        assert!(Ranker::load_compatible(&path, &args).is_ok());
        fs::write(&extra, "---\n...\n好\tvb\t10\n").unwrap();
        assert!(Ranker::load_compatible(&path, &args).is_err());
    }

    #[test]
    fn rejects_bad_weight_version() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ranker.json");
        fs::write(&path, r#"{"version":2,"weights":{}}"#).unwrap();
        assert!(Ranker::load(&path).is_err());
    }

    #[test]
    fn upgrade_refuses_text_leakage_before_loading_models() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: Args,
        }
        let args = Cli::parse_from(["test"]).args;
        let directory = tempfile::tempdir().unwrap();
        let training = directory.path().join("train.jsonl");
        let validation = directory.path().join("validation.jsonl");
        let output = directory.path().join("ranker.json");
        let report = directory.path().join("report.json");
        fs::write(&training, "{\"keys\":\"aaaaa\",\"text\":\"相同句子\"}\n").unwrap();
        fs::write(&validation, "{\"keys\":\"bbbbbb\",\"text\":\"相同句子\"}\n").unwrap();
        let error = upgrade(args, &training, &validation, &output, &report).unwrap_err();
        assert!(error.to_string().contains("相同答案"));
        assert!(!output.exists());
    }

    #[test]
    fn hybrid_weights_allow_device_fallback_but_bind_corpus_and_mix_weight() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: Args,
        }
        let dir = tempfile::tempdir().unwrap();
        let mut args = Cli::parse_from(["test", "--mode", "hybrid-search"]).args;
        args.table = dir.path().join("table.tsv");
        args.tiny_model = dir.path().join("tiny");
        args.word_model = dir.path().join("words");
        fs::write(&args.table, "a\t甲\n").unwrap();
        fs::write(&args.tiny_model, "tiny weights").unwrap();
        fs::write(&args.word_model, "word weights").unwrap();
        let mut ranker = Ranker {
            version: 2,
            binding: Some(Binding::from_args(&args).unwrap()),
            ..Ranker::default()
        };
        let path = dir.path().join("ranker.json");
        fs::write(&path, serde_json::to_vec(&ranker).unwrap()).unwrap();
        #[cfg(all(feature = "mlx", target_os = "macos"))]
        {
            args.tiny_backend = TinyBackend::Mlx;
        }
        assert!(Ranker::load_compatible(&path, &args).is_ok());
        ranker.binding.as_mut().unwrap().backend = TrainingBackend::Mlx;
        fs::write(&path, serde_json::to_vec(&ranker).unwrap()).unwrap();
        args.tiny_backend = TinyBackend::Cpu;
        args.beam_width = 0;
        assert!(Ranker::load_compatible(&path, &args).is_ok());
        args.pool_size += 1;
        assert!(Ranker::load_compatible(&path, &args).is_err());
        args.pool_size -= 1;
        args.neural_weight += 0.1;
        assert!(Ranker::load_compatible(&path, &args).is_err());
        args.neural_weight = 0.35;
        fs::write(&args.word_model, "changed word probabilities").unwrap();
        assert!(Ranker::load_compatible(&path, &args).is_err());
    }
}
