//! 码表约束的模型搜索、完整句重排与异步响应。

use crate::{
    CodeTable, Decoder, DecoderConfig, LanguageModel,
    decoder::CodeGraphEdge,
    llm_search::{self, Cancellation, Error, LlmCandidate, PrefixScorer, SearchStats},
};
use chinese_ime_lm::{Reranker, SentenceModel};
use serde::Deserialize;
use std::{
    collections::HashMap,
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

pub mod asynchronous;
mod terminal;

#[derive(
    Clone, Copy, Debug, clap::ValueEnum, serde::Serialize, serde::Deserialize, PartialEq, Eq,
)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    Fast,
    TinyRerank,
    TinySearch,
    WordSearch,
    HybridSearch,
}

impl Mode {
    fn is_rerank(self) -> bool {
        self == Self::TinyRerank
    }
}

#[derive(
    Clone, Copy, Debug, clap::ValueEnum, serde::Serialize, serde::Deserialize, PartialEq, Eq,
)]
#[serde(rename_all = "kebab-case")]
pub enum TinyBackend {
    Cpu,
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    Mlx,
}

#[derive(Clone, Debug, clap::Args, serde::Serialize)]
pub struct Args {
    #[arg(long, default_value = "target/resources/models/word-model.bin")]
    pub word_model: PathBuf,
    /// Hybrid mode: word probabilities have weight 1; neural rescoring is auxiliary.
    #[arg(long, default_value_t = 0.35)]
    pub neural_weight: f64,
    #[arg(
        long,
        env = "MUBI_TABLE",
        default_value = "third_party/rime-wubi86-jidian/wubi86_jidian.dict.yaml"
    )]
    pub table: PathBuf,
    #[arg(long, env = "MUBI_LM")]
    pub lm: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "tiny-search")]
    pub mode: Mode,
    #[arg(long, default_value_t = 64)]
    pub pool_size: usize,
    /// tiny-search 的搜索宽度。词模型和混合搜索使用 pool-size。
    #[arg(long, default_value_t = 8)]
    pub beam_width: usize,
    #[arg(
        long,
        env = "MUBI_TINY_MODEL",
        default_value = "target/resources/models/sentence-model.safetensors"
    )]
    pub tiny_model: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    pub tiny_backend: TinyBackend,
    /// 小模型关闭跨按键续算，用于配对验证缓存收益。
    #[arg(long)]
    pub no_tiny_cache: bool,
    /// 原样采用上游 <unk> 分数；默认把其质量均分到码表中的未知字符。
    #[arg(long)]
    pub raw_unk: bool,
    /// 经过独立验证的通用排序修正权重。
    #[arg(long, env = "MUBI_RANKER")]
    pub ranker: Option<PathBuf>,
}

pub fn fast_decoder(args: &Args) -> Result<Decoder, Error> {
    if args.pool_size == 0 || (args.mode == Mode::TinySearch && args.beam_width == 0) {
        return Err("候选池和搜索宽度必须大于 0".into());
    }
    Ok(Decoder::new(
        CodeTable::from_path(&args.table)?,
        match &args.lm {
            Some(path) => LanguageModel::load(path)?,
            None => LanguageModel::default(),
        },
        DecoderConfig {
            beam_width: args.pool_size.checked_mul(4).ok_or("候选池过大")?,
            top_k: args.pool_size,
            ..DecoderConfig::default()
        },
    )?)
}

pub fn preview_decoder(args: &Args) -> Result<Decoder, Error> {
    let mut preview = args.clone();
    preview.pool_size = preview.pool_size.min(16);
    fast_decoder(&preview)
}

pub fn fast_candidates(decoder: &Decoder, keys: &str) -> Result<Vec<LlmCandidate>, Error> {
    if keys.len() <= 4 {
        let keys = keys.to_ascii_lowercase();
        return Ok(decoder
            .lookup_wubi(&keys)?
            .into_iter()
            .map(|entry| LlmCandidate {
                completion: (entry.code != keys).then_some(entry.code),
                text: entry.text.clone(),
                score: 0.0,
                segments: vec![CodeGraphEdge {
                    start: 0,
                    end: keys.len(),
                    code: keys.clone(),
                    text: entry.text,
                }],
            })
            .collect());
    }
    let candidates = decoder.decode(keys)?;
    Ok(candidates
        .into_iter()
        .map(|c| LlmCandidate {
            completion: None,
            text: c.text,
            score: c.score,
            segments: c
                .segments
                .into_iter()
                .map(|s| CodeGraphEdge {
                    start: s.start,
                    end: s.end,
                    code: s.code,
                    text: s.text,
                })
                .collect(),
        })
        .collect())
}

#[derive(Clone, Copy, Deserialize)]
#[serde(default)]
pub(crate) struct TinyModelOptions {
    pub gelu_tanh: bool,
    pub self_normalized: bool,
    pub context_chars: usize,
}

impl Default for TinyModelOptions {
    fn default() -> Self {
        Self {
            gelu_tanh: false,
            self_normalized: false,
            context_chars: usize::MAX,
        }
    }
}

// Read after SentenceModel has validated the safetensors container.
pub(crate) fn tiny_model_metadata(bytes: &[u8]) -> Result<serde_json::Value, Error> {
    let length = usize::try_from(u64::from_le_bytes(bytes[..8].try_into()?))?;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + length])?;
    Ok(header["__metadata__"].clone())
}

struct TinyScorer {
    lexicon: Option<crate::lexicon::Lexicon>,
    model: Arc<SentenceModel>,
    options: TinyModelOptions,
    reranker: Reranker,
    context: String,
    keys: String,
    memo: HashMap<String, f64>,
    cache: bool,
    scored_characters: usize,
    oov_characters: usize,
    skipped_long: usize,
    unk_penalty: f64,
    ranker: Option<crate::quality::Ranker>,
    cancellation: Cancellation,
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    gpu: Option<crate::tiny_mlx::TinyMlx>,
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    complete_candidates: bool,
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    streaming_candidates: bool,
}

impl TinyScorer {
    fn load(path: &Path, cache: bool) -> Result<Self, Error> {
        let bytes = fs::read(path)?;
        let model = Arc::new(SentenceModel::load(&bytes)?);
        let metadata = tiny_model_metadata(&bytes)?;
        let options = serde_json::from_str(metadata["config"].as_str().ok_or("缺少配置")?)?;
        let reranker = Reranker::new(model.clone());
        Ok(Self {
            lexicon: None,
            model,
            options,
            reranker,
            context: String::new(),
            keys: String::new(),
            memo: HashMap::new(),
            cache,
            scored_characters: 0,
            oov_characters: 0,
            skipped_long: 0,
            unk_penalty: 0.0,
            ranker: None,
            cancellation: Cancellation::default(),
            #[cfg(all(feature = "mlx", target_os = "macos"))]
            gpu: None,
            #[cfg(all(feature = "mlx", target_os = "macos"))]
            complete_candidates: false,
            #[cfg(all(feature = "mlx", target_os = "macos"))]
            streaming_candidates: false,
        })
    }

    fn reset(&mut self) {
        self.reranker = Reranker::new(self.model.clone());
        self.memo.clear();
        self.keys.clear();
        #[cfg(all(feature = "mlx", target_os = "macos"))]
        {
            self.streaming_candidates = false;
        }
        #[cfg(all(feature = "mlx", target_os = "macos"))]
        if let Some(gpu) = &mut self.gpu {
            gpu.reset();
        }
    }

    fn condition(&mut self, context: &str, keys: &str, longest: usize) {
        // 固定一次搜索的前文窗口，避免不同扩展批次改变评分条件。
        let room = self
            .model
            .context_length()
            .saturating_sub(longest + 1)
            .min(self.options.context_chars);
        let context: String = context
            .chars()
            .rev()
            .take(room)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        #[cfg(all(feature = "mlx", target_os = "macos"))]
        let streaming = self.cache
            && !self.keys.is_empty()
            && context == self.context
            && (keys.starts_with(&self.keys) || self.keys.starts_with(keys));
        if !self.cache
            || context != self.context
            || !(keys.starts_with(&self.keys) || self.keys.starts_with(keys))
        {
            self.reset();
        }
        self.context = context;
        self.keys = keys.to_owned();
        #[cfg(all(feature = "mlx", target_os = "macos"))]
        {
            self.streaming_candidates = streaming;
        }
    }

    fn hybrid_scores(
        &mut self,
        context: &str,
        keys: &str,
        texts: &[String],
    ) -> Result<Vec<(f64, f64)>, Error> {
        let longest = texts
            .iter()
            .map(|text| text.chars().count())
            .max()
            .unwrap_or(0);
        self.condition(context, keys, longest);
        if longest >= self.model.context_length() {
            self.skipped_long += texts
                .iter()
                .filter(|text| text.chars().count() >= self.model.context_length())
                .count();
            // Compare the whole pool using word probabilities when neural scores are incomplete.
            return Ok(vec![(0., 0.); texts.len()]);
        }
        Ok(self
            .score(texts)?
            .into_iter()
            .zip(texts)
            .map(|(score, text)| {
                let correction = self
                    .ranker
                    .as_ref()
                    .map_or(0., |r| r.adjustment(&self.context, text));
                (score - correction, correction)
            })
            .collect())
    }

    fn probabilities(&mut self, refs: &[&str]) -> Result<Vec<f32>, Error> {
        #[cfg(all(feature = "mlx", target_os = "macos"))]
        if let Some(gpu) = &mut self.gpu {
            if self.complete_candidates {
                if self.streaming_candidates {
                    return gpu.score_streaming(&self.context, refs);
                }
                return gpu.score_complete(&self.context, refs);
            }
            return gpu.log_probabilities(&self.context, refs);
        }
        if self.options.gelu_tanh || self.options.self_normalized {
            return Err("此小模型的评分方式需要 MLX 后端".into());
        }
        Ok(if self.cache {
            self.reranker.log_probabilities(&self.context, refs)
        } else {
            self.model.score(&self.context, refs)
        })
    }
}

impl PrefixScorer for TinyScorer {
    fn check_cancelled(&self) -> Result<(), Error> {
        self.cancellation.check()
    }
    fn score(&mut self, texts: &[String]) -> Result<Vec<f64>, Error> {
        self.check_cancelled()?;
        let missing: Vec<_> = texts
            .iter()
            .filter(|t| !self.memo.contains_key(*t))
            .collect();
        let valid: Vec<_> = missing
            .iter()
            .copied()
            .filter(|t| t.chars().count() < self.model.context_length())
            .collect();
        // CPU API 每次调用替换整个 resume 集合，拆批会丢失前缀续算状态。
        // CPU 在搜索位置间取消；GPU 按上游 batch 上限检查取消。
        let batch_size = valid.len().max(1);
        #[cfg(all(feature = "mlx", target_os = "macos"))]
        let batch_size = if self.gpu.is_some() { 64 } else { batch_size };
        // 每批完成即保存分数；不调用空批次，避免上游清空 resume。
        for batch in valid.chunks(batch_size) {
            self.check_cancelled()?;
            let refs: Vec<_> = batch.iter().map(|t| t.as_str()).collect();
            let means = self.probabilities(&refs)?;
            if means.len() != batch.len() || means.iter().any(|p| !p.is_finite()) {
                return Err("小模型返回非法分数".into());
            }
            for (&text, mean) in batch.iter().zip(means) {
                let length = text.chars().count();
                self.scored_characters += length;
                let unknown = text
                    .chars()
                    .filter(|&c| self.model.token(c).is_none())
                    .count();
                self.oov_characters += unknown;
                self.memo.insert(
                    text.clone(),
                    f64::from(mean) * length as f64 - unknown as f64 * self.unk_penalty
                        + self
                            .lexicon
                            .as_ref()
                            .map_or(0., |lexicon| lexicon.adjustment(&self.context, text))
                        + self
                            .ranker
                            .as_ref()
                            .map_or(0.0, |r| r.adjustment(&self.context, text)),
                );
            }
        }
        self.check_cancelled()?;
        for text in missing {
            if !self.memo.contains_key(text) {
                self.skipped_long += 1;
                self.memo.insert(text.clone(), -1e9);
            }
        }
        Ok(texts.iter().map(|t| self.memo[t]).collect())
    }
    fn retain(&mut self, _: &[String]) -> Result<(), Error> {
        Ok(())
    }
}

pub struct Session {
    args: Args,
    pub decoder: Decoder,
    tiny: Option<TinyScorer>,
    word: Option<crate::word_lm::WordScorer>,
    cancellation: Cancellation,
}

#[derive(serde::Serialize)]
pub struct ResultRow {
    pub candidates: Vec<LlmCandidate>,
    pub first: Vec<LlmCandidate>,
    pub first_ms: f64,
    pub model_ms: f64,
    pub total_ms: f64,
    pub stats: SearchStats,
    pub tiny_scored_characters: usize,
    pub tiny_oov_characters: usize,
    pub tiny_skipped_long: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub score_breakdown: Vec<ScoreBreakdown>,
}

#[derive(serde::Serialize)]
pub struct ScoreBreakdown {
    pub text: String,
    pub word: f64,
    pub neural: f64,
    pub correction: f64,
    pub total: f64,
}

impl Session {
    pub(crate) fn set_cancellation(&mut self, cancellation: Cancellation) {
        self.cancellation = cancellation.clone();
        if let Some(tiny) = &mut self.tiny {
            tiny.cancellation = cancellation;
        }
    }
    pub fn set_ranker(&mut self, ranker: Option<crate::quality::Ranker>) {
        if let Some(tiny) = &mut self.tiny {
            tiny.ranker = ranker;
            tiny.reset();
        }
    }

    /// 答案仅在离线训练中加入；正常搜索和验证从不补入答案。
    pub fn training_candidates(
        &mut self,
        context: &str,
        keys: &str,
        answer: &str,
        previous_first: Option<&str>,
    ) -> Result<Vec<(String, f64)>, Error> {
        let row = self.decode(context, keys)?;
        let mut texts: Vec<_> = row
            .candidates
            .into_iter()
            .chain(row.first)
            .map(|c| c.text)
            .collect();
        texts.push(answer.to_owned());
        if let Some(negative) = previous_first {
            if !crate::feedback::legal_text(&self.decoder, keys, negative) {
                return Err("反馈中的错误首选不是合法码表路径".into());
            }
            texts.push(negative.to_owned());
        }
        texts.sort();
        texts.dedup();
        let tiny = self.tiny.as_mut().ok_or("训练需要小模型")?;
        if answer.chars().count() >= tiny.model.context_length() {
            return Err("训练答案超过模型窗口，不能用于排序训练".into());
        }
        let scores = if let Some(word) = &mut self.word {
            word.condition(context, self.cancellation.clone());
            texts
                .iter()
                .zip(tiny.hybrid_scores(context, keys, &texts)?)
                .map(|(text, (neural, correction))| {
                    word.complete_score(text) + self.args.neural_weight * neural + correction
                })
                .collect()
        } else {
            let longest = texts.iter().map(|t| t.chars().count()).max().unwrap_or(0);
            tiny.condition(context, keys, longest);
            tiny.score(&texts)?
        };
        Ok(texts.into_iter().zip(scores).collect())
    }

    pub fn load(args: &Args) -> Result<Self, Error> {
        if !args.neural_weight.is_finite() || args.neural_weight < 0. {
            return Err("neural_weight 必须是有限非负数".into());
        }
        if args.ranker.is_some()
            && !matches!(
                args.mode,
                Mode::TinySearch | Mode::TinyRerank | Mode::HybridSearch
            )
        {
            return Err("通用排序权重需要小模型或混合评分模式".into());
        }
        let decoder = fast_decoder(args)?;
        let tiny = if matches!(
            args.mode,
            Mode::TinyRerank | Mode::TinySearch | Mode::HybridSearch
        ) {
            let mut scorer = TinyScorer::load(&args.tiny_model, !args.no_tiny_cache)?;
            #[cfg(all(feature = "mlx", target_os = "macos"))]
            {
                scorer.complete_candidates =
                    matches!(args.mode, Mode::HybridSearch | Mode::TinyRerank);
            }
            if args.mode != Mode::HybridSearch {
                scorer.lexicon = Some(crate::lexicon::Lexicon::from_table(decoder.code_table()));
            }
            scorer.ranker = args
                .ranker
                .as_deref()
                .map(|path| crate::quality::Ranker::load_compatible(path, args))
                .transpose()?;
            #[cfg(all(feature = "mlx", target_os = "macos"))]
            if args.tiny_backend == TinyBackend::Mlx {
                scorer.gpu = Some(crate::tiny_mlx::TinyMlx::load(&args.tiny_model)?);
            }
            if !args.raw_unk {
                let unknown: std::collections::HashSet<_> = decoder
                    .code_table()
                    .entries()
                    .flat_map(|e| e.text.chars())
                    .filter(|&c| scorer.model.token(c).is_none())
                    .collect();
                // <unk> 表示整个未知字符集合，不能把这份概率完整复制给每个生僻字。
                scorer.unk_penalty = (unknown.len().max(1) as f64).ln();
            }
            scorer.score(&["输入法".into()])?;
            scorer.reset();
            Some(scorer)
        } else {
            None
        };
        Ok(Self {
            args: args.clone(),
            decoder,
            tiny,
            word: if matches!(args.mode, Mode::WordSearch | Mode::HybridSearch) {
                Some(crate::word_lm::WordScorer::load(&args.word_model)?)
            } else {
                None
            },
            cancellation: Cancellation::default(),
        })
    }

    pub fn reset(&mut self, _context: &str) -> Result<(), Error> {
        if let Some(tiny) = &mut self.tiny {
            tiny.reset();
        }
        if let Some(word) = &mut self.word {
            word.reset();
        }
        Ok(())
    }

    pub fn decode(&mut self, context: &str, keys: &str) -> Result<ResultRow, Error> {
        let started = Instant::now();
        let first = fast_candidates(&self.decoder, keys)?;
        let first_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.finish(context, keys, first, first_ms)
    }

    pub fn finish(
        &mut self,
        context: &str,
        keys: &str,
        first: Vec<LlmCandidate>,
        first_ms: f64,
    ) -> Result<ResultRow, Error> {
        let started = Instant::now();
        let normalized = keys.to_ascii_lowercase();
        let keys = normalized.as_str();
        let mut chars = 0;
        let mut oov = 0;
        let mut skipped = 0;
        let mut score_breakdown = Vec::new();
        let (mut candidates, stats) = if keys.len() <= 4 || self.args.mode == Mode::Fast {
            (first.clone(), SearchStats::default())
        } else {
            match self.args.mode {
                Mode::TinyRerank | Mode::TinySearch => {
                    let tiny = self.tiny.as_mut().unwrap();
                    let edges = if self.args.mode == Mode::TinySearch {
                        self.decoder.code_graph(keys)?
                    } else {
                        Vec::new()
                    };
                    let longest = if self.args.mode == Mode::TinySearch {
                        let mut lengths = vec![0; keys.len() + 1];
                        for position in 0..keys.len() {
                            for e in edges.iter().filter(|e| e.start == position) {
                                lengths[e.end] =
                                    lengths[e.end].max(lengths[position] + e.text.chars().count());
                            }
                        }
                        lengths[keys.len()].min(tiny.model.context_length() - 1)
                    } else {
                        first
                            .iter()
                            .map(|c| c.text.chars().count())
                            .max()
                            .unwrap_or(0)
                    };
                    tiny.condition(context, keys, longest);
                    let previous = tiny.memo.len();
                    let counters = (
                        tiny.scored_characters,
                        tiny.oov_characters,
                        tiny.skipped_long,
                    );
                    let result = if self.args.mode == Mode::TinySearch {
                        llm_search::search_graph(keys, &edges, tiny, self.args.beam_width)?
                    } else {
                        let texts: Vec<_> = first.iter().map(|c| c.text.clone()).collect();
                        let scores = tiny.score(&texts)?;
                        let mut candidates = first.clone();
                        for (c, p) in candidates.iter_mut().zip(scores) {
                            c.score = p;
                        }
                        (
                            candidates,
                            SearchStats {
                                scored_prefixes: texts.len(),
                                ..SearchStats::default()
                            },
                        )
                    };
                    let (candidates, mut stats) = result;
                    stats.new_prefixes = tiny.memo.len() - previous;
                    stats.reused_prefixes = stats.scored_prefixes - stats.new_prefixes;
                    chars = tiny.scored_characters - counters.0;
                    oov = tiny.oov_characters - counters.1;
                    skipped = tiny.skipped_long - counters.2;
                    (candidates, stats)
                }
                Mode::WordSearch | Mode::HybridSearch => {
                    let edges = self.decoder.code_graph_with_tail(keys)?;
                    let word = self.word.as_mut().unwrap();
                    word.condition(context, self.cancellation.clone());
                    let (mut candidates, stats) = llm_search::search_graph_with_limit(
                        keys,
                        &edges,
                        word,
                        self.args.pool_size,
                        self.args.pool_size,
                    )?;
                    let texts: Vec<_> = candidates.iter().map(|c| c.text.clone()).collect();
                    let neural = if let Some(tiny) = &mut self.tiny {
                        let counters = (
                            tiny.scored_characters,
                            tiny.oov_characters,
                            tiny.skipped_long,
                        );
                        let scores = tiny.hybrid_scores(context, keys, &texts)?;
                        chars = tiny.scored_characters - counters.0;
                        oov = tiny.oov_characters - counters.1;
                        skipped = tiny.skipped_long - counters.2;
                        scores
                    } else {
                        vec![(0., 0.); texts.len()]
                    };
                    for (candidate, (neural, correction)) in candidates.iter_mut().zip(neural) {
                        let word = word.complete_score(&candidate.text);
                        candidate.score = word + self.args.neural_weight * neural + correction;
                        score_breakdown.push(ScoreBreakdown {
                            text: candidate.text.clone(),
                            word,
                            neural,
                            correction,
                            total: candidate.score,
                        });
                    }
                    (candidates, stats)
                }
                Mode::Fast => unreachable!(),
            }
        };
        if keys.len() > 4 {
            candidates.retain(|c| c.score > -1e8);
            if candidates.is_empty() {
                candidates = first.clone();
            }
            llm_search::sort_long_candidates(&mut candidates);
            // 有精确结果时补码只占一个备选位；纯补码结果按分数正常展示。
            if candidates.first().is_some_and(|c| c.completion.is_none()) {
                let mut kept_completion = false;
                candidates.retain(|c| {
                    c.completion.is_none() || !std::mem::replace(&mut kept_completion, true)
                });
            }
            candidates.truncate(10);
        }
        let model_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(ResultRow {
            candidates,
            first,
            first_ms,
            model_ms,
            total_ms: first_ms + model_ms,
            stats,
            tiny_scored_characters: chars,
            tiny_oov_characters: oov,
            tiny_skipped_long: skipped,
            score_breakdown,
        })
    }
}

#[derive(Deserialize)]
pub struct Sample {
    #[serde(default)]
    pub previous_first: Option<String>,
    pub id: Option<String>,
    pub keys: String,
    pub text: String,
    #[serde(default)]
    pub context: String,
}

pub fn samples(path: &Path) -> Result<Vec<Sample>, Error> {
    let mut samples = Vec::new();
    for line in io::BufReader::new(fs::File::open(path)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let sample: Sample = serde_json::from_str(&line)?;
        if sample.keys.is_empty() || !sample.keys.bytes().all(|b| b.is_ascii_lowercase()) {
            return Err("评测键串必须为非空小写五笔字母".into());
        }
        samples.push(sample);
    }
    if samples.is_empty() {
        return Err("没有评测样本".into());
    }
    Ok(samples)
}

pub fn latency(mut times: Vec<f64>) -> serde_json::Value {
    if times.is_empty() {
        return serde_json::Value::Null;
    }
    times.sort_by(f64::total_cmp);
    serde_json::json!({"updates":times.len(),"p50_ms":times[times.len()/2],
        "p95_ms":times[times.len()*95/100],"p99_ms":times[times.len()*99/100],
        "max_ms":times.last(),"over_16ms":times.iter().filter(|&&t|t>16.0).count()})
}

pub fn evaluate(args: Args, dataset: &Path, output: &Path, incremental: bool) -> Result<(), Error> {
    eprintln!("准备 {:?}……", args.mode);
    let mut session = Session::load(&args)?;
    let mut rows = Vec::new();
    let mut first_times = Vec::new();
    let mut times = Vec::new();
    let (mut prefix_rewrites, mut prefix_transitions, mut validated_candidates) = (0, 0, 0);
    let (mut top1, mut top5, mut recall, mut first_top1, mut rescued, mut damaged) =
        (0, 0, 0, 0, 0, 0);
    for sample in samples(dataset)? {
        session.reset(&sample.context)?;
        let start = if incremental && sample.keys.len() > 4 {
            5
        } else {
            sample.keys.len()
        };
        let mut steps = Vec::new();
        let mut result = None;
        let mut previous: Option<String> = None;
        for end in start..=sample.keys.len() {
            let row = session.decode(&sample.context, &sample.keys[..end])?;
            first_times.push(row.first_ms);
            times.push(row.total_ms);
            let top = row.candidates.first().map(|c| c.text.clone());
            if let (Some(old), Some(new)) = (&previous, &top) {
                prefix_transitions += 1;
                prefix_rewrites += usize::from(!new.starts_with(old));
            }
            previous = top.clone();
            // 前缀的完整文本只用于观察，绝不以整句答案指导中间搜索。
            steps.push(serde_json::json!({"keys":&sample.keys[..end],"first_ms":row.first_ms,
                "model_ms":row.model_ms,"total_ms":row.total_ms,"stats":row.stats,
                "tiny_scored_characters":row.tiny_scored_characters,"tiny_oov_characters":row.tiny_oov_characters,
                "tiny_skipped_long":row.tiny_skipped_long,"top1":top}));
            result = Some(row);
        }
        let result = result.unwrap();
        for candidate in result.first.iter().chain(&result.candidates) {
            if let Some(code) = &candidate.completion
                && sample.keys.len() <= 4
            {
                if sample.keys.len() == 4
                    || !code.starts_with(&sample.keys)
                    || !session
                        .decoder
                        .lookup_exact(code)?
                        .iter()
                        .any(|c| c.text == candidate.text)
                {
                    return Err("评测产生非法补码提示".into());
                }
                validated_candidates += 1;
                continue;
            }
            let mut position = 0;
            let mut assembled = String::new();
            let mut completion = None;
            for edge in &candidate.segments {
                let tail = edge.completes_tail(&sample.keys);
                if edge.start != position
                    || (!tail && sample.keys.get(edge.start..edge.end) != Some(edge.code.as_str()))
                    || !session
                        .decoder
                        .lookup_exact(&edge.code)?
                        .iter()
                        .any(|c| c.text == edge.text)
                {
                    return Err("评测产生非法码表路径".into());
                }
                if tail {
                    completion = Some(format!("{}{}", &sample.keys[..position], edge.code));
                }
                position = edge.end;
                assembled.push_str(&edge.text);
            }
            if position != sample.keys.len()
                || assembled != candidate.text
                || completion != candidate.completion
            {
                return Err("评测候选未完整消费按键".into());
            }
            validated_candidates += 1;
        }
        let good_first = result.first.first().is_some_and(|c| c.text == sample.text);
        let good = result
            .candidates
            .first()
            .is_some_and(|c| c.text == sample.text);
        let rank = result
            .first
            .iter()
            .position(|c| c.text == sample.text)
            .map(|i| i + 1);
        first_top1 += usize::from(good_first);
        top1 += usize::from(good);
        top5 += usize::from(
            result
                .candidates
                .iter()
                .take(5)
                .any(|c| c.text == sample.text),
        );
        recall += usize::from(rank.is_some());
        rescued += usize::from(!good_first && good);
        damaged += usize::from(good_first && !good);
        eprintln!(
            "{} → {}",
            sample.id.as_deref().unwrap_or(&sample.keys),
            result
                .candidates
                .first()
                .map_or("无候选", |c| c.text.as_str())
        );
        rows.push(serde_json::json!({"id":sample.id,"keys":sample.keys,"text":sample.text,"context":sample.context,
            "correct_top1":good,"first_rank":rank,"result":result,"steps":steps}));
    }
    let summary = serde_json::json!({"args":args,"samples":rows.len(),"incremental":incremental,
        "top1_correct":top1,"top5_correct":top5,"first_top1_correct":first_top1,
        "pool_recall_correct":recall,"rescued":rescued,"damaged":damaged,
        "prefix_rewrites":prefix_rewrites,"prefix_transitions":prefix_transitions,
        "validated_candidates":validated_candidates,
        "first_latency":latency(first_times),"final_latency":latency(times)});
    fs::write(
        output,
        serde_json::to_vec_pretty(&serde_json::json!({"summary":summary,"results":rows}))?,
    )?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

pub fn interactive(
    args: Args,
    live: bool,
    asynchronous: bool,
    debounce_ms: u64,
) -> Result<(), Error> {
    terminal::interactive(args, live, asynchronous, debounce_ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    #[ignore = "需要本机已校验的小模型权重"]
    fn complete_gpu_strategy_tracks_related_keys_and_reset() {
        let mut scorer = TinyScorer::load(
            Path::new("target/resources/models/sentence-model.safetensors"),
            true,
        )
        .unwrap();
        scorer.complete_candidates = true;
        scorer.condition("", "abcde", 3);
        assert!(!scorer.streaming_candidates);
        scorer.condition("", "abcdef", 3);
        assert!(scorer.streaming_candidates);
        scorer.condition("", "abcde", 3);
        assert!(scorer.streaming_candidates);
        scorer.condition("", "xxxxx", 3);
        assert!(!scorer.streaming_candidates);
        scorer.condition("今天", "xxxxxx", 3);
        assert!(!scorer.streaming_candidates);
        scorer.reset();
        scorer.condition("今天", "xxxxxxx", 3);
        assert!(!scorer.streaming_candidates);
        scorer.cache = false;
        scorer.condition("今天", "xxxxxxxx", 3);
        assert!(!scorer.streaming_candidates);
    }

    #[test]
    fn short_completions_never_become_long_code_segments() {
        let table =
            CodeTable::from_reader(io::Cursor::new("q\t我\nqqqq\t金\na\t测\n"), false).unwrap();
        let decoder =
            Decoder::new(table, LanguageModel::default(), DecoderConfig::default()).unwrap();
        let short = fast_candidates(&decoder, "q").unwrap();
        assert_eq!(
            short.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(),
            ["我", "金"]
        );
        assert_eq!(short[0].completion, None);
        assert_eq!(short[1].completion.as_deref(), Some("qqqq"));
        assert!(
            decoder
                .code_graph("qaaaa")
                .unwrap()
                .iter()
                .all(|edge| edge.text != "金")
        );
        assert!(
            fast_candidates(&decoder, "qaaaa")
                .unwrap()
                .iter()
                .all(|c| !c.text.contains('金') && c.completion.is_none())
        );
    }
    #[test]
    #[ignore = "需要本机已校验的小模型权重"]
    fn long_legal_input_keeps_fast_candidates() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: Args,
        }
        let directory = tempfile::tempdir().unwrap();
        let table = directory.path().join("table.tsv");
        fs::write(&table, "a\t我\n").unwrap();
        let mut args = Cli::parse_from(["test"]).args;
        args.table = table;
        args.lm = None;
        args.ranker = None;
        let mut session = Session::load(&args).unwrap();
        let length = session.tiny.as_ref().unwrap().model.context_length() + 1;
        let row = session.decode("", &"a".repeat(length)).unwrap();
        assert_eq!(row.first[0].text, "我".repeat(length));
        assert_eq!(row.candidates[0].text, row.first[0].text);
        assert!(row.tiny_skipped_long > 0);
    }
    #[test]
    fn fast_pool_is_legal_and_short_codes_keep_table_order() {
        let table =
            CodeTable::from_reader(io::Cursor::new("a\t甲\na\t乙\nb\t丙\n"), false).unwrap();
        let decoder =
            Decoder::new(table, LanguageModel::default(), DecoderConfig::default()).unwrap();
        assert_eq!(
            fast_candidates(&decoder, "a")
                .unwrap()
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>(),
            ["甲", "乙"]
        );
        for candidate in fast_candidates(&decoder, "aaaaab").unwrap() {
            assert_eq!(candidate.segments.first().unwrap().start, 0);
            assert_eq!(candidate.segments.last().unwrap().end, 6);
            assert_eq!(
                candidate
                    .segments
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<String>(),
                candidate.text
            );
            for edge in candidate.segments {
                assert_eq!(&"aaaaab"[edge.start..edge.end], edge.code);
                assert!(
                    decoder
                        .lookup_exact(&edge.code)
                        .unwrap()
                        .iter()
                        .any(|c| c.text == edge.text)
                );
            }
        }
    }
    #[test]
    #[ignore = "需要本机已校验的小模型权重"]
    fn actual_tiny_cached_scores_match_cold_after_edits_and_context_change() {
        let mut scorer = TinyScorer::load(
            &std::env::var_os("MUBI_TINY_MODEL")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from("target/resources/models/sentence-model.safetensors")
                }),
            true,
        )
        .unwrap();
        for (keys, context, texts) in [
            ("aaaaa", "", vec!["我测试", "我测度"]),
            ("aaaaab", "", vec!["我测试一下", "我测试结果"]),
            ("aaaaa", "", vec!["我测试", "我测度"]),
            ("aaaaab", "今天", vec!["我测试结果", "我测试一下"]),
        ] {
            scorer.condition(context, keys, 10);
            let strings: Vec<_> = texts.iter().map(|s| s.to_string()).collect();
            let cached = scorer.score(&strings).unwrap();
            let reference = scorer.model.score(&scorer.context, &texts);
            for ((text, actual), mean) in texts.iter().zip(cached).zip(reference) {
                assert!((actual - f64::from(mean) * text.chars().count() as f64).abs() < 1e-3);
            }
        }
        assert!(scorer.oov_characters == 0);
        // 多候选评分仍与完整前向一致；重复请求不得重算已完成的评分。
        let texts: Vec<_> = (0..20)
            .map(|n| format!("我测试{}", "一下".repeat(n)))
            .collect();
        scorer.condition("今天", "aaaaabc", 42);
        let refs: Vec<_> = texts.iter().map(String::as_str).collect();
        let expected = scorer.model.score(&scorer.context, &refs);
        let actual = scorer.score(&texts).unwrap();
        for ((text, actual), mean) in texts.iter().zip(actual).zip(expected) {
            assert!((actual - f64::from(mean) * text.chars().count() as f64).abs() < 1e-3);
        }
        let scored = scorer.scored_characters;
        scorer.score(&texts).unwrap();
        assert_eq!(scorer.scored_characters, scored);
    }

    #[test]
    #[ignore = "需要本机已校验的小模型权重"]
    fn hybrid_uses_word_scores_for_all_candidates_when_one_exceeds_the_window() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: Args,
        }
        let mut args =
            Cli::parse_from(["test", "--mode", "hybrid-search", "--beam-width", "0"]).args;
        let dir = tempfile::tempdir().unwrap();
        args.table = dir.path().join("table.tsv");
        args.word_model = dir.path().join("words.bin");
        args.lm = None;
        args.ranker = None;
        let short = "我";
        let long = "我".repeat(128);
        fs::write(&args.table, format!("abcd\t{short}\nabcd\t{long}\ne\t好\n")).unwrap();
        let arpa = format!("\\1-grams:\n-9 <unk> 0\n-1 {short}好 0\n-2 {long}好 0\n\\end\\\n");
        crate::word_lm::WordModel::from_arpa(io::Cursor::new(arpa))
            .unwrap()
            .write(&args.word_model)
            .unwrap();
        let mut session = Session::load(&args).unwrap();
        let row = session.decode("", "abcde").unwrap();
        assert_eq!(row.tiny_skipped_long, 1);
        assert_eq!(row.candidates[0].text, "我好");
        assert_eq!(row.score_breakdown.len(), 2);
        let training = session
            .training_candidates("", "abcde", "我好", None)
            .unwrap();
        for score in row.score_breakdown {
            assert_eq!(
                (score.neural, score.correction, score.total),
                (0., 0., score.word)
            );
            assert!(training.contains(&(score.text, score.total)));
        }
        assert!(
            session
                .training_candidates("", "abcde", &format!("{long}好"), None)
                .is_err()
        );
    }

    #[test]
    #[ignore = "需要本机已校验的小模型权重"]
    fn actual_tiny_distributes_unknown_mass_and_does_not_truncate_candidates() {
        let mut scorer = TinyScorer::load(
            &std::env::var_os("MUBI_TINY_MODEL")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from("target/resources/models/sentence-model.safetensors")
                }),
            true,
        )
        .unwrap();
        assert!(scorer.model.token('𠀀').is_none());
        scorer.unk_penalty = 100.0f64.ln();
        let texts = vec![
            "我𠀀".to_owned(),
            "我测试".to_owned(),
            "我".repeat(scorer.model.context_length()),
        ];
        let raw = scorer.model.score("", &[&texts[0], &texts[1]]);
        let scores = scorer.score(&texts).unwrap();
        assert!((scores[0] - (f64::from(raw[0]) * 2.0 - 100.0f64.ln())).abs() < 1e-3);
        assert!((scores[1] - f64::from(raw[1]) * 3.0).abs() < 1e-3);
        assert_eq!(scores[2], -1e9);
        assert_eq!(scorer.skipped_long, 1);
    }
}
