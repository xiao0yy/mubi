//! chinese-ime-lm 的 Rust MLX/Metal 前向与字符前缀缓存。
//! 按权重声明的评分方式推理，原始 int8 张量按每行 scale 解量化为 f32。
use crate::{
    engine::{TinyModelOptions, tiny_model_metadata},
    llm_search::Error,
};
use mlx_rs::{
    Array, Device, Dtype,
    error::Exception,
    fast,
    ops::{self, indexing::IndexOp},
    transforms,
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    fs,
    path::Path,
    rc::Rc,
};

#[derive(Clone, Deserialize)]
struct Config {
    vocab: i32,
    n_layer: usize,
    n_head: i32,
    n_embd: i32,
    context: usize,
    #[serde(flatten)]
    scoring: TinyModelOptions,
}

struct Block {
    ln1: Array,
    ln1_bias: Array,
    qkv: Array,
    qkv_bias: Array,
    proj: Array,
    proj_bias: Array,
    ln2: Array,
    ln2_bias: Array,
    fc: Array,
    fc_bias: Array,
    out: Array,
    out_bias: Array,
}

struct Model {
    config: Config,
    tok: Array,
    pos: Array,
    norm: Array,
    norm_bias: Array,
    blocks: Vec<Block>,
}

fn tensor(weights: &mut HashMap<String, Array>, name: &str, shape: &[i32]) -> Result<Array, Error> {
    let value = weights.remove(name).ok_or_else(|| format!("缺少 {name}"))?;
    if value.shape() != shape {
        return Err(format!("{name} 形状不匹配").into());
    }
    let value = value.as_dtype(Dtype::Float32)?;
    let value = if let Some(scale) = weights.remove(&format!("{name}.scale")) {
        if scale.shape() != [shape[0]] || shape.len() != 2 {
            return Err(format!("{name} 量化 scale 形状不匹配").into());
        }
        value * scale.reshape(&[shape[0], 1])?
    } else {
        value
    };
    value.eval()?;
    Ok(value)
}

impl Model {
    fn complete_scores(
        &self,
        ids: &Array,
        cache: &Array,
        offsets: &Array,
        targets: &Array,
        mask: &Array,
        first: &Array,
    ) -> Result<Vec<Array>, Exception> {
        let logits = self.forward(ids, cache, offsets)?.remove(0);
        let chosen = logits.take_along_axis(targets, -1)?.squeeze_axes(&[-1])?;
        let scores = if self.config.scoring.self_normalized {
            chosen
        } else {
            chosen - logits.logsumexp_axis(-1, false)?
        };
        let count = mask.sum_axis(-1, false)? + 1.0f32;
        Ok(vec![((scores * mask).sum_axis(-1, false)? + first) / count])
    }

    fn load(path: &Path) -> Result<(Self, HashMap<char, u32>), Error> {
        // 让上游先验证文件几何和格式；下面只解析配置与 GPU 数组。
        let bytes = fs::read(path)?;
        let reference = chinese_ime_lm::SentenceModel::load(&bytes)?;
        let metadata = tiny_model_metadata(&bytes)?;
        let c: Config = serde_json::from_str(metadata["config"].as_str().ok_or("缺少配置")?)?;
        let vocab: Vec<String> =
            serde_json::from_str(metadata["vocab"].as_str().ok_or("缺少词表")?)?;
        let index = vocab
            .iter()
            .filter_map(|s| {
                let mut chars = s.chars();
                let ch = chars.next()?;
                if chars.next().is_none() {
                    Some((ch, reference.token(ch)?))
                } else {
                    None
                }
            })
            .collect();
        let mut w = Array::load_safetensors(path)?;
        let mut blocks = Vec::new();
        for i in 0..c.n_layer {
            let mut get = |suffix: &str, shape: &[i32]| {
                tensor(&mut w, &format!("blocks.{i}.{suffix}"), shape)
            };
            blocks.push(Block {
                ln1: get("ln1.weight", &[c.n_embd])?,
                ln1_bias: get("ln1.bias", &[c.n_embd])?,
                qkv: get("qkv.weight", &[3 * c.n_embd, c.n_embd])?,
                qkv_bias: get("qkv.bias", &[3 * c.n_embd])?,
                proj: get("proj.weight", &[c.n_embd, c.n_embd])?,
                proj_bias: get("proj.bias", &[c.n_embd])?,
                ln2: get("ln2.weight", &[c.n_embd])?,
                ln2_bias: get("ln2.bias", &[c.n_embd])?,
                fc: get("fc.weight", &[4 * c.n_embd, c.n_embd])?,
                fc_bias: get("fc.bias", &[4 * c.n_embd])?,
                out: get("out.weight", &[c.n_embd, 4 * c.n_embd])?,
                out_bias: get("out.bias", &[c.n_embd])?,
            });
        }
        let model = Self {
            tok: tensor(&mut w, "tok.weight", &[c.vocab, c.n_embd])?,
            pos: tensor(&mut w, "pos.weight", &[c.context as i32, c.n_embd])?,
            norm: tensor(&mut w, "ln_f.weight", &[c.n_embd])?,
            norm_bias: tensor(&mut w, "ln_f.bias", &[c.n_embd])?,
            blocks,
            config: c,
        };
        Ok((model, index))
    }

    fn forward(
        &self,
        ids: &Array,
        cache: &Array,
        offsets: &Array,
    ) -> Result<Vec<Array>, Exception> {
        let c = &self.config;
        let (batch, length, past) = (ids.shape()[0], ids.shape()[1], cache.shape()[3]);
        let positions = offsets.reshape(&[batch, 1])? + Array::from_iter(0..length, &[1, length]);
        // Bucket padding may extend beyond the context; valid token positions do not.
        let positions = ops::minimum(positions, Array::from_int(c.context as i32 - 1))?;
        let mut h = self.tok.take_axis(ids, 0)? + self.pos.take_axis(&positions, 0)?;
        let columns = Array::from_iter(0..past + length, &[1, 1, 1, past + length]);
        let rows = Array::from_iter(past..past + length, &[1, 1, length, 1]);
        let left = (Array::from_int(past) - offsets).reshape(&[batch, 1, 1, 1])?;
        let mask = ops::logical_and(columns.le(&rows)?, columns.ge(&left)?)?;
        let mut states = Vec::new();
        for (i, block) in self.blocks.iter().enumerate() {
            let x = fast::layer_norm(&h, &block.ln1, &block.ln1_bias, 1e-5)?;
            let qkv = x.matmul(block.qkv.t())? + &block.qkv_bias;
            let reshape = |x: Array| {
                x.reshape(&[batch, length, c.n_head, c.n_embd / c.n_head])?
                    .transpose_axes(&[0, 2, 1, 3])
            };
            let q = reshape(qkv.index((.., .., ..c.n_embd)))?;
            let k = reshape(qkv.index((.., .., c.n_embd..2 * c.n_embd)))?;
            let v = reshape(qkv.index((.., .., 2 * c.n_embd..)))?;
            let k = ops::concatenate(&[cache.index(2 * i as i32), k], 2)?;
            let v = ops::concatenate(&[cache.index(2 * i as i32 + 1), v], 2)?;
            let attended = fast::scaled_dot_product_attention(
                &q,
                &k,
                &v,
                ((c.n_embd / c.n_head) as f32).powf(-0.5),
                &mask,
                None,
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[batch, length, c.n_embd])?;
            h += attended.matmul(block.proj.t())? + &block.proj_bias;
            let x = fast::layer_norm(&h, &block.ln2, &block.ln2_bias, 1e-5)?;
            let x = x.matmul(block.fc.t())? + &block.fc_bias;
            let activation = if c.scoring.gelu_tanh {
                ops::tanh((&x + &x * &x * &x * 0.044715f32) * 0.7978846f32)?
            } else {
                ops::erf(&x * std::f32::consts::FRAC_1_SQRT_2)?
            };
            let gelu = &x * 0.5f32 * (activation + 1.0f32);
            h += gelu.matmul(block.out.t())? + &block.out_bias;
            states.extend([k, v]);
        }
        let hidden = fast::layer_norm(&h, &self.norm, &self.norm_bias, 1e-5)?;
        Ok(vec![hidden.matmul(self.tok.t())?, ops::stack(&states, 0)?])
    }
}

#[derive(Clone)]
struct State {
    kv: Array,
    next: Array,
    score: f32,
}
type Forward = Box<dyn FnMut(&[Array]) -> Result<Vec<Array>, Exception>>;

pub struct TinyMlx {
    config: Config,
    index: HashMap<char, u32>,
    forward: Forward,
    complete_forward: Forward,
    context: Option<String>,
    states: HashMap<Vec<u32>, State>,
    fifo: VecDeque<Vec<u32>>,
}

impl TinyMlx {
    pub fn load(path: &Path) -> Result<Self, Error> {
        if Device::try_default()? != Device::gpu() {
            return Err("MLX 默认设备不是 GPU".into());
        }
        // This process owns the backend. Limit reusable allocator blocks, not live arrays.
        mlx_rs::memory::set_cache_limit(128 * 1024 * 1024)?;
        let (model, index) = Model::load(path)?;
        let config = model.config.clone();
        let model = Rc::new(model);
        let complete_model = model.clone();
        let complete = transforms::compile::compile(
            move |args: &[Array]| {
                complete_model
                    .complete_scores(&args[0], &args[1], &args[2], &args[3], &args[4], &args[5])
            },
            None,
        );
        let compiled = transforms::compile::compile(
            move |args: &[Array]| model.forward(&args[0], &args[1], &args[2]),
            None,
        );
        Ok(Self {
            config,
            index,
            forward: Box::new(compiled),
            complete_forward: Box::new(complete),
            context: None,
            states: HashMap::new(),
            fifo: VecDeque::new(),
        })
    }

    pub fn reset(&mut self) {
        self.context = None;
        self.states.clear();
        self.fifo.clear();
    }

    /// Known candidates are scored with teacher forcing, not token generation.
    /// Causal attention computes all token probabilities in a single batch;
    /// only per-candidate means return to CPU. Only shared context KV/logits persist.
    pub fn score_complete(&mut self, context: &str, texts: &[&str]) -> Result<Vec<f32>, Error> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut prefix = vec![2u32];
        prefix.extend(self.encode(context));
        let encoded: Vec<_> = texts.iter().map(|text| self.encode(text)).collect();
        if encoded
            .iter()
            .any(|ids| ids.is_empty() || prefix.len() + ids.len() > self.config.context)
        {
            return Err("小模型候选为空或超过窗口，拒绝截断评分".into());
        }
        self.seed(context)?;
        self.states.retain(|ids, _| ids.is_empty());
        self.fifo.clear();
        let root = self.states[&vec![]].clone();
        let past = prefix.len() as i32;
        let width = self.config.context as i32;
        let root_kv = ops::pad(
            root.kv.expand_dims(1)?,
            &[(0, 0), (0, 0), (0, 0), (width - past, 0), (0, 0)],
            None,
            None,
        )?;
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, ids) in encoded.iter().enumerate() {
            let needed = ids.len().saturating_sub(1).max(1);
            let length = [1, 4, 8, 16, 32, 64]
                .into_iter()
                .find(|&n| n >= needed && n <= self.config.context)
                .unwrap_or(self.config.context);
            groups.entry(length).or_default().push(i);
        }
        let mut scores = vec![0.; texts.len()];
        for (length, rows) in groups {
            // Cap temporary vocabulary logits while keeping all candidate rows.
            for chunk in rows.chunks(16) {
                let actual = chunk.len();
                let batch = [1, 8, 16].into_iter().find(|&n| n >= actual).unwrap();
                let mut inputs = vec![0u32; batch * length];
                let mut targets = vec![0u32; batch * length];
                let mut mask = vec![0f32; batch * length];
                let mut first_ids = vec![0u32; batch];
                for (row, &index) in chunk.iter().enumerate() {
                    let ids = &encoded[index];
                    let start = row * length;
                    first_ids[row] = ids[0];
                    inputs[start..start + ids.len() - 1].copy_from_slice(&ids[..ids.len() - 1]);
                    for (i, &target) in ids.iter().skip(1).enumerate() {
                        let pos = start + i;
                        targets[pos] = target;
                        mask[pos] = 1.;
                    }
                }
                let kv = ops::broadcast_to(
                    &root_kv,
                    &[
                        2 * self.config.n_layer as i32,
                        batch as i32,
                        self.config.n_head,
                        width,
                        self.config.n_embd / self.config.n_head,
                    ],
                )?;
                let first = root
                    .next
                    .take_axis(Array::from_slice(&first_ids, &[batch as i32]), 0)?;
                let mut output = (self.complete_forward)(&[
                    Array::from_slice(&inputs, &[batch as i32, length as i32]),
                    kv,
                    Array::from_slice(&vec![past; batch], &[batch as i32]),
                    Array::from_slice(&targets, &[batch as i32, length as i32, 1]),
                    Array::from_slice(&mask, &[batch as i32, length as i32]),
                    first,
                ])?;
                let values = output.pop().unwrap().index(..actual as i32);
                values.eval()?;
                for (&index, &value) in chunk.iter().zip(values.as_slice::<f32>()) {
                    scores[index] = value;
                }
            }
        }
        Ok(scores)
    }

    fn run(&mut self, ids: &Array, kv: &Array) -> Result<(Array, Array), Error> {
        // 固定 KV 宽度并分桶 batch，减少逐键出现新形状时的图编译抖动。
        // 位置嵌入用真实 offset；左侧补零 KV 被 mask 排除，不能按补齐宽度取位置。
        let (actual, length, past) = (ids.shape()[0], ids.shape()[1], kv.shape()[3]);
        let batch = [1, 8, 16, 32, 64]
            .into_iter()
            .find(|&n| n >= actual)
            .ok_or("GPU batch 过大")?;
        let width = self.config.context as i32;
        let ids = ops::pad(ids, &[(0, batch - actual), (0, 0)], None, None)?;
        let padded = ops::pad(
            kv,
            &[
                (0, 0),
                (0, batch - actual),
                (0, 0),
                (width - past, 0),
                (0, 0),
            ],
            None,
            None,
        )?;
        let offsets = Array::from_slice(&vec![past; batch as usize], &[batch]);
        let mut out = (self.forward)(&[ids, padded, offsets])?;
        let kv = out.pop().unwrap();
        Ok((
            out.pop().unwrap().index((..actual, .., ..)),
            kv.index((.., ..actual, .., width - past..width + length, ..)),
        ))
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        text.chars()
            .map(|c| self.index.get(&c).copied().unwrap_or(1))
            .collect()
    }

    fn next_scores(&self, logits: Array) -> Result<Array, Exception> {
        if self.config.scoring.self_normalized {
            Ok(logits)
        } else {
            Ok(&logits - logits.logsumexp_axis(-1, true)?)
        }
    }

    fn seed(&mut self, context: &str) -> Result<(), Error> {
        if self.context.as_deref() == Some(context) {
            return Ok(());
        }
        self.reset();
        let mut ids = vec![2u32];
        ids.extend(self.encode(context));
        if ids.len() >= self.config.context {
            return Err("小模型前文过长".into());
        }
        let empty = ops::zeros_dtype(
            &[
                2 * self.config.n_layer as i32,
                1,
                self.config.n_head,
                0,
                self.config.n_embd / self.config.n_head,
            ],
            Dtype::Float32,
        )?;
        let (logits, kv) = self.run(&Array::from_slice(&ids, &[1, ids.len() as i32]), &empty)?;
        let next = self.next_scores(logits.index((0, -1, ..)))?;
        let kv = kv.index((.., 0, .., .., ..)).contiguous()?;
        transforms::eval([&next, &kv])?;
        self.states.insert(
            vec![],
            State {
                kv,
                next,
                score: 0.0,
            },
        );
        self.context = Some(context.into());
        Ok(())
    }

    /// Edits reuse candidate prefixes, with a smaller persistent budget.
    /// Materialize retained KV slices so leaf states do not retain padded batch workspaces.
    pub(crate) fn score_streaming(
        &mut self,
        context: &str,
        texts: &[&str],
    ) -> Result<Vec<f32>, Error> {
        let scores = self.log_probabilities(context, texts)?;
        while self.fifo.len() > 1024 {
            if let Some(old) = self.fifo.pop_front() {
                self.states.remove(&old);
            }
        }
        transforms::eval(self.states.values().map(|s| &s.kv))?;
        Ok(scores)
    }

    /// 与 reference 一致返回每字均值；调用方负责上下文裁剪和未知字质量分配。
    pub fn log_probabilities(&mut self, context: &str, texts: &[&str]) -> Result<Vec<f32>, Error> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.seed(context)?;
        let encoded: Vec<_> = texts.iter().map(|t| self.encode(t)).collect();
        let prefix_len = self.context.as_ref().unwrap().chars().count() + 1;
        if encoded
            .iter()
            .any(|t| t.is_empty() || t.len() + prefix_len > self.config.context)
        {
            return Err("小模型候选为空或超过窗口，拒绝截断评分".into());
        }
        let mut needed = BTreeSet::new();
        for ids in &encoded {
            for end in 1..ids.len() {
                if !self.states.contains_key(&ids[..end]) {
                    needed.insert(ids[..end].to_vec());
                }
            }
        }
        let max = encoded.iter().map(Vec::len).max().unwrap();
        for depth in 1..max {
            let nodes: Vec<_> = needed
                .iter()
                .filter(|p| p.len() == depth)
                .cloned()
                .collect();
            for chunk in nodes.chunks(64) {
                let parents: Vec<_> = chunk
                    .iter()
                    .map(|p| self.states[&p[..p.len() - 1]].clone())
                    .collect();
                let ids: Vec<_> = chunk.iter().map(|p| *p.last().unwrap()).collect();
                let chosen: Vec<_> = parents
                    .iter()
                    .zip(&ids)
                    .map(|(s, &id)| s.next.index(id as i32))
                    .collect();
                let scores = ops::stack(&chosen, 0)?;
                let packed =
                    ops::stack(&parents.iter().map(|s| s.kv.clone()).collect::<Vec<_>>(), 1)?;
                let (logits, kv) =
                    self.run(&Array::from_slice(&ids, &[ids.len() as i32, 1]), &packed)?;
                let next = self.next_scores(logits.index((.., 0, ..)))?;
                // Evaluate chosen probabilities with the forward outputs in one fence.
                transforms::eval([&scores, &next, &kv])?;
                let scores = scores.as_slice::<f32>().to_vec();
                for (i, node) in chunk.iter().enumerate() {
                    self.states.insert(
                        node.clone(),
                        State {
                            kv: kv.index((.., i as i32, .., .., ..)).contiguous()?,
                            next: next.index(i as i32),
                            score: parents[i].score + scores[i],
                        },
                    );
                    self.fifo.push_back(node.clone());
                }
            }
        }
        let chosen: Vec<_> = encoded
            .iter()
            .map(|ids| {
                self.states[&ids[..ids.len() - 1]]
                    .next
                    .index(*ids.last().unwrap() as i32)
            })
            .collect();
        let values = ops::stack(&chosen, 0)?;
        values.eval()?;
        let result = encoded
            .iter()
            .zip(values.as_slice::<f32>())
            .map(|(ids, &p)| (self.states[&ids[..ids.len() - 1]].score + p) / ids.len() as f32)
            .collect();
        // 按调用批次完成后再限额，不能在创建本批后代时逐个删除其父节点。
        while self.fifo.len() > 2048 {
            if let Some(old) = self.fifo.pop_front() {
                self.states.remove(&old);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "需要本机权重与 Metal"]
    fn actual_complete_batch_scores_match_cpu_without_prefix_states() {
        let path = std::env::var_os("MUBI_TINY_MODEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "target/resources/models/sentence-model.safetensors".into());
        let reference = chinese_ime_lm::SentenceModel::load(&fs::read(&path).unwrap()).unwrap();
        let mut gpu = TinyMlx::load(&path).unwrap();
        for (context, texts) in [
            ("", vec!["我测试", "我测度", "我𠀀", "今天"]),
            ("今天下午", vec!["我去银行办理业务", "我去吃火锅", "好"]),
            ("问题已经解决了", vec!["谢谢你的帮助", "谢谢你地帮助"]),
            ("", vec!["我测试一下結果", "我测试一下结果"]),
        ] {
            let actual = gpu.score_complete(context, &texts).unwrap();
            let expected = reference.score(context, &texts);
            for ((text, a), b) in texts.iter().zip(actual).zip(expected) {
                assert!(
                    (a - b).abs() < 2e-4,
                    "{context} / {text}: batch {a}, CPU {b}"
                );
            }
            assert_eq!(gpu.states.len(), 1);
        }
        let long = "我".repeat(63);
        let rows: Vec<_> = (0..65)
            .map(|i| if i % 2 == 0 { long.as_str() } else { "今天" })
            .collect();
        let actual = gpu.score_complete("", &rows).unwrap();
        let expected = reference.score("", &rows);
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((a - b).abs() < 2e-4);
        }
        let context = "我".repeat(60);
        let actual = gpu.score_complete(&context, &["今天好", "是"]).unwrap();
        let expected = reference.score(&context, &["今天好", "是"]);
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((a - b).abs() < 2e-4);
        }
        assert!(gpu.score_complete("", &[]).unwrap().is_empty());
        assert!(gpu.score_complete("", &[""]).is_err());
        assert!(gpu.score_complete("", &[&"我".repeat(64)]).is_err());
        assert_eq!(gpu.states.len(), 1);
    }

    #[test]
    #[ignore = "需要本机权重与 Metal"]
    fn actual_mlx_scores_match_reference_after_prefix_edits_and_contexts() {
        let path = std::env::var_os("MUBI_TINY_MODEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "target/resources/models/sentence-model.safetensors".into());
        let reference = chinese_ime_lm::SentenceModel::load(&fs::read(&path).unwrap()).unwrap();
        let mut gpu = TinyMlx::load(&path).unwrap();
        for (context, texts) in [
            ("", vec!["我测试", "我测度", "我𠀀", "今天"]),
            ("", vec!["我测试一下结果", "我测试一下", "今天天气很好"]),
            ("", vec!["我测试", "今天"]),
            ("今天下午", vec!["我去银行办理业务", "我去吃火锅"]),
            ("问题已经解决了", vec!["谢谢你的帮助", "谢谢你地帮助"]),
            ("", vec!["我测试一下結果", "我测试一下结果"]),
        ] {
            let actual = gpu.log_probabilities(context, &texts).unwrap();
            let expected = reference.score(context, &texts);
            for ((text, a), b) in texts.iter().zip(actual).zip(expected) {
                assert!((a - b).abs() < 2e-4, "{context} / {text}: GPU {a}, CPU {b}");
            }
        }
        assert!(gpu.log_probabilities("", &[&"我".repeat(64)]).is_err());
    }

    #[test]
    #[ignore = "需要本机权重与 Metal"]
    fn actual_cache_limit_rebuilds_evicted_ancestors() {
        let path = std::env::var_os("MUBI_TINY_MODEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "target/resources/models/sentence-model.safetensors".into());
        let reference = chinese_ime_lm::SentenceModel::load(&fs::read(&path).unwrap()).unwrap();
        let mut gpu = TinyMlx::load(&path).unwrap();
        let chars: Vec<_> = "我们今天的你他来去说是一二三四五六七八九十中国人好有在了不要这那"
            .chars()
            .take(32)
            .collect();
        let texts: Vec<_> = (0..2200)
            .map(|i| {
                format!(
                    "{}{}{}字",
                    chars[i / 1024],
                    chars[(i / 32) % 32],
                    chars[i % 32]
                )
            })
            .collect();
        let refs: Vec<_> = texts.iter().map(String::as_str).collect();
        let original = gpu.log_probabilities("", &refs).unwrap();
        assert_eq!(gpu.states.len(), 2049);
        assert!(!gpu.states.contains_key(&gpu.encode(&texts[0][..3])));
        assert!(gpu.log_probabilities("", &[]).unwrap().is_empty());
        let retry = gpu
            .log_probabilities("", &[&texts[0], &texts[100], &texts[2199]])
            .unwrap();
        let expected = reference.score("", &[&texts[0], &texts[100], &texts[2199]]);
        for ((a, b), i) in retry.into_iter().zip(expected).zip([0, 100, 2199]) {
            assert!((a - b).abs() < 2e-4);
            assert!((a - original[i]).abs() < 2e-4);
        }
        let bounded = gpu.score_streaming("", &refs).unwrap();
        assert_eq!(gpu.states.len(), 1025);
        for (a, b) in bounded.into_iter().zip(original) {
            assert!((a - b).abs() < 2e-4);
        }
        let retry = gpu.score_streaming("", &[&texts[0], &texts[2199]]).unwrap();
        let expected = reference.score("", &[&texts[0], &texts[2199]]);
        for (a, b) in retry.into_iter().zip(expected) {
            assert!((a - b).abs() < 2e-4);
        }
        let bulk = gpu.score_complete("", &["我测试一下"]).unwrap();
        let expected = reference.score("", &["我测试一下"]);
        assert!((bulk[0] - expected[0]).abs() < 2e-4);
        assert_eq!(gpu.states.len(), 1);
    }
}
