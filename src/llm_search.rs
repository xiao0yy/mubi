//! 完整合法码表图上的模型 Beam 搜索。

use crate::decoder::CodeGraphEdge;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub type Error = Box<dyn std::error::Error>;

/// 默认同步调用不取消；后台任务使用共享代次作废正在进行的搜索。
#[derive(Clone, Default)]
pub struct Cancellation(Option<(Arc<AtomicU64>, u64)>);

impl Cancellation {
    #[cfg(feature = "tiny")]
    pub(crate) fn new(current: Arc<AtomicU64>, generation: u64) -> Self {
        Self(Some((current, generation)))
    }

    pub fn check(&self) -> Result<(), Error> {
        if self
            .0
            .as_ref()
            .is_some_and(|(current, generation)| current.load(Ordering::SeqCst) != *generation)
        {
            return Err("搜索任务已取消".into());
        }
        Ok(())
    }
}

pub trait PrefixScorer {
    fn check_cancelled(&self) -> Result<(), Error> {
        Ok(())
    }
    fn score(&mut self, texts: &[String]) -> Result<Vec<f64>, Error>;
    fn retain(&mut self, texts: &[String]) -> Result<(), Error>;
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct LlmCandidate {
    /// 补码候选对应的完整键串；segments 的偏移只覆盖实际输入。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion: Option<String>,
    pub text: String,
    pub score: f64,
    pub segments: Vec<CodeGraphEdge>,
}

/// 补码可作为备选；有精确整句时，空格仍提交得分最高的精确候选。
pub fn sort_long_candidates(candidates: &mut [LlmCandidate]) {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.text.cmp(&b.text)));
    if let Some(first) = candidates.iter().position(|c| c.completion.is_none()) {
        candidates[..=first].rotate_right(1);
    }
}

#[derive(Default, Debug, serde::Serialize)]
pub struct SearchStats {
    pub scored_prefixes: usize,
    pub expanded_paths: usize,
    pub forward_tokens: usize,
    pub new_prefixes: usize,
    pub reused_prefixes: usize,
}

fn best(beam: &mut BTreeMap<String, LlmCandidate>, width: usize) {
    let mut candidates: Vec<_> = std::mem::take(beam).into_values().collect();
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.text.cmp(&b.text)));
    candidates.truncate(width);
    *beam = candidates
        .into_iter()
        .map(|c| (c.text.clone(), c))
        .collect();
}

fn ordered(beam: &BTreeMap<String, LlmCandidate>) -> Vec<&LlmCandidate> {
    let mut candidates: Vec<_> = beam.values().collect();
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.text.cmp(&b.text)));
    candidates
}

pub fn search_graph(
    keys: &str,
    edges: &[CodeGraphEdge],
    scorer: &mut impl PrefixScorer,
    width: usize,
) -> Result<(Vec<LlmCandidate>, SearchStats), Error> {
    search_graph_with_limit(keys, edges, scorer, width, 10)
}

pub fn search_graph_with_limit(
    keys: &str,
    edges: &[CodeGraphEdge],
    scorer: &mut impl PrefixScorer,
    width: usize,
    limit: usize,
) -> Result<(Vec<LlmCandidate>, SearchStats), Error> {
    if width == 0 {
        return Err("搜索宽度必须大于 0".into());
    }
    // 补码单独保留终点，不能在裁剪时挤掉精确路径。
    let completed_end = keys.len() + 1;
    let mut outgoing = vec![Vec::new(); keys.len() + 1];
    let mut tails = vec![Vec::new(); keys.len() + 1];
    for edge in edges {
        if edge.start >= edge.end || edge.text.is_empty() {
            return Err("候选边不能为空".into());
        }
        if keys.get(edge.start..edge.end) == Some(edge.code.as_str()) {
            outgoing[edge.start].push((edge, edge.end));
        } else if edge.completes_tail(keys) {
            tails[edge.start].push((edge, completed_end));
        } else {
            return Err("候选编码与键串不符".into());
        }
    }
    let mut reachable = vec![false; completed_end + 1];
    reachable[keys.len()] = true;
    reachable[completed_end] = true;
    for position in (0..keys.len()).rev() {
        reachable[position] = !tails[position].is_empty()
            || outgoing[position].iter().any(|&(_, end)| reachable[end]);
    }
    if !reachable[0] {
        return Ok((vec![], SearchStats::default()));
    }
    let mut beams = vec![BTreeMap::new(); completed_end + 1];
    beams[0].insert(
        String::new(),
        LlmCandidate {
            completion: None,
            text: String::new(),
            score: 0.0,
            segments: vec![],
        },
    );
    let mut scores = HashMap::new();
    let mut stats = SearchStats::default();
    for position in 0..keys.len() {
        scorer.check_cancelled()?;
        best(&mut beams[position], width);
        let current = std::mem::take(&mut beams[position]);
        let mut extensions = BTreeMap::new();
        for (rank, hypothesis) in ordered(&current).into_iter().enumerate() {
            // 每个末段只延伸前两条前缀，精确候选仍用原搜索宽度。
            let tail_edges = if rank < 2 {
                tails[position].as_slice()
            } else {
                &[]
            };
            for &(edge, end) in outgoing[position].iter().chain(tail_edges) {
                if !reachable[end] {
                    continue;
                }
                let text = format!("{}{}", hypothesis.text, edge.text);
                // Remember the path until pruning; most extensions will be discarded.
                extensions.entry((end, text)).or_insert((hypothesis, edge));
                stats.expanded_paths += 1;
            }
        }
        let missing: Vec<_> = extensions
            .keys()
            .map(|(_, text)| text)
            .filter(|text| !scores.contains_key(*text))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if !missing.is_empty() {
            let values = scorer.score(&missing)?;
            scorer.check_cancelled()?;
            if values.len() != missing.len() || values.iter().any(|v| !v.is_finite()) {
                return Err("评分器返回数量或分数不合法".into());
            }
            scores.extend(missing.into_iter().zip(values));
        }
        let ends: BTreeSet<_> = extensions.keys().map(|(end, _)| *end).collect();
        for end in ends {
            let beam = &mut beams[end];
            let mut choices: Vec<_> = beam
                .values()
                .map(|c| (c.score, c.text.as_str(), None))
                .collect();
            for ((_, text), &source) in
                extensions.range((end, String::new())..(end + 1, String::new()))
            {
                // Existing paths win duplicate texts, as before.
                if !beam.contains_key(text) {
                    choices.push((scores[text], text.as_str(), Some(source)));
                }
            }
            choices.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(b.1)));
            choices.truncate(width);
            let selected: Vec<_> = choices
                .into_iter()
                .map(|(score, text, source)| (score, text.to_owned(), source))
                .collect();
            let mut next = BTreeMap::new();
            for (score, text, source) in selected {
                let candidate = if let Some((hypothesis, edge)) = source {
                    let mut segments = hypothesis.segments.clone();
                    segments.push(edge.clone());
                    LlmCandidate {
                        completion: (end == completed_end)
                            .then(|| format!("{}{}", &keys[..edge.start], edge.code)),
                        text: text.clone(),
                        score,
                        segments,
                    }
                } else {
                    beam.remove(&text).unwrap()
                };
                next.insert(text, candidate);
            }
            *beam = next;
        }
        let live: Vec<_> = beams
            .iter()
            .flat_map(|b| ordered(b).into_iter().map(|c| c.text.clone()))
            .collect();
        scorer.retain(&live)?;
    }
    let completions = beams.pop().unwrap();
    let mut candidates: Vec<_> = beams.pop().unwrap().into_values().collect();
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.text.cmp(&b.text)));
    candidates.truncate(limit);
    // 仅将词模型最看好的几条新文本交给后续整句重排。
    let exact: BTreeSet<_> = candidates.iter().map(|c| c.text.as_str()).collect();
    let extra: Vec<_> = ordered(&completions)
        .into_iter()
        .filter(|c| !exact.contains(c.text.as_str()))
        .take(4.min(limit))
        .cloned()
        .collect();
    candidates.extend(extra);
    stats.scored_prefixes = scores.len();
    Ok((candidates, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scorer;
    impl PrefixScorer for Scorer {
        fn score(&mut self, texts: &[String]) -> Result<Vec<f64>, Error> {
            Ok(texts
                .iter()
                .map(|t| if t.starts_with('我') { -1.0 } else { -10.0 })
                .collect())
        }
        fn retain(&mut self, _: &[String]) -> Result<(), Error> {
            Ok(())
        }
    }
    fn edge(start: usize, end: usize, code: &str, text: &str) -> CodeGraphEdge {
        CodeGraphEdge {
            start,
            end,
            code: code.into(),
            text: text.into(),
        }
    }
    #[test]
    fn scores_before_pruning_and_preserves_legal_path() {
        let edges = vec![
            edge(0, 1, "q", "金"),
            edge(0, 1, "q", "我"),
            edge(1, 3, "ab", "测试"),
        ];
        let (candidates, _) = search_graph("qab", &edges, &mut Scorer, 1).unwrap();
        assert_eq!(candidates[0].text, "我测试");
        assert_eq!(candidates[0].segments.len(), 2);
    }
    #[test]
    fn validates_edges_and_drops_dead_ends() {
        assert!(search_graph("q", &[edge(0, 1, "a", "我")], &mut Scorer, 8).is_err());
        assert!(search_graph("q", &[edge(0, 2, "qa", "我")], &mut Scorer, 8).is_err());
        let (candidates, stats) =
            search_graph("qab", &[edge(0, 1, "q", "我")], &mut Scorer, 8).unwrap();
        assert!(candidates.is_empty());
        assert_eq!(stats.scored_prefixes, 0);
    }

    #[test]
    fn only_the_last_segment_can_complete_one_key() {
        let keys = "abcde";
        let prefix = edge(0, 3, "abc", "我");
        let tail = edge(3, 5, "def", "们");
        let mut edges = vec![prefix.clone(), tail.clone()];
        let (only, _) = search_graph(keys, &edges, &mut Scorer, 1).unwrap();
        assert_eq!(only[0].completion.as_deref(), Some("abcdef"));
        assert_eq!(only[0].segments[1].end, keys.len());
        edges.extend([edge(3, 5, "de", "的"), edge(3, 5, "de", "们")]);
        let (both, _) = search_graph(keys, &edges, &mut Scorer, 8).unwrap();
        assert_eq!(both.len(), 2);
        assert!(both.iter().all(|c| c.completion.is_none()));

        for invalid in [
            edge(0, 3, "abcd", "我"),
            edge(3, 5, "dxyz", "们"),
            edge(3, 5, "defg", "们"),
        ] {
            assert!(search_graph(keys, &[prefix.clone(), invalid], &mut Scorer, 1).is_err());
        }
    }

    #[test]
    fn pruning_keeps_existing_duplicate_path_and_partial_code_boundaries() {
        let edges = vec![
            edge(0, 1, "a", "我"),
            edge(0, 1, "a", "他"),
            edge(0, 2, "ab", "我测"),
            edge(0, 3, "abc", "我测试"),
            edge(1, 2, "b", "测"),
            edge(1, 3, "bc", "测试"),
            edge(2, 3, "c", "试"),
        ];
        let (candidates, _) = search_graph_with_limit("abc", &edges, &mut Scorer, 2, 2).unwrap();
        assert_eq!(
            candidates
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>(),
            ["我测试", "他测试"]
        );
        assert_eq!(candidates[0].segments.len(), 1);
        assert_eq!(candidates[0].segments[0].code, "abc");
        assert_eq!(
            candidates[1]
                .segments
                .iter()
                .map(|s| (s.start, s.end, s.code.as_str()))
                .collect::<Vec<_>>(),
            [(0, 1, "a"), (1, 3, "bc")]
        );
    }
}
