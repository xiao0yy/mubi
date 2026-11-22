//! Bounded pairwise personal scoring; no code-string or complete-context keys.
use crate::lexicon::Lexicon;
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::collections::BTreeMap;

const MAX_FEATURES: usize = 16384;
const MAX_WEIGHT: f64 = 2.;

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct PersonalRanker {
    weights: BTreeMap<String, f64>,
    #[serde(default)]
    last_used: BTreeMap<String, Cell<u64>>,
    #[serde(default)]
    clock: Cell<u64>,
}

fn features(context: &str, text: &str, lexicon: &Lexicon) -> BTreeMap<String, f64> {
    let mut result = BTreeMap::new();
    let chars: Vec<_> = text.chars().collect();
    for length in 1..=3 {
        for window in chars.windows(length) {
            result.insert(
                format!("c{length}:{}", window.iter().collect::<String>()),
                1.,
            );
        }
    }
    let mut start = 0;
    let mut words = Vec::new();
    for end in lexicon.word_ends(text) {
        words.push(&text[start..end]);
        start = end;
    }
    for (index, word) in words.iter().enumerate() {
        result.insert(format!("w:{word}"), 1.);
        if index == 0 {
            result.insert(format!("head:{word}"), 1.);
        }
        if index + 1 == words.len() {
            result.insert(format!("tail:{word}"), 1.);
        }
        if index > 0 && index + 1 < words.len() {
            result.insert(format!("middle:{word}"), 1.);
        }
    }
    for pair in words.windows(2) {
        result.insert(format!("order:{}\0{}", pair[0], pair[1]), 1.);
    }
    // Local context is supplementary; global word and position features still apply.
    if let (Some(last), Some(first)) = (context.chars().last(), chars.first()) {
        result.insert(format!("context:{last}{first}"), 0.25);
    }
    result
}

impl PersonalRanker {
    pub fn valid(&self) -> bool {
        self.weights.len() <= MAX_FEATURES
            && self.weights.iter().all(|(key, weight)| {
                key.len() <= 512 && weight.is_finite() && weight.abs() <= MAX_WEIGHT
            })
            && self.last_used.len() <= MAX_FEATURES
            && self
                .last_used
                .iter()
                .all(|(key, tick)| self.weights.contains_key(key) && tick.get() <= self.clock.get())
    }

    pub(crate) fn initialize_usage(&mut self) {
        if self.last_used.len() == self.weights.len() {
            return;
        }
        for key in self.weights.keys() {
            self.last_used
                .entry(key.clone())
                .or_insert_with(|| Cell::new(0));
        }
    }

    fn compact(&mut self, protected: &BTreeMap<String, f64>, missing: usize) {
        let now = self.clock.get();
        let mut removable: Vec<_> = self
            .weights
            .iter()
            .filter(|(key, _)| !protected.contains_key(*key))
            .map(|(key, weight)| {
                let used = self.last_used.get(key).map_or(0, Cell::get);
                let importance = weight.abs() / (1. + now.saturating_sub(used) as f64 / 256.);
                (key.clone(), importance, used)
            })
            .collect();
        removable.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)).then(a.0.cmp(&b.0)));
        let target = (MAX_FEATURES * 3 / 4).min(MAX_FEATURES.saturating_sub(missing));
        let count = self.weights.len().saturating_sub(target);
        for (key, _, _) in removable.into_iter().take(count) {
            self.weights.remove(&key);
            self.last_used.remove(&key);
        }
    }

    pub fn adjustment(&self, context: &str, text: &str, lexicon: &Lexicon) -> f64 {
        if self.weights.is_empty() {
            return 0.;
        }
        features(context, text, lexicon)
            .iter()
            .map(|(key, value)| {
                if let Some(used) = self.last_used.get(key) {
                    used.set(self.clock.get());
                }
                self.weights.get(key).copied().unwrap_or(0.) * value
            })
            .sum::<f64>()
            .clamp(-8., 8.)
    }

    /// `margin` is selected score minus displayed first score, including prior learning.
    pub fn learn(
        &mut self,
        context: &str,
        selected: &str,
        first: &str,
        margin: f64,
        lexicon: &Lexicon,
    ) {
        if !margin.is_finite() || selected == first {
            return;
        }
        let mut difference = features(context, selected, lexicon);
        for (key, value) in features(context, first, lexicon) {
            *difference.entry(key).or_default() -= value;
        }
        difference.retain(|_, value| *value != 0.);
        let norm: f64 = difference.values().map(|v| v * v).sum();
        if norm == 0. {
            return;
        }
        let step = (1. - margin).clamp(0., 8.) / norm;
        self.initialize_usage();
        let tick = self.clock.get().saturating_add(1);
        self.clock.set(tick);
        let missing = difference
            .keys()
            .filter(|key| !self.weights.contains_key(*key))
            .count();
        if step > 0. && self.weights.len() + missing > MAX_FEATURES {
            self.compact(&difference, missing);
        }
        for (key, value) in difference {
            if step == 0. {
                continue;
            }
            if self.weights.len() >= MAX_FEATURES && !self.weights.contains_key(&key) {
                continue;
            }
            let weight = self.weights.entry(key.clone()).or_default();
            *weight = (*weight + step * value).clamp(-MAX_WEIGHT, MAX_WEIGHT);
            if weight.abs() < 1e-6 {
                self.weights.remove(&key);
                self.last_used.remove(&key);
            } else {
                self.last_used.insert(key, Cell::new(tick));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CodeTable;
    fn lexicon() -> Lexicon {
        Lexicon::from_table(
            &CodeTable::from_reader(
                std::io::Cursor::new("a\t端口\nb\t商品\nc\t查看\nd\t关闭\ne\t测试\nf\t结果\n"),
                false,
            )
            .unwrap(),
        )
    }
    #[test]
    fn capacity_compaction_keeps_strong_used_preferences_and_accepts_new_features() {
        let lexicon = lexicon();
        let mut ranker = PersonalRanker::default();
        ranker.learn("", "查看端口", "查看商品", -3., &lexicon);
        ranker.clock.set(10000);
        let before = ranker.adjustment("明天", "关闭端口", &lexicon)
            - ranker.adjustment("明天", "关闭商品", &lexicon);
        for index in 0..MAX_FEATURES - ranker.weights.len() {
            ranker.weights.insert(format!("unused:{index:05}"), 1e-4);
        }
        ranker.initialize_usage();
        assert_eq!(ranker.weights.len(), MAX_FEATURES);
        ranker.learn("", "测试结果", "结果测试", -2., &lexicon);
        assert!(ranker.weights.len() < MAX_FEATURES);
        assert!(ranker.valid());
        assert_eq!(
            before,
            ranker.adjustment("明天", "关闭端口", &lexicon)
                - ranker.adjustment("明天", "关闭商品", &lexicon)
        );
        assert!(
            ranker.adjustment("", "测试结果", &lexicon)
                > ranker.adjustment("", "结果测试", &lexicon)
        );
        let restored: PersonalRanker =
            serde_json::from_slice(&serde_json::to_vec(&ranker).unwrap()).unwrap();
        assert!(restored.valid());
        assert_eq!(restored.clock.get(), ranker.clock.get());
        assert_eq!(
            restored.last_used["w:端口"].get(),
            ranker.last_used["w:端口"].get()
        );
    }

    #[test]
    fn recency_breaks_strength_ties_and_old_numeric_weights_load() {
        let mut ranker: PersonalRanker =
            serde_json::from_str(r#"{"weights":{"old":0.1,"recent":0.1,"strong":2.0}}"#).unwrap();
        assert!(ranker.valid());
        ranker.initialize_usage();
        ranker.clock.set(10000);
        ranker.last_used["recent"].set(10000);
        ranker.compact(&BTreeMap::new(), MAX_FEATURES - 2);
        assert!(!ranker.weights.contains_key("old"));
        assert!(ranker.weights.contains_key("recent"));
        assert!(ranker.weights.contains_key("strong"));
        assert!(ranker.valid());
    }
    #[test]
    fn correction_transfers_to_different_context_and_sentence() {
        let lexicon = lexicon();
        let mut ranker = PersonalRanker::default();
        ranker.learn("今天", "查看端口", "查看商品", -3., &lexicon);
        assert!(
            ranker.adjustment("明天", "关闭端口", &lexicon)
                > ranker.adjustment("明天", "关闭商品", &lexicon)
        );
        assert_eq!(ranker.adjustment("", "测试结果", &lexicon), 0.);
    }
    #[test]
    fn learns_order_and_end_position_without_changing_shared_words() {
        let lexicon = lexicon();
        let mut ranker = PersonalRanker::default();
        ranker.learn("", "测试结果", "结果测试", -2., &lexicon);
        assert_eq!(ranker.weights.get("w:测试").copied().unwrap_or(0.), 0.);
        assert_eq!(ranker.weights.get("w:结果").copied().unwrap_or(0.), 0.);
        assert!(
            ranker.adjustment("", "查看测试结果", &lexicon)
                > ranker.adjustment("", "查看结果测试", &lexicon)
        );
        for _ in 0..100 {
            ranker.learn("", "测试结果", "结果测试", -100., &lexicon);
        }
        assert!(ranker.valid());
        assert!(ranker.adjustment("", "测试结果", &lexicon).abs() <= 8.);
    }
}
