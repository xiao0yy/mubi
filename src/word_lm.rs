//! Corpus-trained ARPA word trigrams, with backoff and Viterbi word segmentation.
//! Runtime and resource conversion are both Rust; no KenLM runtime is linked.
use crate::llm_search::Error;
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
    sync::Arc,
};

const MAGIC: &[u8; 8] = b"MUBIWM01";
const BITS: u32 = 21;
const MASK: u64 = (1 << BITS) - 1;

#[derive(Clone, Copy)]
struct Gram {
    key: u64,
    probability: f32,
    backoff: f32,
}
struct Word {
    text: String,
    probability: f32,
    backoff: f32,
}
struct Node {
    children: Vec<(char, usize)>,
    word: Option<u32>,
    best: f32,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            children: Vec::new(),
            word: None,
            best: f32::NEG_INFINITY,
        }
    }
}

pub struct WordModel {
    words: Vec<Word>,
    vocabulary_size: usize,
    bigrams: Vec<Gram>,
    trigrams: Vec<Gram>,
    trie: Vec<Node>,
    unknown: u32,
    begin: u32,
}

fn pair(a: u32, b: u32) -> u64 {
    (u64::from(a) << BITS) | u64::from(b)
}
fn triple(a: u32, b: u32, c: u32) -> u64 {
    (pair(a, b) << BITS) | u64::from(c)
}

impl WordModel {
    /// Source probabilities and backoff weights are preserved, not re-estimated.
    pub fn from_arpa(reader: impl BufRead) -> Result<Self, Error> {
        let mut words = Vec::new();
        let mut ids = HashMap::new();
        let mut bigrams = Vec::new();
        let mut trigrams = Vec::new();
        let mut order = 0;
        for line in reader.lines() {
            let line = line?;
            let line = line.trim();
            if line.starts_with('\\') {
                order = match line {
                    "\\1-grams:" => 1,
                    "\\2-grams:" => 2,
                    "\\3-grams:" => 3,
                    _ => 0,
                };
                continue;
            }
            if order == 0 || line.is_empty() {
                continue;
            }
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.len() < order + 1 {
                return Err("invalid ARPA row".into());
            }
            let probability = fields[0].parse::<f32>()?;
            let backoff = fields
                .get(order + 1)
                .map(|v| v.parse::<f32>())
                .transpose()?
                .unwrap_or(0.);
            if !probability.is_finite() || !backoff.is_finite() {
                return Err("non-finite ARPA weight".into());
            }
            if order == 1 {
                let id = u32::try_from(words.len())?;
                if u64::from(id) > MASK || ids.insert(fields[1].to_owned(), id).is_some() {
                    return Err("invalid ARPA vocabulary".into());
                }
                words.push(Word {
                    text: fields[1].into(),
                    probability,
                    backoff,
                });
            } else {
                let indices = fields[1..=order]
                    .iter()
                    .map(|word| {
                        ids.get(*word)
                            .copied()
                            .ok_or("ARPA references unknown word")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let key = if order == 2 {
                    pair(indices[0], indices[1])
                } else {
                    triple(indices[0], indices[1], indices[2])
                };
                let gram = Gram {
                    key,
                    probability,
                    backoff,
                };
                if order == 2 {
                    bigrams.push(gram);
                } else {
                    trigrams.push(gram);
                }
            }
        }
        bigrams.sort_unstable_by_key(|g| g.key);
        trigrams.sort_unstable_by_key(|g| g.key);
        Self::new(words, ids, bigrams, trigrams)
    }

    fn new(
        words: Vec<Word>,
        ids: HashMap<String, u32>,
        bigrams: Vec<Gram>,
        trigrams: Vec<Gram>,
    ) -> Result<Self, Error> {
        let unknown = *ids.get("<unk>").ok_or("word model missing <unk>")?;
        // libime's ARPA has no sentence markers; <unk> has zero backoff there.
        let begin = ids.get("<s>").copied().unwrap_or(unknown);
        let mut trie = vec![Node::default()];
        for (id, word) in words.iter().enumerate() {
            if word.text.starts_with('<') {
                continue;
            }
            let mut node = 0;
            trie[node].best = trie[node].best.max(word.probability);
            for ch in word.text.chars() {
                let child = trie[node].children.binary_search_by_key(&ch, |(c, _)| *c);
                node = match child {
                    Ok(index) => trie[node].children[index].1,
                    Err(index) => {
                        let child = trie.len();
                        trie.push(Node::default());
                        trie[node].children.insert(index, (ch, child));
                        child
                    }
                };
                trie[node].best = trie[node].best.max(word.probability);
            }
            trie[node].word = Some(id as u32);
        }
        for node in &mut trie {
            node.children.sort_unstable_by_key(|(ch, _)| *ch);
        }
        Ok(Self {
            words,
            // The string-to-ID map is only needed while constructing the model.
            vocabulary_size: ids.len(),
            bigrams,
            trigrams,
            trie,
            unknown,
            begin,
        })
    }

    pub fn write(&self, path: &Path) -> Result<(), Error> {
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(MAGIC)?;
        for count in [self.words.len(), self.bigrams.len(), self.trigrams.len()] {
            out.write_all(&(count as u32).to_le_bytes())?;
        }
        for word in &self.words {
            out.write_all(&(word.text.len() as u32).to_le_bytes())?;
            out.write_all(word.text.as_bytes())?;
            out.write_all(&word.probability.to_le_bytes())?;
            out.write_all(&word.backoff.to_le_bytes())?;
        }
        for gram in self.bigrams.iter().chain(&self.trigrams) {
            out.write_all(&gram.key.to_le_bytes())?;
            out.write_all(&gram.probability.to_le_bytes())?;
            out.write_all(&gram.backoff.to_le_bytes())?;
        }
        out.flush()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, Error> {
        let mut input = BufReader::new(File::open(path)?);
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err("invalid word model version".into());
        }
        fn u32_in(input: &mut impl Read) -> Result<u32, Error> {
            let mut b = [0; 4];
            input.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        }
        fn f32_in(input: &mut impl Read) -> Result<f32, Error> {
            let v = f32::from_bits(u32_in(input)?);
            if !v.is_finite() {
                return Err("invalid word model weight".into());
            }
            Ok(v)
        }
        let counts = [
            u32_in(&mut input)?,
            u32_in(&mut input)?,
            u32_in(&mut input)?,
        ];
        if counts[0] == 0
            || u64::from(counts[0]) > MASK
            || counts[1] > 20_000_000
            || counts[2] > 20_000_000
        {
            return Err("invalid word model counts".into());
        }
        let mut words = Vec::with_capacity(counts[0] as usize);
        let mut ids = HashMap::with_capacity(counts[0] as usize);
        for id in 0..counts[0] {
            let len = u32_in(&mut input)? as usize;
            if len == 0 || len > 4096 {
                return Err("invalid word model token".into());
            }
            let mut bytes = vec![0; len];
            input.read_exact(&mut bytes)?;
            let text = String::from_utf8(bytes)?;
            ids.insert(text.clone(), id);
            words.push(Word {
                text,
                probability: f32_in(&mut input)?,
                backoff: f32_in(&mut input)?,
            });
        }
        let mut read_grams = |count: u32, order: u32| -> Result<Vec<Gram>, Error> {
            let mut grams = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let mut b = [0; 8];
                input.read_exact(&mut b)?;
                let key = u64::from_le_bytes(b);
                let valid_ids =
                    (0..order).all(|i| (key >> (i * BITS)) & MASK < u64::from(counts[0]));
                if !valid_ids
                    || key >> (order * BITS) != 0
                    || grams.last().is_some_and(|g: &Gram| g.key >= key)
                {
                    return Err("invalid word model index".into());
                }
                grams.push(Gram {
                    key,
                    probability: f32_in(&mut input)?,
                    backoff: f32_in(&mut input)?,
                });
            }
            Ok(grams)
        };
        let bigrams = read_grams(counts[1], 2)?;
        let trigrams = read_grams(counts[2], 3)?;
        Self::new(words, ids, bigrams, trigrams)
    }

    fn find(grams: &[Gram], key: u64) -> Option<Gram> {
        grams
            .binary_search_by_key(&key, |g| g.key)
            .ok()
            .map(|i| grams[i])
    }

    /// ARPA backoff, with log10 probabilities converted to natural logarithms.
    fn next(&self, history: [u32; 2], word: u32) -> f64 {
        let [a, b] = history;
        if let Some(g) = Self::find(&self.trigrams, triple(a, b, word)) {
            return f64::from(g.probability) * std::f64::consts::LN_10;
        }
        let backoff = Self::find(&self.bigrams, pair(a, b)).map_or(0., |g| g.backoff);
        let score = Self::find(&self.bigrams, pair(b, word)).map_or(
            self.words[b as usize].backoff + self.words[word as usize].probability,
            |g| g.probability,
        );
        f64::from(backoff + score) * std::f64::consts::LN_10
    }

    fn matches(&self, chars: &[char], start: usize) -> Vec<(usize, u32)> {
        let mut matches = Vec::new();
        let mut node = 0;
        for (i, ch) in chars.iter().enumerate().skip(start) {
            let Ok(child) = self.trie[node]
                .children
                .binary_search_by_key(ch, |(c, _)| *c)
            else {
                break;
            };
            node = self.trie[node].children[child].1;
            if let Some(word) = self.trie[node].word {
                matches.push((i + 1, word));
            }
        }
        if !matches.iter().any(|(end, _)| *end == start + 1) {
            matches.push((start + 1, self.unknown));
        }
        matches
    }

    /// Retains distinct two-word histories instead of collapsing to one word split.
    fn segment(&self, text: &str, history: [u32; 2]) -> (f64, [u32; 2]) {
        let chars: Vec<_> = text.chars().collect();
        let mut states: Vec<BTreeMap<[u32; 2], f64>> = vec![BTreeMap::new(); chars.len() + 1];
        states[0].insert(history, 0.);
        for start in 0..chars.len() {
            let mut sources: Vec<_> = states[start].iter().map(|(&h, &s)| (h, s)).collect();
            sources.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            sources.truncate(8);
            let matches = self.matches(&chars, start);
            for (history, score) in sources {
                for &(end, word) in &matches {
                    let score = score + self.next(history, word);
                    let next = [history[1], word];
                    let best = states[end].entry(next).or_insert(f64::NEG_INFINITY);
                    *best = best.max(score);
                }
            }
            states[start].clear();
        }
        states
            .pop()
            .unwrap()
            .into_iter()
            .map(|(h, s)| (s, h))
            .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)))
            .unwrap_or((0., history))
    }

    pub fn context(&self, text: &str) -> [u32; 2] {
        self.segment(text, [self.begin, self.begin]).1
    }
    pub fn score(&self, history: [u32; 2], text: &str) -> f64 {
        self.segment(text, history).0
    }
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    fn advance(&self, frame: &Frame, ch: char) -> Frame {
        let mut states = BTreeMap::new();
        let mut add = |node, history, score| {
            let best = states.entry((node, history)).or_insert(f64::NEG_INFINITY);
            *best = best.max(score);
        };
        for state in &frame.0 {
            let child = self.trie[state.node]
                .children
                .binary_search_by_key(&ch, |(c, _)| *c)
                .ok()
                .map(|i| self.trie[state.node].children[i].1);
            if let Some(node) = child {
                if let Some(word) = self.trie[node].word {
                    add(
                        0,
                        [state.history[1], word],
                        state.score + self.next(state.history, word),
                    );
                }
                if !self.trie[node].children.is_empty() {
                    add(node, state.history, state.score);
                }
            }
            if state.node == 0 && child.is_none_or(|node| self.trie[node].word.is_none()) {
                add(
                    0,
                    [state.history[1], self.unknown],
                    state.score + self.next(state.history, self.unknown),
                );
            }
        }
        let mut states: Vec<_> = states
            .into_iter()
            .map(|((node, history), score)| State {
                node,
                history,
                score,
            })
            .collect();
        states.sort_by(|a, b| {
            self.bound(b)
                .total_cmp(&self.bound(a))
                .then(a.node.cmp(&b.node))
                .then(a.history.cmp(&b.history))
        });
        states.truncate(16);
        Frame(states)
    }

    fn bound(&self, state: &State) -> f64 {
        state.score
            + if state.node == 0 {
                0.
            } else {
                f64::from(self.trie[state.node].best) * std::f64::consts::LN_10
            }
    }
}

#[derive(Clone)]
struct State {
    node: usize,
    history: [u32; 2],
    score: f64,
}
#[derive(Clone)]
struct Frame(Vec<State>);

/// Incremental word-lattice states. A pending word survives character/code boundaries.
pub struct WordScorer {
    model: Arc<WordModel>,
    initial: Frame,
    frames: HashMap<String, Frame>,
    context: String,
    cancellation: crate::llm_search::Cancellation,
}

impl WordScorer {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let model = Arc::new(WordModel::load(path)?);
        let initial = Frame(vec![State {
            node: 0,
            history: [model.begin; 2],
            score: 0.,
        }]);
        Ok(Self {
            model,
            initial,
            frames: HashMap::new(),
            context: String::new(),
            cancellation: Default::default(),
        })
    }

    pub fn condition(&mut self, context: &str, cancellation: crate::llm_search::Cancellation) {
        self.cancellation = cancellation;
        if self.context != context {
            self.initial = Frame(vec![State {
                node: 0,
                history: self.model.context(context),
                score: 0.,
            }]);
            self.context = context.into();
            self.frames.clear();
        }
    }

    fn frame(&mut self, text: &str) -> Frame {
        if let Some(frame) = self.frames.get(text) {
            return frame.clone();
        }
        let start = text
            .char_indices()
            .map(|(i, _)| i)
            .rev()
            .find(|&i| self.frames.contains_key(&text[..i]))
            .unwrap_or(0);
        let mut frame = self
            .frames
            .get(&text[..start])
            .cloned()
            .unwrap_or_else(|| self.initial.clone());
        for (offset, ch) in text[start..].char_indices() {
            frame = self.model.advance(&frame, ch);
            self.frames
                .insert(text[..start + offset + ch.len_utf8()].into(), frame.clone());
        }
        frame
    }

    pub fn complete_score(&mut self, text: &str) -> f64 {
        self.frame(text)
            .0
            .into_iter()
            .filter(|s| s.node == 0)
            .map(|s| s.score)
            .max_by(f64::total_cmp)
            .unwrap_or(-1e9)
    }

    pub fn reset(&mut self) {
        self.frames.clear();
    }
}

impl crate::llm_search::PrefixScorer for WordScorer {
    fn check_cancelled(&self) -> Result<(), Error> {
        self.cancellation.check()
    }
    fn score(&mut self, texts: &[String]) -> Result<Vec<f64>, Error> {
        let mut scores = Vec::with_capacity(texts.len());
        for text in texts {
            self.cancellation.check()?;
            let frame = self.frame(text);
            scores.push(
                frame
                    .0
                    .iter()
                    .map(|s| self.model.bound(s))
                    .max_by(f64::total_cmp)
                    .unwrap_or(-1e9),
            );
        }
        Ok(scores)
    }
    fn retain(&mut self, texts: &[String]) -> Result<(), Error> {
        let keep: std::collections::HashSet<_> = texts.iter().collect();
        self.frames.retain(|text, _| keep.contains(text));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn arpa_backoff_context_order_and_binary_roundtrip() {
        let arpa = "\\1-grams:\n-6 <unk> 0\n-1 <s> -0.5\n-2 查看 -0.2\n-3 端口 -0.3\n-2 商品 -0.4\n\\2-grams:\n-1 查看 端口 -0.2\n-4 查看 商品 -0.1\n\\3-grams:\n-0.2 <s> 查看 端口\n\\end\\\n";
        let model = WordModel::from_arpa(Cursor::new(arpa)).unwrap();
        let history = model.context("查看");
        assert!(model.score(history, "端口") > model.score(history, "商品"));
        assert!(
            model.score([model.begin; 2], "查看端口") > model.score([model.begin; 2], "端口查看")
        );
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("words.bin");
        model.write(&path).unwrap();
        let loaded = WordModel::load(&path).unwrap();
        assert!((loaded.score(history, "端口") - model.score(history, "端口")).abs() < 1e-8);
        assert_eq!(loaded.vocabulary_size(), 5);
        assert!(loaded.score(history, "龘").is_finite());
        let mut scorer = WordScorer::load(&path).unwrap();
        scorer.condition("查看", Default::default());
        use crate::llm_search::PrefixScorer;
        scorer
            .score(&["端".into(), "端口".into(), "商品".into()])
            .unwrap();
        assert!((scorer.complete_score("端口") - loaded.score(history, "端口")).abs() < 1e-8);
        scorer.condition("", Default::default());
        assert!(scorer.complete_score("查看端口") > scorer.complete_score("端口查看"));
    }
}
