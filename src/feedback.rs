//! Explicit candidate corrections, stored locally and applied only to legal long-code paths.
use crate::Decoder;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fs, io, path::Path};

const LIMIT: usize = 256;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Correction {
    #[serde(default)]
    pub context: String,
    pub keys: String,
    pub text: String,
    pub previous_first: String,
    pub selected_rank: usize,
    pub count: u32,
}

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct Feedback {
    corrections: Vec<Correction>,
    #[serde(default)]
    personal: Option<crate::personal::PersonalRanker>,
}

/// One active write and at most one pending complete snapshot.
pub struct FeedbackWriter {
    shared: std::sync::Arc<WriterShared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct WriteState {
    pending: Option<(u64, Feedback)>,
    submitted: u64,
    completed: u64,
    last_error: Option<(io::ErrorKind, String)>,
    stopping: bool,
    stopped: bool,
}

#[derive(Default)]
struct WriterShared {
    state: std::sync::Mutex<WriteState>,
    changed: std::sync::Condvar,
}

// Wake flush waiters even if the writer panics outside the mailbox lock.
struct WriterExit(std::sync::Arc<WriterShared>);
impl Drop for WriterExit {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().stopped = true;
        self.0.changed.notify_all();
    }
}

impl FeedbackWriter {
    pub fn new(path: std::path::PathBuf) -> io::Result<Self> {
        Self::start(move |feedback| {
            feedback.save(&path)?;
            feedback.export(&path.with_file_name("feedback-regression.jsonl"))
        })
    }

    fn start(
        mut write: impl FnMut(&Feedback) -> io::Result<()> + Send + 'static,
    ) -> io::Result<Self> {
        let shared = std::sync::Arc::new(WriterShared::default());
        let worker = shared.clone();
        let thread = std::thread::Builder::new()
            .name("mubi-feedback".into())
            .spawn(move || {
                let _exit = WriterExit(worker.clone());
                loop {
                    let (version, feedback) = {
                        let mut state = worker.state.lock().unwrap();
                        while state.pending.is_none() && !state.stopping {
                            state = worker.changed.wait(state).unwrap();
                        }
                        let Some(pending) = state.pending.take() else {
                            break;
                        };
                        pending
                    };
                    let error = write(&feedback).err();
                    if let Some(error) = &error {
                        eprintln!("木笔：保存本地反馈失败：{error}");
                    }
                    let mut state = worker.state.lock().unwrap();
                    state.completed = version;
                    state.last_error = error.map(|e| (e.kind(), e.to_string()));
                    worker.changed.notify_all();
                }
            })?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    pub fn save(&self, feedback: &Feedback) -> io::Result<()> {
        let snapshot = feedback.clone();
        let mut state = self.shared.state.lock().unwrap();
        if state.stopped || state.stopping {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "feedback writer stopped",
            ));
        }
        state.submitted += 1;
        state.pending = Some((state.submitted, snapshot));
        self.shared.changed.notify_all();
        Ok(())
    }

    /// Wait for this call's latest snapshot or a newer replacement to reach disk.
    pub fn flush(&self) -> io::Result<()> {
        let mut state = self.shared.state.lock().unwrap();
        let target = state.submitted;
        while state.completed < target && !state.stopped {
            state = self.shared.changed.wait(state).unwrap();
        }
        if state.completed < target {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "feedback writer stopped",
            ));
        }
        state.last_error.as_ref().map_or(Ok(()), |(kind, message)| {
            Err(io::Error::new(*kind, message.clone()))
        })
    }
}

impl Drop for FeedbackWriter {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().stopping = true;
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Feedback {
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e),
        };
        let mut result: Self = serde_json::from_slice(&bytes)?;
        if result.personal.as_ref().is_some_and(|p| !p.valid())
            || result.corrections.len() > LIMIT
            || result.corrections.iter().any(|c| {
                !valid_input(&c.keys, &c.text)
                    || c.count == 0
                    || c.count > 32
                    || c.context.chars().count() > 64
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid feedback records",
            ));
        }
        if let Some(personal) = &mut result.personal {
            personal.initialize_usage();
        }
        Ok(result)
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let temporary = path.with_extension("json.tmp");
        let mut options = fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        serde_json::to_writer_pretty(options.open(&temporary)?, self)?;
        fs::rename(temporary, path)
    }

    pub fn initialize_learning(&mut self, decoder: &Decoder, lexicon: &crate::lexicon::Lexicon) {
        if self.personal.is_some() {
            return;
        }
        let mut ranker = crate::personal::PersonalRanker::default();
        for correction in &self.corrections {
            if legal_text(decoder, &correction.keys, &correction.text)
                && legal_text(decoder, &correction.keys, &correction.previous_first)
            {
                for _ in 0..correction.count {
                    let margin = ranker.adjustment(&correction.context, &correction.text, lexicon)
                        - ranker.adjustment(
                            &correction.context,
                            &correction.previous_first,
                            lexicon,
                        );
                    ranker.learn(
                        &correction.context,
                        &correction.text,
                        &correction.previous_first,
                        margin,
                        lexicon,
                    );
                }
            }
        }
        self.personal = Some(ranker);
    }

    pub fn learn_features(
        &mut self,
        context: &str,
        selected: &str,
        first: &str,
        margin: f64,
        lexicon: &crate::lexicon::Lexicon,
    ) {
        self.personal
            .get_or_insert_with(Default::default)
            .learn(context, selected, first, margin, lexicon);
    }

    pub fn adjustment(&self, context: &str, text: &str, lexicon: &crate::lexicon::Lexicon) -> f64 {
        self.personal
            .as_ref()
            .map_or(0., |p| p.adjustment(context, text, lexicon))
    }

    /// Only a deliberate selection of a non-first candidate supplies a correction.
    pub fn record(
        &mut self,
        context: &str,
        keys: &str,
        candidates: &[String],
        selected: usize,
    ) -> bool {
        let Some(text) = candidates.get(selected) else {
            return false;
        };
        if selected == 0 || !valid_input(keys, text) || context.chars().count() > 64 {
            return false;
        }
        let previous = self
            .corrections
            .iter()
            .position(|c| c.context == context && c.keys == keys && c.text == *text)
            .map(|index| self.corrections.remove(index).count)
            .unwrap_or(0);
        for correction in &mut self.corrections {
            if correction.context == context && correction.keys == keys {
                correction.count = correction.count.div_ceil(2);
            }
        }
        self.corrections.push(Correction {
            context: context.into(),
            keys: keys.into(),
            text: text.clone(),
            previous_first: candidates[0].clone(),
            selected_rank: selected + 1,
            count: (previous + 1).min(32),
        });
        if self.corrections.len() > LIMIT {
            self.corrections.remove(0);
        }
        true
    }

    pub fn export(&self, path: &Path) -> io::Result<()> {
        use io::Write;
        let temporary = path.with_extension("jsonl.tmp");
        let mut options = fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temporary)?;
        for (index, c) in self.corrections.iter().enumerate() {
            serde_json::to_writer(
                &mut file,
                &serde_json::json!({
                    "id": format!("local-feedback-{}", index + 1), "keys": c.keys, "text": c.text,
                    "context": c.context, "previous_first": c.previous_first, "selected_rank": c.selected_rank,
                }),
            )?;
            writeln!(file)?;
        }
        drop(file);
        fs::rename(temporary, path)
    }
}

fn valid_input(keys: &str, text: &str) -> bool {
    (5..=64).contains(&keys.len())
        && keys.bytes().all(|b| b.is_ascii_lowercase())
        && !text.is_empty()
        && text.chars().count() <= 64
}

pub fn legal_text(decoder: &Decoder, keys: &str, text: &str) -> bool {
    let Ok(edges) = decoder.code_graph_with_tail(keys) else {
        return false;
    };
    let mut reached = vec![BTreeSet::new(); keys.len() + 1];
    reached[0].insert(0);
    for position in 0..keys.len() {
        let offsets: Vec<_> = reached[position].iter().copied().collect();
        for edge in edges.iter().filter(|e| e.start == position) {
            for &offset in &offsets {
                if text
                    .get(offset..)
                    .is_some_and(|tail| tail.starts_with(&edge.text))
                {
                    reached[edge.end].insert(offset + edge.text.len());
                }
            }
        }
    }
    reached[keys.len()].contains(&text.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CodeTable, DecoderConfig, LanguageModel};
    #[test]
    fn blocked_writer_coalesces_snapshots_and_flush_waits_for_clear() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("feedback.json");
        let export = path.with_file_name("feedback-regression.jsonl");
        let (entered, entering) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let output = path.clone();
        let writer = std::sync::Arc::new(
            FeedbackWriter::start(move |feedback| {
                entered.send(feedback.corrections.len()).unwrap();
                released.recv().unwrap();
                feedback.save(&output)?;
                feedback.export(&output.with_file_name("feedback-regression.jsonl"))
            })
            .unwrap(),
        );
        let mut first = Feedback::default();
        first.record("initial", "abcdef", &["丙乙".into(), "甲乙".into()], 1);
        writer.save(&first).unwrap();
        assert_eq!(
            entering
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap(),
            1
        );
        for index in 0..1000 {
            let mut feedback = Feedback::default();
            feedback.record(
                &index.to_string(),
                "abcdef",
                &["丙乙".into(), "甲乙".into()],
                1,
            );
            writer.save(&feedback).unwrap();
        }
        writer.save(&Feedback::default()).unwrap();
        {
            let state = writer.shared.state.lock().unwrap();
            assert_eq!(state.submitted, 1002);
            assert!(state.pending.as_ref().unwrap().1.corrections.is_empty());
        }
        let flushing = writer.clone();
        let (done, completed) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            done.send(flushing.flush()).unwrap();
        });
        release.send(()).unwrap();
        assert_eq!(
            entering
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap(),
            0
        );
        assert!(completed.try_recv().is_err());
        release.send(()).unwrap();
        completed
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap()
            .unwrap();
        waiter.join().unwrap();
        drop(writer);
        assert!(Feedback::load(&path).unwrap().corrections.is_empty());
        assert_eq!(fs::read_to_string(export).unwrap(), "");
        assert!(entering.try_recv().is_err());
    }
    #[test]
    fn background_writer_does_not_wait_for_disk_and_flush_reports_errors() {
        let (entered, entering) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let writer = FeedbackWriter::start(move |_| {
            entered.send(()).unwrap();
            released.recv().unwrap();
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "test disk failure",
            ))
        })
        .unwrap();
        writer.save(&Feedback::default()).unwrap();
        entering
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        // Writer is blocked in I/O; another save must still return immediately.
        writer.save(&Feedback::default()).unwrap();
        release.send(()).unwrap();
        entering
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        release.send(()).unwrap();
        assert_eq!(
            writer.flush().unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }

    #[test]
    fn background_writer_preserves_save_clear_export_order_and_drains_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested/feedback.json");
        let export = path.with_file_name("feedback-regression.jsonl");
        let writer = FeedbackWriter::new(path.clone()).unwrap();
        let mut feedback = Feedback::default();
        feedback.record("今天", "abcdef", &["丙乙".into(), "甲乙".into()], 1);
        writer.save(&feedback).unwrap();
        feedback = Feedback::default();
        writer.save(&feedback).unwrap();
        writer.flush().unwrap();
        assert!(Feedback::load(&path).unwrap().corrections.is_empty());
        assert_eq!(fs::read_to_string(&export).unwrap(), "");
        feedback.record("明天", "abcdef", &["丙乙".into(), "甲乙".into()], 1);
        writer.save(&feedback).unwrap();
        drop(writer);
        assert_eq!(
            Feedback::load(&path).unwrap().corrections[0].context,
            "明天"
        );
        let row: serde_json::Value =
            serde_json::from_str(fs::read_to_string(export).unwrap().trim()).unwrap();
        assert_eq!(row["context"], "明天");
    }
    fn decoder() -> Decoder {
        Decoder::new(
            CodeTable::from_reader(io::Cursor::new("ab\t甲\nab\t丙\ncdef\t乙\n"), false).unwrap(),
            LanguageModel::default(),
            DecoderConfig::default(),
        )
        .unwrap()
    }
    #[test]
    fn old_correction_migrates_to_features_and_passive_acceptance_does_not_learn() {
        let mut feedback = Feedback::default();
        let candidates = vec!["丙乙".into(), "甲乙".into()];
        assert!(!feedback.record("", "abcdef", &candidates, 0));
        assert!(feedback.record("", "abcdef", &candidates, 1));
        let decoder = decoder();
        let lexicon = crate::lexicon::Lexicon::from_table(decoder.code_table());
        feedback.initialize_learning(&decoder, &lexicon);
        assert!(
            feedback.adjustment("不同前文", "甲乙", &lexicon)
                > feedback.adjustment("不同前文", "丙乙", &lexicon)
        );
        assert!(!legal_text(&decoder, "abcdef", "不存在"));
        assert!(!feedback.record("", "ab", &candidates, 1));
    }
    #[test]
    fn persistence_export_and_clear_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("feedback.json");
        let mut f = Feedback::load(&path).unwrap();
        f.record("今天", "abcdef", &["丙乙".into(), "甲乙".into()], 1);
        f.save(&path).unwrap();
        let mut loaded = Feedback::load(&path).unwrap();
        let export = dir.path().join("cases.jsonl");
        loaded.export(&export).unwrap();
        let row: serde_json::Value =
            serde_json::from_str(fs::read_to_string(export).unwrap().trim()).unwrap();
        assert_eq!(row["text"], "甲乙");
        assert_eq!(row["context"], "今天");
        let decoder = decoder();
        let lexicon = crate::lexicon::Lexicon::from_table(decoder.code_table());
        loaded.initialize_learning(&decoder, &lexicon);
        assert!(
            loaded.adjustment("昨天", "甲乙", &lexicon)
                > loaded.adjustment("昨天", "丙乙", &lexicon)
        );
        loaded.save(&path).unwrap();
        let restored = Feedback::load(&path).unwrap();
        assert_eq!(
            restored.adjustment("昨天", "甲乙", &lexicon),
            loaded.adjustment("昨天", "甲乙", &lexicon)
        );
        Feedback::default().save(&path).unwrap();
        assert!(Feedback::load(&path).unwrap().corrections.is_empty());
        fs::write(&path, "broken").unwrap();
        assert!(Feedback::load(&path).is_err());
    }

    #[test]
    fn illegal_old_feedback_does_not_train_features() {
        let mut feedback = Feedback::default();
        feedback.record("", "abcdef", &["丙乙".into(), "不存在".into()], 1);
        let decoder = decoder();
        let lexicon = crate::lexicon::Lexicon::from_table(decoder.code_table());
        feedback.initialize_learning(&decoder, &lexicon);
        assert_eq!(feedback.adjustment("", "不存在", &lexicon), 0.);
    }

    #[test]
    fn feedback_has_bounded_capacity_and_counts() {
        let mut feedback = Feedback::default();
        let candidates = vec!["丙乙".into(), "甲乙".into()];
        for index in 0usize..300 {
            let keys = format!(
                "abcde{}{}",
                char::from(b'a' + (index / 26) as u8),
                char::from(b'a' + (index % 26) as u8)
            );
            feedback.record("", &keys, &candidates, 1);
        }
        assert_eq!(feedback.corrections.len(), LIMIT);
        for _ in 0..100 {
            feedback.record("", "abcdef", &candidates, 1);
        }
        assert_eq!(feedback.corrections.last().unwrap().count, 32);
        assert_eq!(feedback.corrections.len(), LIMIT);
        assert!(!feedback.record("", "abcdef", &candidates, 99));
    }
}
