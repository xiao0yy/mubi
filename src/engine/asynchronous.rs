//! 单槽最新任务；模型在自己的线程创建、预热和运行。

use super::*;
use std::{
    sync::{
        Condvar, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

struct Job {
    cancellation: Cancellation,
    generation: u64,
    epoch: u64,
    context: String,
    keys: String,
    first: Vec<LlmCandidate>,
    first_ms: f64,
    requested: Instant,
}

struct Mailbox {
    pending: Option<Job>,
    stopped: bool,
}

#[derive(Default)]
struct Counters {
    submitted: AtomicUsize,
    replaced: AtomicUsize,
    started: AtomicUsize,
    stale: AtomicUsize,
    cancelled: AtomicUsize,
}

pub struct Completed {
    pub generation: u64,
    pub keys: String,
    pub elapsed_ms: f64,
    pub result: Result<ResultRow, String>,
}

pub struct Worker {
    mailbox: Arc<(Mutex<Mailbox>, Condvar)>,
    generation: Arc<AtomicU64>,
    cancellation: Arc<AtomicU64>,
    last_input: Option<(String, String)>,
    counters: Arc<Counters>,
    results: mpsc::Receiver<Completed>,
    epoch: u64,
}

// 评分器在后台线程内创建，不跨线程搬运 MLX 编译闭包。
type Run = Box<dyn FnMut(&Job) -> Result<ResultRow, String>>;

impl Worker {
    pub fn load(args: &Args, debounce: Duration) -> Result<Self, Error> {
        let args = args.clone();
        Self::start(debounce, move || {
            let mut session = Session::load(&args).map_err(|e| e.to_string())?;
            let mut epoch = None;
            Ok(Box::new(move |job: &Job| {
                if epoch != Some(job.epoch) {
                    session.reset(&job.context).map_err(|e| e.to_string())?;
                    epoch = Some(job.epoch);
                }
                session.set_cancellation(job.cancellation.clone());
                if args.mode.is_rerank() {
                    // 首显只查 16 条；后台仍使用指定大小的完整候选池。
                    let mut row = session
                        .decode(&job.context, &job.keys)
                        .map_err(|e| e.to_string())?;
                    row.first = job.first.clone();
                    row.total_ms += job.first_ms;
                    row.first_ms = job.first_ms;
                    Ok(row)
                } else {
                    session
                        .finish(&job.context, &job.keys, job.first.clone(), job.first_ms)
                        .map_err(|e| e.to_string())
                }
            }))
        })
    }

    fn start(
        debounce: Duration,
        load: impl FnOnce() -> Result<Run, String> + Send + 'static,
    ) -> Result<Self, Error> {
        let mailbox = Arc::new((
            Mutex::new(Mailbox {
                pending: None,
                stopped: false,
            }),
            Condvar::new(),
        ));
        let generation = Arc::new(AtomicU64::new(0));
        let cancellation = Arc::new(AtomicU64::new(0));
        let counters = Arc::new(Counters::default());
        let (result_tx, results) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel();
        let shared = mailbox.clone();
        let current = generation.clone();
        let counts = counters.clone();
        thread::Builder::new()
            .name("mubi-model".into())
            .spawn(move || {
                let mut run = match load() {
                    Ok(run) => {
                        let _ = ready_tx.send(Ok(()));
                        run
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let (lock, wakeup) = &*shared;
                loop {
                    let mut box_ = lock.lock().unwrap();
                    while box_.pending.is_none() && !box_.stopped {
                        box_ = wakeup.wait(box_).unwrap();
                    }
                    if box_.stopped {
                        break;
                    }
                    // 新任务到来会唤醒并重新计算停顿时间。
                    while let Some(job) = &box_.pending {
                        let remaining = debounce.saturating_sub(job.requested.elapsed());
                        if remaining.is_zero() {
                            break;
                        }
                        box_ = wakeup.wait_timeout(box_, remaining).unwrap().0;
                        if box_.stopped {
                            return;
                        }
                    }
                    let Some(job) = box_.pending.take() else {
                        continue;
                    };
                    drop(box_);
                    if current.load(Ordering::SeqCst) != job.generation {
                        continue;
                    }
                    counts.started.fetch_add(1, Ordering::Relaxed);
                    let result = run(&job);
                    if result
                        .as_ref()
                        .err()
                        .is_some_and(|error| error == "搜索任务已取消")
                    {
                        counts.cancelled.fetch_add(1, Ordering::Relaxed);
                    }
                    if current.load(Ordering::SeqCst) != job.generation {
                        counts.stale.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let completed = Completed {
                        generation: job.generation,
                        keys: job.keys,
                        elapsed_ms: job.requested.elapsed().as_secs_f64() * 1000.0 + job.first_ms,
                        result,
                    };
                    if result_tx.send(completed).is_err() {
                        break;
                    }
                }
            })?;
        ready_rx.recv()?.map_err(|e| -> Error { e.into() })?;
        Ok(Self {
            mailbox,
            generation,
            cancellation,
            last_input: None,
            counters,
            results,
            epoch: 0,
        })
    }

    /// 短码、清空、上下文或样本切换也作废正在计算的任务。
    pub fn invalidate(&mut self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.cancellation.fetch_add(1, Ordering::SeqCst);
        self.last_input = None;
        let mut box_ = self.mailbox.0.lock().unwrap();
        if box_.pending.take().is_some() {
            self.counters.replaced.fetch_add(1, Ordering::Relaxed);
        }
        self.mailbox.1.notify_one();
    }

    pub fn begin_sample(&mut self) {
        self.invalidate();
        self.epoch += 1;
    }

    pub fn submit(
        &mut self,
        context: &str,
        keys: &str,
        first: Vec<LlmCandidate>,
        first_ms: f64,
    ) -> u64 {
        let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        // 连续追加时完成旧前缀可给新输入续算；删改、前文变化则立即中断。
        if !self
            .last_input
            .as_ref()
            .is_some_and(|(previous_context, previous_keys)| {
                previous_context == context && keys.starts_with(previous_keys)
            })
        {
            self.cancellation.fetch_add(1, Ordering::SeqCst);
        }
        self.last_input = Some((context.into(), keys.into()));
        let job = Job {
            cancellation: Cancellation::new(
                self.cancellation.clone(),
                self.cancellation.load(Ordering::SeqCst),
            ),
            generation,
            epoch: self.epoch,
            context: context.into(),
            keys: keys.into(),
            first,
            first_ms,
            requested: Instant::now(),
        };
        let mut box_ = self.mailbox.0.lock().unwrap();
        if box_.pending.replace(job).is_some() {
            self.counters.replaced.fetch_add(1, Ordering::Relaxed);
        }
        self.counters.submitted.fetch_add(1, Ordering::Relaxed);
        self.mailbox.1.notify_one();
        generation
    }

    pub fn poll(&self) -> Option<Completed> {
        let mut latest = None;
        while let Ok(result) = self.results.try_recv() {
            if result.generation == self.generation.load(Ordering::SeqCst) {
                latest = Some(result);
            }
        }
        latest
    }

    pub fn wait_current(&self) -> Result<Completed, Error> {
        let started = Instant::now();
        loop {
            match self.results.recv_timeout(Duration::from_millis(20)) {
                Ok(result) if result.generation == self.generation.load(Ordering::SeqCst) => {
                    return Ok(result);
                }
                Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(error) => return Err(error.into()),
            }
            if started.elapsed() > Duration::from_secs(30) {
                return Err("后台模型 30 秒内没有返回当前结果".into());
            }
        }
    }

    pub fn stats(&self) -> serde_json::Value {
        serde_json::json!({"submitted":self.counters.submitted.load(Ordering::Relaxed),
            "replaced":self.counters.replaced.load(Ordering::Relaxed),
            "started":self.counters.started.load(Ordering::Relaxed),
            "stale_completed":self.counters.stale.load(Ordering::Relaxed),
            "cancelled":self.counters.cancelled.load(Ordering::Relaxed)})
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.invalidate();
        self.mailbox.0.lock().unwrap().stopped = true;
        self.mailbox.1.notify_one();
    }
}

/// 真实线程回放；每个按键按固定节奏提交，不等待前一个模型完成。
pub fn replay(
    args: Args,
    dataset: &Path,
    output: &Path,
    interval_ms: u64,
    debounce_ms: u64,
) -> Result<(), Error> {
    let decoder = preview_decoder(&args)?;
    let mut worker = Worker::load(&args, Duration::from_millis(debounce_ms))?;
    let mut rows = Vec::new();
    let (mut first_times, mut final_times) = (Vec::new(), Vec::new());
    let (mut top1, mut first_top1) = (0, 0);
    for sample in samples(dataset)? {
        worker.begin_sample();
        let mut steps = Vec::new();
        let mut last_first = Vec::new();
        let mut latest = None;
        let mut submitted = Instant::now();
        for end in 1..=sample.keys.len() {
            let tick = Instant::now();
            let keys = &sample.keys[..end];
            let first = fast_candidates(&decoder, keys)?;
            let first_ms = tick.elapsed().as_secs_f64() * 1000.0;
            if keys.len() > 4 {
                worker.submit(&sample.context, keys, first.clone(), first_ms);
                submitted = tick;
            } else {
                worker.invalidate();
            }
            first_times.push(first_ms);
            steps.push(serde_json::json!({"keys":keys,"first_ms":first_ms}));
            last_first = first;
            latest = None;
            // 最后一键之后直接等待当前结果，中间按键保持输入节奏。
            if end < sample.keys.len() {
                thread::sleep(Duration::from_millis(interval_ms).saturating_sub(tick.elapsed()));
                latest = worker.poll();
            }
        }
        let (final_candidates, final_ms) = if sample.keys.len() > 4 {
            let result = match latest {
                Some(r) => r,
                None => worker.wait_current()?,
            };
            let elapsed = submitted.elapsed().as_secs_f64() * 1000.0;
            let row = result.result.map_err(|e| -> Error { e.into() })?;
            (row.candidates, elapsed)
        } else {
            (last_first.clone(), *first_times.last().unwrap())
        };
        first_top1 += usize::from(last_first.first().is_some_and(|c| c.text == sample.text));
        top1 += usize::from(
            final_candidates
                .first()
                .is_some_and(|c| c.text == sample.text),
        );
        final_times.push(final_ms);
        eprintln!(
            "{} → {} ({final_ms:.0} ms)",
            sample.id.as_deref().unwrap_or(&sample.keys),
            final_candidates
                .first()
                .map_or("无候选", |c| c.text.as_str())
        );
        rows.push(serde_json::json!({"id":sample.id,"keys":sample.keys,"text":sample.text,
            "first":last_first,"candidates":final_candidates,"last_key_to_final_ms":final_ms,"steps":steps}));
    }
    let summary = serde_json::json!({"args":args,"samples":rows.len(),"interval_ms":interval_ms,
        "debounce_ms":debounce_ms,"top1_correct":top1,"first_top1_correct":first_top1,
        "first_latency":latency(first_times),"last_key_to_final_latency":latency(final_times),"worker":worker.stats()});
    fs::write(
        output,
        serde_json::to_vec_pretty(&serde_json::json!({"summary":summary,"results":rows}))?,
    )?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn result() -> ResultRow {
        ResultRow {
            candidates: vec![],
            first: vec![],
            first_ms: 0.0,
            model_ms: 0.0,
            total_ms: 0.0,
            stats: SearchStats::default(),
            tiny_scored_characters: 0,
            tiny_oov_characters: 0,
            tiny_skipped_long: 0,
            score_breakdown: Vec::new(),
        }
    }
    #[test]
    fn latest_task_wins_and_running_result_is_discarded() {
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let mut worker = Worker::start(Duration::ZERO, move || {
            Ok(Box::new(move |job| {
                started_tx.send(job.keys.clone()).unwrap();
                release_rx.recv().unwrap();
                Ok(result())
            }))
        })
        .unwrap();
        worker.submit("", "aaaaa", vec![], 0.0);
        assert_eq!(started_rx.recv().unwrap(), "aaaaa");
        worker.submit("", "aaaaab", vec![], 0.0);
        let generation = worker.submit("", "aaaaabc", vec![], 0.0);
        release_tx.send(()).unwrap();
        assert_eq!(started_rx.recv().unwrap(), "aaaaabc");
        release_tx.send(()).unwrap();
        let done = worker.wait_current().unwrap();
        assert_eq!(done.generation, generation);
        assert_eq!(worker.stats()["started"], 2);
        assert_eq!(worker.stats()["stale_completed"], 1);
        assert_eq!(worker.stats()["replaced"], 1);
    }
    #[test]
    fn running_search_cancels_without_waiting_for_old_work_to_finish() {
        let (started_tx, started_rx) = mpsc::channel();
        let mut worker = Worker::start(Duration::ZERO, move || {
            Ok(Box::new(move |job| {
                if job.keys == "aaaaa" {
                    started_tx.send(()).unwrap();
                    loop {
                        job.cancellation.check().map_err(|e| e.to_string())?;
                        thread::yield_now();
                    }
                }
                Ok(result())
            }))
        })
        .unwrap();
        worker.submit("", "aaaaa", vec![], 0.0);
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        worker.submit("", "bbbbb", vec![], 0.0);
        assert_eq!(worker.wait_current().unwrap().keys, "bbbbb");
        assert_eq!(worker.stats()["stale_completed"], 1);
        assert_eq!(worker.stats()["cancelled"], 1);
    }

    #[test]
    #[ignore = "需要本机已校验的码表和小模型权重"]
    fn actual_tiny_backspace_cancels_model_search() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: Args,
        }
        let mut args = Cli::parse_from(["test"]).args;
        args.ranker = None;
        let decoder = preview_decoder(&args).unwrap();
        let mut worker = Worker::load(&args, Duration::ZERO).unwrap();
        let old = "qimyagghxfjsqimyagghxfjs";
        worker.submit("", old, fast_candidates(&decoder, old).unwrap(), 0.0);
        let started = Instant::now();
        while worker.stats()["started"] == 0 {
            assert!(started.elapsed() < Duration::from_secs(2));
            thread::yield_now();
        }
        let new = "qimya";
        worker.submit("", new, fast_candidates(&decoder, new).unwrap(), 0.0);
        let completed = worker.wait_current().unwrap();
        assert_eq!(completed.keys, new);
        assert!(!completed.result.unwrap().candidates.is_empty());
        assert_eq!(worker.stats()["cancelled"], 1);
    }

    #[test]
    fn clear_cancels_queued_and_completed_updates() {
        let (tx, rx) = mpsc::channel();
        let mut worker = Worker::start(Duration::ZERO, move || {
            Ok(Box::new(move |_| {
                tx.send(()).unwrap();
                Ok(result())
            }))
        })
        .unwrap();
        worker.submit("", "aaaaa", vec![], 0.0);
        rx.recv().unwrap();
        worker.invalidate();
        assert!(worker.poll().is_none());
        worker.submit("", "aaaaab", vec![], 0.0);
        assert_eq!(worker.wait_current().unwrap().keys, "aaaaab");
    }
}
