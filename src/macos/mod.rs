//! Rust InputMethodKit 宿主；所有 AppKit 操作限定在主线程。

mod controller;
mod panel;
mod registration;
mod smoke;

use clap::{CommandFactory, FromArgMatches, Parser, parser::ValueSource};
use mubi::{
    Decoder,
    engine::{Args, Mode, TinyBackend, asynchronous::Worker},
    feedback::{Feedback, FeedbackWriter},
    reverse_lookup::ReverseLookup,
};
use objc2::{AnyThread, ClassType, MainThreadMarker};
use objc2_app_kit::{NSApplication, NSWorkspace};
use objc2_foundation::{NSBundle, NSString, NSURL};
use objc2_input_method_kit::IMKServer;
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
    time::Duration,
};

pub const IDENTIFIER: &str = "org.mubi.inputmethod";
pub const CONNECTION: &str = "org.mubi.inputmethod_Connection";
pub type Error = Box<dyn std::error::Error>;

#[derive(Parser)]
#[command(about = "木笔 macOS 输入法宿主")]
struct Options {
    #[command(flatten)]
    engine: Args,
    /// 注册并启用当前 app 的输入源，不自动切换。
    #[arg(long)]
    register: bool,
    /// 临时切换至木笔，供系统接入验证。
    #[arg(long)]
    select: bool,
    /// 列出木笔输入源的注册、启用与当前选中状态。
    #[arg(long)]
    diagnose: bool,
    /// 验证结束后恢复 ABC 键盘布局。
    #[arg(long)]
    restore_abc: bool,
    /// 对原生控制器、真实模型和模拟文本客户端运行端到端检查。
    #[arg(long)]
    self_test: bool,
    /// 只验证资源和模型初始化，不注册输入源或创建输入会话。
    #[arg(long)]
    check_resources: bool,
    #[arg(long)]
    config: Option<PathBuf>,
    /// 将本地改选反馈导出为 benchmark 使用的 JSONL，不加载模型。
    #[arg(long)]
    export_feedback: Option<PathBuf>,
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
struct Settings {
    word_model: PathBuf,
    neural_weight: f64,
    table: PathBuf,
    pinyin_table: Option<PathBuf>,
    lm: Option<PathBuf>,
    tiny_model: PathBuf,
    ranker: Option<PathBuf>,
    mode: Mode,
    #[serde(deserialize_with = "deserialize_backend")]
    tiny_backend: TinyBackend,
    chinese_punctuation: bool,
    full_shape: bool,
    punctuation_paging: bool,
    digit_separators: String,
    local_learning: bool,
}

fn deserialize_backend<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<TinyBackend, D::Error> {
    let value = <String as serde::Deserialize>::deserialize(deserializer)?;
    match value.as_str() {
        "cpu" => Ok(TinyBackend::Cpu),
        "mlx" => {
            #[cfg(feature = "mlx")]
            {
                Ok(TinyBackend::Mlx)
            }
            #[cfg(not(feature = "mlx"))]
            {
                eprintln!("木笔：当前包未包含 MLX，改用 CPU 模型");
                Ok(TinyBackend::Cpu)
            }
        }
        _ => Err(serde::de::Error::custom("tiny_backend 只支持 cpu 或 mlx")),
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            word_model: "models/word-model.bin".into(),
            neural_weight: 0.35,
            table: "jidian/wubi86_jidian.dict.yaml".into(),
            pinyin_table: None,
            lm: None,
            tiny_model: "models/sentence-model.safetensors".into(),
            ranker: None,
            mode: Mode::TinySearch,
            tiny_backend: {
                #[cfg(all(feature = "mlx", target_arch = "aarch64"))]
                {
                    TinyBackend::Mlx
                }
                #[cfg(not(all(feature = "mlx", target_arch = "aarch64")))]
                {
                    TinyBackend::Cpu
                }
            },
            chinese_punctuation: true,
            full_shape: false,
            punctuation_paging: false,
            digit_separators: ".:".into(),
            local_learning: true,
        }
    }
}

pub struct Runtime {
    pub lexicon: mubi::lexicon::Lexicon,
    pub reverse_lookup: ReverseLookup,
    pub decoder: Decoder,
    pub worker: Option<Worker>,
    pub active: usize,
    pub chinese_punctuation: bool,
    pub full_shape: bool,
    pub punctuation_paging: bool,
    pub digit_separators: String,
    pub config_path: PathBuf,
    pub config_text: String,
    pub feedback: Option<Feedback>,
    pub feedback_path: Option<PathBuf>,
    pub feedback_writer: Option<FeedbackWriter>,
    pub observed_scores: Option<(String, String, std::collections::HashMap<String, f64>)>,
    pub local_learning: bool,
}

thread_local! {
    pub static RUNTIME: RefCell<Option<Runtime>> = const { RefCell::new(None) };
}

pub fn with_runtime<T>(f: impl FnOnce(&mut Runtime) -> T) -> T {
    RUNTIME.with(|cell| f(cell.borrow_mut().as_mut().expect("宿主已初始化")))
}

fn settings_path() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
        .join("Library/Application Support/Mubi/config.toml")
}

fn feedback_path() -> PathBuf {
    settings_path().with_file_name("feedback.json")
}

fn load_worker(args: &Args, strict: bool) -> Result<Option<Worker>, Error> {
    load_worker_with(args, strict, |args| Worker::load(args, Duration::ZERO))
}

fn load_worker_with(
    args: &Args,
    strict: bool,
    mut load: impl FnMut(&Args) -> Result<Worker, Error>,
) -> Result<Option<Worker>, Error> {
    if args.mode == Mode::Fast {
        return Ok(None);
    }
    let result = load(args);
    #[cfg(feature = "mlx")]
    let result = if !strict && args.tiny_backend == TinyBackend::Mlx && result.is_err() {
        eprintln!(
            "木笔：GPU 初始化失败，尝试 CPU 模型：{}",
            result.as_ref().err().unwrap()
        );
        let mut cpu = args.clone();
        cpu.tiny_backend = TinyBackend::Cpu;
        load(&cpu)
    } else {
        result
    };
    match result {
        Ok(worker) => Ok(Some(worker)),
        Err(error) if strict => Err(error),
        Err(error) => {
            eprintln!("木笔：模型初始化失败，降级为码表候选：{error}");
            Ok(None)
        }
    }
}

pub fn learn(context: &str, keys: &str, candidates: &[String], selected: usize) {
    // Passive acceptance and traditional short codes do not supply corrections.
    if selected == 0 || keys.len() <= 4 {
        return;
    }
    with_runtime(|runtime| {
        if !runtime.local_learning
            || !candidates
                .get(selected)
                .is_some_and(|text| mubi::feedback::legal_text(&runtime.decoder, keys, text))
        {
            return;
        }
        if let Some(feedback) = &mut runtime.feedback
            && feedback.record(context, keys, candidates, selected)
        {
            if mubi::feedback::legal_text(&runtime.decoder, keys, &candidates[0]) {
                let margin = runtime
                    .observed_scores
                    .as_ref()
                    .filter(|(c, k, _)| c == context && k == keys)
                    .and_then(|(_, _, scores)| {
                        Some(scores.get(&candidates[selected])? - scores.get(&candidates[0])?)
                    })
                    .unwrap_or(0.);
                feedback.learn_features(
                    context,
                    &candidates[selected],
                    &candidates[0],
                    margin,
                    &runtime.lexicon,
                );
            }
            if let Some(writer) = &runtime.feedback_writer
                && let Err(error) = writer.save(feedback)
            {
                eprintln!("木笔：保存本地反馈失败：{error}");
            }
        }
    });
}

impl Runtime {
    pub fn personalize(
        &mut self,
        context: &str,
        keys: &str,
        candidates: &mut [mubi::llm_search::LlmCandidate],
    ) {
        if keys.len() <= 4 {
            return;
        }
        if self.local_learning
            && let Some(feedback) = &self.feedback
        {
            for candidate in candidates.iter_mut() {
                candidate.score += feedback.adjustment(context, &candidate.text, &self.lexicon);
            }
            mubi::llm_search::sort_long_candidates(candidates);
        }
    }

    fn update_choices(
        &mut self,
        state: &mut mubi::ime::Composition,
        keys: &str,
        candidates: &[mubi::llm_search::LlmCandidate],
        primary: &std::collections::HashMap<&str, f64>,
    ) -> bool {
        let choices =
            mubi::presentation::choices_by_score(keys, candidates, &self.lexicon, primary);
        if !state.update_choices(keys, choices) {
            return false;
        }
        if keys.len() > 4 {
            self.observed_scores = Some((
                state.context.clone(),
                keys.into(),
                candidates
                    .iter()
                    .map(|c| (c.text.clone(), c.score))
                    .collect(),
            ));
        }
        true
    }
}

pub fn open_feedback() {
    with_runtime(|runtime| {
        if let Some(path) = &runtime.feedback_path {
            if let Some(writer) = &runtime.feedback_writer
                && let Some(feedback) = &runtime.feedback
                && let Err(error) = writer.save(feedback).and_then(|_| writer.flush())
            {
                eprintln!("木笔：创建反馈文件失败：{error}");
                return;
            }
            NSWorkspace::sharedWorkspace().openURL(&NSURL::fileURLWithPath(&NSString::from_str(
                &path.to_string_lossy(),
            )));
        }
    });
}

pub fn clear_feedback() {
    with_runtime(|runtime| {
        let feedback = Feedback::default();
        if let Some(writer) = &runtime.feedback_writer
            && let Err(error) = writer.save(&feedback)
        {
            eprintln!("木笔：清空本地反馈失败：{error}");
            return;
        }
        runtime.feedback = Some(feedback);
        runtime.observed_scores = None;
    });
}

pub fn open_configuration() {
    let result: Result<(), Error> = with_runtime(|runtime| {
        if !runtime.config_path.exists() {
            std::fs::create_dir_all(runtime.config_path.parent().ok_or("配置路径缺少目录")?)?;
            std::fs::write(&runtime.config_path, &runtime.config_text)?;
        }
        let url =
            NSURL::fileURLWithPath(&NSString::from_str(&runtime.config_path.to_string_lossy()));
        NSWorkspace::sharedWorkspace().openURL(&url);
        Ok(())
    });
    if let Err(error) = result {
        eprintln!("木笔：打开配置失败：{error}");
    }
}

pub fn run() -> Result<(), Error> {
    let mtm = MainThreadMarker::new().ok_or("输入法必须运行在主线程")?;
    let matches = Options::command().get_matches();
    let mut options = Options::from_arg_matches(&matches)?;
    if let Some(path) = &options.export_feedback {
        return Ok(Feedback::load(&feedback_path())?.export(path)?);
    }
    if options.restore_abc {
        return registration::restore_abc();
    }
    if options.register || options.select || options.diagnose {
        return registration::run(options.register, options.select);
    }
    let bundle = NSBundle::mainBundle();
    let resource_dir = bundle
        .resourcePath()
        .map(|p| PathBuf::from(p.to_string()))
        .filter(|p| p.is_dir())
        .unwrap_or(std::env::current_dir()?);
    let config_path = options.config.clone().unwrap_or_else(settings_path);
    let settings: Settings = if config_path.exists() {
        toml::from_str(&std::fs::read_to_string(&config_path)?)?
    } else if options.config.is_some() {
        return Err(format!("配置文件不存在：{}", config_path.display()).into());
    } else {
        let bundled = resource_dir.join("config.toml");
        if bundled.exists() {
            toml::from_str(&std::fs::read_to_string(bundled)?)?
        } else {
            Settings::default()
        }
    };
    let base = if config_path.exists() {
        config_path.parent().unwrap_or(Path::new("."))
    } else {
        &resource_dir
    };
    let resolve = |p: PathBuf| base.join(p);
    if matches.value_source("table") == Some(ValueSource::DefaultValue) {
        options.engine.table = resolve(settings.table);
    }
    if matches.value_source("tiny_model") == Some(ValueSource::DefaultValue) {
        options.engine.tiny_model = resolve(settings.tiny_model);
    }
    if matches.value_source("word_model") == Some(ValueSource::DefaultValue) {
        options.engine.word_model = resolve(settings.word_model);
    }
    if matches.value_source("neural_weight") == Some(ValueSource::DefaultValue) {
        options.engine.neural_weight = settings.neural_weight;
    }
    if matches.value_source("lm").is_none() {
        options.engine.lm = settings.lm.map(resolve);
    }
    if matches.value_source("ranker").is_none() {
        options.engine.ranker = settings.ranker.map(resolve);
    }
    if matches.value_source("mode") == Some(ValueSource::DefaultValue) {
        options.engine.mode = settings.mode;
    }
    if matches.value_source("tiny_backend") == Some(ValueSource::DefaultValue) {
        options.engine.tiny_backend = settings.tiny_backend;
    }
    let cwd = std::env::current_dir()?;
    if options.engine.table.is_relative() {
        options.engine.table = cwd.join(&options.engine.table);
    }
    if options.engine.tiny_model.is_relative() {
        options.engine.tiny_model = cwd.join(&options.engine.tiny_model);
    }
    if options.engine.word_model.is_relative() {
        options.engine.word_model = cwd.join(&options.engine.word_model);
    }
    if let Some(lm) = &mut options.engine.lm
        && lm.is_relative()
    {
        *lm = cwd.join(&*lm);
    }
    if let Some(ranker) = &mut options.engine.ranker
        && ranker.is_relative()
    {
        *ranker = cwd.join(&*ranker);
    }
    let decoder = mubi::engine::preview_decoder(&options.engine)?;
    let pinyin_table = settings
        .pinyin_table
        .map(resolve)
        .unwrap_or_else(|| resource_dir.join("jidian/pinyin_simp.dict.yaml"));
    let reverse_lookup = ReverseLookup::new(
        decoder.code_table(),
        &mubi::CodeTable::from_pinyin_path(&pinyin_table)?,
    );
    if options.check_resources {
        let _session = mubi::engine::Session::load(&options.engine)?;
        return Ok(());
    }
    let config_text = toml::to_string_pretty(&Settings {
        word_model: options.engine.word_model.clone(),
        neural_weight: options.engine.neural_weight,
        table: options.engine.table.clone(),
        pinyin_table: Some(pinyin_table),
        lm: options.engine.lm.clone(),
        tiny_model: options.engine.tiny_model.clone(),
        ranker: options.engine.ranker.clone(),
        mode: options.engine.mode,
        tiny_backend: options.engine.tiny_backend,
        chinese_punctuation: settings.chinese_punctuation,
        full_shape: settings.full_shape,
        punctuation_paging: settings.punctuation_paging,
        digit_separators: settings.digit_separators.clone(),
        local_learning: settings.local_learning,
    })?;
    // 单个模型线程供全部文本会话复用；fast 模式也能独立工作。
    let worker = load_worker(&options.engine, options.self_test)?;
    let lexicon = mubi::lexicon::Lexicon::from_table(decoder.code_table());
    let feedback_writer = if options.self_test {
        None
    } else {
        Some(FeedbackWriter::new(feedback_path())?)
    };
    let mut feedback = if options.self_test {
        Some(Feedback::default())
    } else {
        match Feedback::load(&feedback_path()) {
            Ok(feedback) => Some(feedback),
            Err(error) => {
                eprintln!("木笔：本地反馈不可读取，暂停学习并保留原文件：{error}");
                None
            }
        }
    };
    if let Some(feedback) = &mut feedback {
        feedback.initialize_learning(&decoder, &lexicon);
    }
    RUNTIME.with(|cell| {
        *cell.borrow_mut() = Some(Runtime {
            lexicon,
            reverse_lookup,
            decoder,
            worker,
            active: 0,
            chinese_punctuation: settings.chinese_punctuation,
            full_shape: settings.full_shape,
            punctuation_paging: settings.punctuation_paging,
            digit_separators: settings.digit_separators,
            config_path,
            config_text,
            feedback,
            feedback_path: (!options.self_test).then(feedback_path),
            feedback_writer,
            observed_scores: None,
            local_learning: settings.local_learning,
        })
    });
    let app = NSApplication::sharedApplication(mtm);
    controller::MubiController::class();
    if options.self_test {
        return smoke::run(mtm);
    }
    let server = unsafe {
        IMKServer::initWithName_bundleIdentifier(
            IMKServer::alloc(),
            Some(&NSString::from_str(CONNECTION)),
            Some(&NSString::from_str(IDENTIFIER)),
        )
    }
    .ok_or("无法创建 IMKServer；请通过已安装的 Mubi.app 启动")?;
    app.run();
    drop(server);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "mlx")]
    #[test]
    fn gpu_failure_retries_cpu_but_strict_checks_do_not() {
        let directory = tempfile::tempdir().unwrap();
        let table = directory.path().join("table.tsv");
        std::fs::write(&table, "a\t我\n").unwrap();
        let mut options = Options::parse_from(["test"]);
        options.engine.table = table;
        options.engine.tiny_backend = TinyBackend::Mlx;
        let mut attempts = Vec::new();
        let worker = load_worker_with(&options.engine, false, |args| {
            attempts.push(args.tiny_backend);
            if args.tiny_backend == TinyBackend::Mlx {
                return Err("simulated GPU initialization failure".into());
            }
            assert_eq!(args.tiny_model, options.engine.tiny_model);
            let mut cpu = args.clone();
            // 隔离重试控制流，不依赖外部权重或真实 GPU。
            cpu.mode = Mode::Fast;
            Worker::load(&cpu, Duration::ZERO)
        })
        .unwrap();
        assert!(worker.is_some());
        assert_eq!(attempts, [TinyBackend::Mlx, TinyBackend::Cpu]);
        let mut attempts = Vec::new();
        assert!(
            load_worker_with(&options.engine, true, |args| {
                attempts.push(args.tiny_backend);
                Err("simulated GPU initialization failure".into())
            })
            .is_err()
        );
        assert_eq!(attempts, [TinyBackend::Mlx]);
        assert!(
            load_worker_with(&options.engine, false, |_| Err("both unavailable".into()))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn backend_configuration_survives_switching_to_cpu_package() {
        let settings: Settings = toml::from_str("tiny_backend = 'mlx'").unwrap();
        #[cfg(not(feature = "mlx"))]
        assert_eq!(settings.tiny_backend, TinyBackend::Cpu);
        #[cfg(feature = "mlx")]
        assert_eq!(settings.tiny_backend, TinyBackend::Mlx);
        assert!(toml::from_str::<Settings>("tiny_backend = 'typo'").is_err());
    }

    #[test]
    fn broken_model_keeps_short_code_input_and_strict_checks_fail() {
        let directory = tempfile::tempdir().unwrap();
        let table = directory.path().join("table.tsv");
        std::fs::write(&table, "a\t我\n").unwrap();
        let mut options = Options::parse_from(["test"]);
        options.engine.table = table;
        options.engine.tiny_model = directory.path().join("missing-model");
        options.engine.lm = None;
        options.engine.ranker = None;
        let decoder = mubi::engine::preview_decoder(&options.engine).unwrap();
        assert!(load_worker(&options.engine, false).unwrap().is_none());
        assert_eq!(
            mubi::engine::fast_candidates(&decoder, "a").unwrap()[0].text,
            "我"
        );
        assert!(load_worker(&options.engine, true).is_err());
    }
}
