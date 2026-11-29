//! 连续五笔实验命令行。

use std::{
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use clap::{Parser, Subcommand};
use mubi::{CodeTable, Decoder, DecoderConfig, LanguageModel, evaluate_file};

#[derive(Debug, Parser)]
#[command(version, about = "连续五笔基线解码器")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    #[cfg(feature = "tiny")]
    /// 校验纠错权重与当前码表、模型和搜索参数是否匹配。
    CheckRanker {
        #[command(flatten)]
        args: mubi::engine::Args,
        path: PathBuf,
    },
    #[cfg(feature = "tiny")]
    /// 从反馈训练通用排序权重；独立验证不改善则拒绝输出。
    Upgrade {
        #[command(flatten)]
        args: mubi::engine::Args,
        #[arg(long)]
        training: PathBuf,
        #[arg(long)]
        validation: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        report: PathBuf,
    },
    #[cfg(feature = "tiny")]
    /// 交互解码；--asynchronous --live 后台更新。
    #[command(alias = "experiment")]
    Run {
        #[command(flatten)]
        args: mubi::engine::Args,
        #[arg(long)]
        live: bool,
        #[arg(long)]
        asynchronous: bool,
        #[arg(long, default_value_t = 0)]
        debounce_ms: u64,
    },
    #[cfg(feature = "tiny")]
    /// 同步实验评测，记录候选召回与首显/最终耗时。
    #[command(alias = "experiment-eval")]
    Benchmark {
        #[command(flatten)]
        args: mubi::engine::Args,
        dataset: PathBuf,
        output: PathBuf,
        #[arg(long)]
        incremental: bool,
    },
    #[cfg(feature = "tiny")]
    /// 真实后台线程按键回放，最新任务覆盖旧任务。
    #[command(alias = "experiment-replay")]
    Replay {
        #[command(flatten)]
        args: mubi::engine::Args,
        dataset: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 50)]
        interval_ms: u64,
        #[arg(long, default_value_t = 0)]
        debounce_ms: u64,
    },
    /// 逐行读取键串并输出 JSON 候选或码表图，供本地模型交互使用。
    CandidateStream {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long, default_value_t = 256)]
        top_k: usize,
        #[arg(long, default_value_t = 1024)]
        beam_width: usize,
        /// 长输入输出完整码表图，交给模型搜索，不做 bigram 裁剪。
        #[arg(long)]
        graph: bool,
    },
    /// 从纯文本语料训练字符 bigram 模型。
    Train {
        /// UTF-8 语料，每个非空行视为一句。
        #[arg(long)]
        corpus: PathBuf,

        /// 输出的 JSON 模型。
        #[arg(long)]
        output: PathBuf,
    },

    /// 解码一段连续五笔键串。
    Decode {
        #[command(flatten)]
        model: ModelArgs,

        /// 连续的英文字母键串。
        keys: String,

        /// 覆盖配置中的候选数量。
        #[arg(long)]
        top_k: Option<usize>,

        /// 显示每条候选的切分与局部分数。
        #[arg(long)]
        trace: bool,
    },

    /// 进入逐行解码模式，方便手工试用。
    Interactive {
        #[command(flatten)]
        model: ModelArgs,

        /// 显示第一候选的切分。
        #[arg(long)]
        trace: bool,
    },

    /// 在 keys<TAB>text 测试集上输出基线指标。
    Eval {
        #[command(flatten)]
        model: ModelArgs,

        /// 测试集路径。
        #[arg(long)]
        dataset: PathBuf,

        /// 计算前多少条候选的命中率。
        #[arg(long, default_value_t = 10)]
        top_k: usize,
    },

    /// 导出 TSV 或 JSONL 测试集的候选，供外部模型重排。
    ExportCandidates {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 64)]
        top_k: usize,
        #[arg(long, default_value_t = 256)]
        beam_width: usize,
    },

    /// 写出一份带默认参数的配置。
    InitConfig {
        /// TOML 输出路径。
        #[arg(default_value = "mubi.toml")]
        output: PathBuf,
    },
}

#[derive(Clone, Debug, clap::Args)]
struct ModelArgs {
    /// 木笔 TSV 或 Rime *.dict.yaml 码表。
    #[arg(long)]
    table: PathBuf,

    /// `train` 生成的字符语言模型；省略时只按码表分数搜索。
    #[arg(long)]
    lm: Option<PathBuf>,

    /// 解码参数 TOML；省略时使用内置基线。
    #[arg(long)]
    config: Option<PathBuf>,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("错误：{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        #[cfg(feature = "tiny")]
        Command::CheckRanker { args, path } => {
            mubi::quality::Ranker::load_compatible(&path, &args)?;
        }
        #[cfg(feature = "tiny")]
        Command::Upgrade {
            args,
            training,
            validation,
            output,
            report,
        } => mubi::quality::upgrade(args, &training, &validation, &output, &report)?,
        #[cfg(feature = "tiny")]
        Command::Run {
            args,
            live,
            asynchronous,
            debounce_ms,
        } => mubi::engine::interactive(args, live, asynchronous, debounce_ms)?,
        #[cfg(feature = "tiny")]
        Command::Benchmark {
            args,
            dataset,
            output,
            incremental,
        } => mubi::engine::evaluate(args, &dataset, &output, incremental)?,
        #[cfg(feature = "tiny")]
        Command::Replay {
            args,
            dataset,
            output,
            interval_ms,
            debounce_ms,
        } => mubi::engine::asynchronous::replay(args, &dataset, &output, interval_ms, debounce_ms)?,
        Command::CandidateStream {
            model,
            top_k,
            beam_width,
            graph,
        } => {
            if top_k == 0 || beam_width < top_k {
                return Err("要求 beam-width >= top-k > 0".into());
            }
            let decoder = load_decoder(&model, Some(beam_width))?;
            let stdin = io::stdin();
            let mut stdout = io::stdout().lock();
            for line in stdin.lock().lines() {
                let line = line?;
                let keys = line.trim();
                let traditional = !keys.is_empty() && keys.len() <= 4;
                if graph && !traditional {
                    let response = match decoder.code_graph(keys) {
                        Ok(edges) => {
                            serde_json::json!({"traditional": false, "keys": keys.to_ascii_lowercase(), "edges": edges})
                        }
                        Err(error) => serde_json::json!({"error": error.to_string()}),
                    };
                    serde_json::to_writer(&mut stdout, &response)?;
                    writeln!(stdout)?;
                    stdout.flush()?;
                    continue;
                }
                let result = if traditional {
                    decoder.lookup_exact(keys)
                } else {
                    decoder.decode_top_k(keys, top_k)
                };
                let response = match result {
                    Ok(candidates) => {
                        serde_json::json!({"traditional": traditional, "candidates": candidates.iter().map(|c| {
                        serde_json::json!({"text": c.text, "baseline_score": c.score})
                    }).collect::<Vec<_>>()})
                    }
                    Err(error) => serde_json::json!({"error": error.to_string()}),
                };
                serde_json::to_writer(&mut stdout, &response)?;
                writeln!(stdout)?;
                stdout.flush()?;
            }
        }
        Command::Train { corpus, output } => {
            let model = LanguageModel::train_from_corpus(corpus)?;
            model.save(&output)?;
            println!(
                "已写入 {}：{} 字，{} 种字符",
                output.display(),
                model.total_characters(),
                model.vocabulary_size()
            );
        }
        Command::Decode {
            model,
            keys,
            top_k,
            trace,
        } => {
            let decoder = load_decoder(&model, None)?;
            let candidates = match top_k {
                Some(limit) => decoder.decode_top_k(&keys, limit)?,
                None => decoder.decode(&keys)?,
            };
            print_candidates(&candidates, trace);
        }
        Command::Interactive { model, trace } => {
            let decoder = load_decoder(&model, None)?;
            let (codes, entries) = decoder.table_size();
            println!("已加载 {codes} 种编码、{entries} 条映射。输入键串，`:q` 退出。");
            let stdin = io::stdin();
            loop {
                print!("mubi> ");
                io::stdout().flush()?;
                let mut line = String::new();
                if stdin.read_line(&mut line)? == 0 {
                    break;
                }
                let keys = line.trim();
                if keys == ":q" {
                    break;
                }
                match decoder.decode(keys) {
                    Ok(candidates) => print_candidates(&candidates, trace),
                    Err(error) => eprintln!("错误：{error}"),
                }
            }
        }
        Command::Eval {
            model,
            dataset,
            top_k,
        } => {
            let decoder = load_decoder(&model, None)?;
            let started = Instant::now();
            let report = evaluate_file(&decoder, dataset, top_k)?;
            let elapsed = started.elapsed();
            println!("样本数\t{}", report.samples);
            println!("Top-1 整句准确率\t{:.2}%", report.top1_accuracy() * 100.0);
            println!(
                "Top-{top_k} 整句命中率\t{:.2}%",
                report.topk_accuracy() * 100.0
            );
            println!(
                "字符错误率 CER\t{:.2}%",
                report.character_error_rate * 100.0
            );
            println!("平均倒数排名 MRR\t{:.4}", report.mean_reciprocal_rank);
            println!("解码总耗时\t{:.2} ms", elapsed.as_secs_f64() * 1_000.0);
            if report.samples > 0 {
                println!(
                    "平均每条\t{:.2} ms",
                    elapsed.as_secs_f64() * 1_000.0 / report.samples as f64
                );
            }
        }
        Command::InitConfig { output } => {
            DecoderConfig::default().write_to_path(&output)?;
            println!("已写入 {}", output.display());
        }
        Command::ExportCandidates {
            model,
            dataset,
            output,
            top_k,
            beam_width,
        } => {
            if top_k == 0 || beam_width < top_k {
                return Err("要求 beam-width >= top-k > 0".into());
            }
            let decoder = load_decoder(&model, Some(beam_width))?;
            export_candidates(&decoder, &dataset, &output, top_k)?;
        }
    }
    Ok(())
}

#[derive(serde::Deserialize, serde::Serialize)]
struct RerankSample {
    #[serde(default)]
    id: String,
    keys: String,
    #[serde(default)]
    context: String,
    text: String,
}

fn export_candidates(
    decoder: &Decoder,
    dataset: &Path,
    output: &Path,
    top_k: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let reader = BufReader::new(File::open(dataset)?);
    // Replace the target of an output symlink, even on the first export to that target.
    let mut output = output.to_owned();
    for _ in 0..40 {
        if !output.is_symlink() {
            break;
        }
        output = output.with_file_name(output.read_link()?);
    }
    if output.is_symlink() {
        return Err("候选输出的符号链接层数过多".into());
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temporary = match output.metadata() {
        Ok(metadata) => {
            if !metadata.is_file() || same_file::is_same_file(dataset, &output)? {
                return Err("候选输出必须是与测试集不同的普通文件".into());
            }
            let temporary = tempfile::NamedTempFile::new_in(parent)?;
            temporary
                .as_file()
                .set_permissions(metadata.permissions())?;
            temporary
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            tempfile::Builder::new().make_in(parent, |path| File::create_new(path))?
        }
        Err(error) => return Err(error.into()),
    };
    let mut writer = BufWriter::new(temporary.as_file());
    let jsonl = dataset
        .extension()
        .is_some_and(|extension| extension == "jsonl");
    for (index, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let mut sample: RerankSample = if jsonl {
            serde_json::from_str(&line)?
        } else {
            let (keys, text) = line.split_once('\t').ok_or_else(|| {
                format!("invalid dataset line {}: expected keys<TAB>text", index + 1)
            })?;
            RerankSample {
                id: String::new(),
                keys: keys.trim().to_owned(),
                context: String::new(),
                text: text.to_owned(),
            }
        };
        if sample.id.is_empty() {
            sample.id = format!("sample-{}", index + 1);
        }
        let started = Instant::now();
        let candidates = decoder.decode_top_k(&sample.keys, top_k)?;
        let decode_ms = started.elapsed().as_secs_f64() * 1000.0;
        let candidates: Vec<_> = candidates.iter().map(|candidate| {
            serde_json::json!({"text": candidate.text, "baseline_score": candidate.score})
        }).collect();
        let mut row = serde_json::to_value(sample)?;
        row["candidates"] = serde_json::json!(candidates);
        row["decode_ms"] = serde_json::json!(decode_ms);
        serde_json::to_writer(&mut writer, &row)?;
        writeln!(writer)?;
    }
    writer.flush()?;
    drop(writer);
    temporary.persist(output)?;
    Ok(())
}

fn load_decoder(
    arguments: &ModelArgs,
    beam_width: Option<usize>,
) -> Result<Decoder, Box<dyn std::error::Error>> {
    let table = CodeTable::from_path(&arguments.table)?;
    let language_model = match &arguments.lm {
        Some(path) => LanguageModel::load(path)?,
        None => LanguageModel::default(),
    };
    let mut config = match &arguments.config {
        Some(path) => DecoderConfig::from_path(path)?,
        None => DecoderConfig::default(),
    };
    if let Some(width) = beam_width {
        config.beam_width = width;
    }
    Ok(Decoder::new(table, language_model, config)?)
}

fn print_candidates(candidates: &[mubi::Candidate], trace: bool) {
    if candidates.is_empty() {
        println!("没有完整覆盖该键串的候选");
        return;
    }
    for (index, candidate) in candidates.iter().enumerate() {
        println!(
            "{:>2}. {}\t{:.4}",
            index + 1,
            candidate.text,
            candidate.score
        );
        if trace {
            let path = candidate
                .segments
                .iter()
                .map(|segment| format!("{}→{}({:+.3})", segment.code, segment.text, segment.score))
                .collect::<Vec<_>>()
                .join(" | ");
            println!("    {path}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_candidates_without_using_expected_text() {
        let directory = tempfile::tempdir().unwrap();
        let input = directory.path().join("samples.jsonl");
        let output = directory.path().join("candidates.jsonl");
        std::fs::write(
            &input,
            "{\"keys\":\"a\",\"context\":\"前文\",\"text\":\"不在码表的答案\"}\n",
        )
        .unwrap();
        let table = CodeTable::from_reader(io::Cursor::new("a\t甲\na\t乙\n"), false).unwrap();
        let decoder =
            Decoder::new(table, LanguageModel::default(), DecoderConfig::default()).unwrap();
        export_candidates(&decoder, &input, &output, 2).unwrap();
        let row: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(output).unwrap()).unwrap();
        assert_eq!(row["context"], "前文");
        assert_eq!(row["text"], "不在码表的答案");
        let expected = decoder.decode_top_k("a", 2).unwrap();
        assert_eq!(row["candidates"].as_array().unwrap().len(), expected.len());
        for (exported, original) in row["candidates"].as_array().unwrap().iter().zip(expected) {
            assert_eq!(exported["text"], original.text);
            assert_eq!(exported["baseline_score"], original.score);
        }
    }
}
