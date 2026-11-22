use super::asynchronous::Worker;
use super::*;
use crossterm::{
    cursor::MoveToColumn,
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{self, Clear, ClearType},
};
use std::{io::IsTerminal, time::Duration};

struct RawTerminal;
impl Drop for RawTerminal {
    fn drop(&mut self) {
        let _ = terminal::disable_raw_mode();
    }
}

fn preview(keys: &str, candidates: &[LlmCandidate], label: &str, ms: f64) -> Result<(), Error> {
    let mut stdout = io::stdout();
    execute!(stdout, MoveToColumn(0), Clear(ClearType::CurrentLine))?;
    let text = candidates
        .iter()
        .take(3)
        .map(|c| candidate_label(keys, c))
        .collect::<Vec<_>>()
        .join(" | ");
    write!(
        stdout,
        "{keys} → {}  {label} {ms:.1} ms",
        if text.is_empty() {
            "无完整候选"
        } else {
            &text
        }
    )?;
    stdout.flush()?;
    Ok(())
}

fn candidate_label(keys: &str, candidate: &LlmCandidate) -> String {
    match candidate
        .completion
        .as_deref()
        .and_then(|code| code.strip_prefix(keys))
    {
        Some(remaining) => format!("{}  {remaining}", candidate.text),
        None => candidate.text.clone(),
    }
}

pub fn interactive(
    args: Args,
    live: bool,
    asynchronous: bool,
    debounce_ms: u64,
) -> Result<(), Error> {
    if live && !io::stdin().is_terminal() {
        return Err("--live 需要交互终端".into());
    }
    eprintln!(
        "准备 {:?}{}……",
        args.mode,
        if asynchronous { " 异步" } else { "" }
    );
    let decoder = if asynchronous {
        preview_decoder(&args)?
    } else {
        fast_decoder(&args)?
    };
    let mut session = if asynchronous {
        None
    } else {
        Some(Session::load(&args)?)
    };
    let mut worker = if asynchronous {
        Some(Worker::load(&args, Duration::from_millis(debounce_ms))?)
    } else {
        None
    };
    let mut context = String::new();
    if live {
        println!(
            "逐键输入；回车清空，退格删除，Ctrl-C/D 退出。{:?}",
            args.mode
        );
        terminal::enable_raw_mode()?;
        let _raw = RawTerminal;
        let mut keys = String::new();
        loop {
            // 轮询输入与模型结果，绝不在 UI 线程等待模型。
            if event::poll(Duration::from_millis(10))? {
                let mut changed = false;
                loop {
                    if let Event::Key(key) = event::read()?
                        && key.kind != KeyEventKind::Release
                    {
                        match key.code {
                            KeyCode::Char('c' | 'd')
                                if key.modifiers.contains(KeyModifiers::CONTROL) =>
                            {
                                print!("\r\n");
                                io::stdout().flush()?;
                                return Ok(());
                            }
                            KeyCode::Enter => {
                                keys.clear();
                                changed = true;
                            }
                            KeyCode::Backspace => {
                                keys.pop();
                                changed = true;
                            }
                            KeyCode::Char(c)
                                if c.is_ascii_lowercase() && key.modifiers.is_empty() =>
                            {
                                keys.push(c);
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                    if !event::poll(Duration::ZERO)? {
                        break;
                    }
                }
                if changed {
                    if let Some(worker) = &mut worker {
                        worker.invalidate();
                    }
                    if keys.is_empty() {
                        preview("", &[], "待输入", 0.0)?;
                        continue;
                    }
                    if let Some(session) = &mut session {
                        let row = session.decode(&context, &keys)?;
                        preview(&keys, &row.candidates, "完成", row.total_ms)?;
                    } else {
                        let started = Instant::now();
                        let first = fast_candidates(&decoder, &keys)?;
                        let ms = started.elapsed().as_secs_f64() * 1000.0;
                        preview(
                            &keys,
                            &first,
                            if keys.len() <= 4 {
                                "传统五笔"
                            } else {
                                "初选"
                            },
                            ms,
                        )?;
                        if keys.len() > 4 {
                            worker.as_mut().unwrap().submit(&context, &keys, first, ms);
                        }
                    }
                }
            }
            if let Some(worker) = &worker
                && let Some(done) = worker.poll()
            {
                let row = done.result.map_err(|e| -> Error { e.into() })?;
                preview(&done.keys, &row.candidates, "精排完成", done.elapsed_ms)?;
            }
        }
    }
    println!("输入五笔键串；:context 前文，:q 退出。");
    for line in io::stdin().lock().lines() {
        let line = line?;
        let keys = line.trim();
        if keys == ":q" {
            break;
        }
        if keys == ":context" || keys.starts_with(":context ") {
            context = keys[8..].trim().into();
            if let Some(worker) = &mut worker {
                worker.begin_sample();
            }
            continue;
        }
        if keys.is_empty() {
            continue;
        }
        let row = if let Some(session) = &mut session {
            session.decode(&context, keys)?
        } else {
            let started = Instant::now();
            let first = fast_candidates(&decoder, keys)?;
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            println!(
                "初选 {:.1} ms：{}",
                ms,
                first
                    .iter()
                    .take(3)
                    .map(|c| candidate_label(keys, c))
                    .collect::<Vec<_>>()
                    .join(" | ")
            );
            if keys.len() > 4 {
                let worker = worker.as_mut().unwrap();
                worker.submit(&context, keys, first, ms);
                let done = worker.wait_current()?;
                let mut row = done.result.map_err(|e| -> Error { e.into() })?;
                row.total_ms = done.elapsed_ms;
                row
            } else {
                ResultRow {
                    candidates: first.clone(),
                    first,
                    first_ms: ms,
                    model_ms: 0.0,
                    total_ms: ms,
                    stats: SearchStats::default(),
                    tiny_scored_characters: 0,
                    tiny_oov_characters: 0,
                    tiny_skipped_long: 0,
                    score_breakdown: Vec::new(),
                }
            }
        };
        for (i, c) in row.candidates.iter().take(10).enumerate() {
            println!("{:2}. {} {:.3}", i + 1, candidate_label(keys, c), c.score);
        }
        println!(
            "初选 {:.1} ms，模型 {:.1} ms，总计 {:.1} ms",
            row.first_ms, row.model_ms, row.total_ms
        );
    }
    Ok(())
}
