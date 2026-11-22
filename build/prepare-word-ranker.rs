//! Text-isolated correction training and domain/counterexample validation fixtures.
//! Derived upstream training rows retain tests/fixtures/LICENSE-GPL-3.0.
use mubi::CodeTable;
use std::{collections::HashMap, fs, io::Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: prepare-word-ranker training.jsonl validation.jsonl".into());
    }
    let table = CodeTable::from_path("third_party/rime-wubi86-jidian/wubi86_jidian.dict.yaml")?;
    let mut codes: HashMap<String, Vec<String>> = HashMap::new();
    for entry in table.entries().filter(|entry| entry.code.len() <= 4) {
        codes
            .entry(entry.text.clone())
            .or_default()
            .push(entry.code.clone());
    }
    for values in codes.values_mut() {
        values.sort_by(|a, b| a.len().cmp(&b.len()).then(a.cmp(b)));
        values.dedup();
    }
    let mut train = fs::File::create(&args[0])?;
    let mut validation = fs::File::create(&args[1])?;
    for line in fs::read_to_string("tests/fixtures/tiny-validation.jsonl")?.lines() {
        let row: serde_json::Value = serde_json::from_str(line)?;
        let id = row["id"].as_str().unwrap();
        let output = if id.starts_with("s-") && id[2..5].parse::<usize>()? <= 30 {
            &mut train
        } else {
            &mut validation
        };
        writeln!(output, "{line}")?;
    }
    train.write_all(fs::read("tests/fixtures/candidate-regressions.jsonl")?.as_slice())?;
    for (index, text) in [
        "请调整候选窗口的位置",
        "这个输入法的候选顺序不对",
        "候选列表里有很多无意义的词",
        "怎么修改输入法的候选位置",
        "候选窗口为什么没有显示",
        "请检查服务器监听的端口",
        "用命令查看进程占用的端口",
        "查看网络连接使用的端口",
        "这个端口已经被其它程序占用",
        "怎么查询数据库的连接端口",
        "请重新测试输入法的效果",
        "修改之后再测试一下结果",
        "这个命令返回了什么结果",
        "请查看当前的商品价格",
        "商品的库存数量还有多少",
        "这个商品已经没有库存了",
        "用命令查询商品的库存",
        "请检查当前商品的信息",
        "今天我们讨论商品的价格",
        "输入法更新以后需要重新启动",
        "我们明天早上去公司开会",
        "请问这个问题怎么解决",
        "这是一件很有意思的事情",
        "明天早上再检查服务器",
    ]
    .into_iter()
    .enumerate()
    {
        for mode in ["full", "mixed", "terms"] {
            let mut keys = String::new();
            let mut offset = 0;
            for (n, ch) in text.chars().enumerate() {
                if mode == "terms" {
                    break;
                }
                let choices = codes
                    .get(&ch.to_string())
                    .ok_or_else(|| format!("missing character {ch}"))?;
                let code = if mode == "full" {
                    choices.last().unwrap()
                } else {
                    &choices[n % choices.len()]
                };
                keys.push_str(code);
            }
            if mode == "terms" {
                while offset < text.len() {
                    let rest = &text[offset..];
                    let (word, code) = rest
                        .char_indices()
                        .map(|(i, ch)| &rest[..i + ch.len_utf8()])
                        .filter_map(|word| codes.get(word).map(|c| (word, c.last().unwrap())))
                        .max_by_key(|(word, _)| word.len())
                        .ok_or("missing phrase code")?;
                    keys.push_str(code);
                    offset += word.len();
                }
            }
            writeln!(
                validation,
                "{}",
                serde_json::json!({"id":format!("domain-{index:02}-{mode}"),"context":"","keys":keys,"text":text})
            )?;
        }
    }
    Ok(())
}
