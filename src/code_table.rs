//! 五笔码表加载与索引。

use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self, BufRead, Cursor},
    path::{Path, PathBuf},
};

/// 一条编码到文字的映射。
#[derive(Clone, Debug, PartialEq)]
pub struct CodeEntry {
    /// 一至四位五笔编码。
    pub code: String,

    /// 编码输出；可以是单字，也可以是传统词组。
    pub text: String,

    /// 码表提供的可选频率。
    pub frequency: u64,

    /// 该编码下从零开始的候选名次。
    pub rank: usize,
}

/// 按编码建立索引的码表。
#[derive(Clone, Debug, Default)]
pub struct CodeTable {
    entries: HashMap<String, Vec<CodeEntry>>,
    sort_by_weight: bool,
    completions: HashMap<String, Vec<(String, usize)>>,
}

impl CodeTable {
    /// 自动读取木笔 TSV 或 Rime 字典。
    ///
    /// TSV 格式为 `编码<TAB>文字<TAB>可选频率`；Rime 格式为
    /// `文字<TAB>编码<TAB>可选频率`，文件头 `...` 之前的 YAML 会被忽略。
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, CodeTableError> {
        Self::load_path(path.as_ref(), false)
    }

    /// 拼音词典的编码可用空格或分音符分隔音节。
    pub fn from_pinyin_path(path: impl AsRef<Path>) -> Result<Self, CodeTableError> {
        Self::load_path(path.as_ref(), true)
    }

    fn load_path(path: &Path, pinyin: bool) -> Result<Self, CodeTableError> {
        let is_rime = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".dict.yaml") || name.ends_with(".dict.yml"));
        Self::read_table(Cursor::new(Self::source_from_path(path)?), is_rime, pinyin)
    }

    /// 合并 Rime 附加词库；排序仍由主字典声明，原始文件保持不变。
    pub(crate) fn source_from_path(path: &Path) -> Result<String, CodeTableError> {
        fn read(
            path: &Path,
            active: &mut Vec<PathBuf>,
            seen: &mut HashSet<PathBuf>,
        ) -> Result<String, CodeTableError> {
            let path = path.canonicalize()?;
            if active.contains(&path) {
                return Err(CodeTableError::Import(format!(
                    "循环引用：{}",
                    path.display()
                )));
            }
            if !seen.insert(path.clone()) {
                return Ok(String::new());
            }
            let mut source = fs::read_to_string(&path)?;
            if !path.to_string_lossy().ends_with(".dict.yaml")
                && !path.to_string_lossy().ends_with(".dict.yml")
            {
                return Ok(source);
            }
            let mut imports = Vec::new();
            let mut in_imports = false;
            for line in source.lines().take_while(|line| line.trim() != "...") {
                let value = line.split('#').next().unwrap_or("").trim();
                if value.is_empty() {
                    continue;
                }
                if value == "import_tables:" {
                    in_imports = true;
                } else if in_imports && value.starts_with("- ") {
                    let name = value[2..].trim().trim_matches(['\'', '"']);
                    if name.is_empty()
                        || !name
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                    {
                        return Err(CodeTableError::Import(format!("无效词库名：{name}")));
                    }
                    imports.push(path.parent().unwrap().join(format!("{name}.dict.yaml")));
                } else {
                    in_imports = false;
                }
            }
            active.push(path);
            for import in imports {
                let imported = read(&import, active, seen).map_err(|error| {
                    CodeTableError::Import(format!("{}：{error}", import.display()))
                })?;
                let body = imported
                    .split_once("\n...")
                    .map(|(_, body)| body)
                    .unwrap_or("");
                source.push('\n');
                source.push_str(body);
            }
            active.pop();
            Ok(source)
        }
        read(path, &mut Vec::new(), &mut HashSet::new())
    }

    /// 从一个可逐行读取的输入构造码表。
    pub fn from_reader(reader: impl BufRead, is_rime: bool) -> Result<Self, CodeTableError> {
        Self::read_table(reader, is_rime, false)
    }

    fn read_table(
        reader: impl BufRead,
        is_rime: bool,
        pinyin: bool,
    ) -> Result<Self, CodeTableError> {
        let mut raw = Vec::new();
        let mut rime_body = !is_rime;
        let mut sort_by_weight = false;

        for (line_number, line) in reader.lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if is_rime && !rime_body {
                if let Some(sort) = trimmed.strip_prefix("sort:") {
                    sort_by_weight = sort.split('#').next().unwrap_or("").trim() == "by_weight";
                }
                if trimmed == "..." {
                    rime_body = true;
                }
                continue;
            }

            let columns: Vec<_> = line.split('\t').collect();
            if columns.len() < 2 {
                return Err(CodeTableError::InvalidLine {
                    line: line_number + 1,
                    reason: "至少需要两列",
                });
            }
            let (code, text) = if is_rime {
                (columns[1].trim_ascii(), columns[0].trim_ascii())
            } else {
                (columns[0].trim_ascii(), columns[1].trim_ascii())
            };
            let letters = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphabetic());
            let valid = if pinyin {
                !code.is_empty()
                    && code
                        .split_ascii_whitespace()
                        .flat_map(|s| s.split('\''))
                        .all(letters)
            } else {
                letters(code)
            };
            if !valid || text.is_empty() {
                if is_rime {
                    continue;
                }
                return Err(CodeTableError::InvalidLine {
                    line: line_number + 1,
                    reason: "编码和文字不能为空，编码只能包含英文字母",
                });
            }
            let frequency = columns
                .get(2)
                .filter(|value| !value.trim().is_empty())
                .map(|value| value.trim().parse::<u64>())
                .transpose()
                .map_err(|_| CodeTableError::InvalidLine {
                    line: line_number + 1,
                    reason: "频率必须是非负整数",
                })?
                .unwrap_or(0);
            raw.push((code.to_ascii_lowercase(), text.to_owned(), frequency));
        }

        let mut entries: HashMap<String, Vec<CodeEntry>> = HashMap::new();
        for (code, text, frequency) in raw {
            let code_entries = entries.entry(code.clone()).or_default();
            let rank = code_entries.len();
            code_entries.push(CodeEntry {
                code,
                text,
                frequency,
                rank,
            });
        }
        if entries.is_empty() {
            return Err(CodeTableError::Empty);
        }
        // 提示只用于一至三码；加载时建立索引，逐键不扫描整张码表。
        let mut prefixes: HashMap<String, Vec<&CodeEntry>> = HashMap::new();
        for entry in entries
            .values()
            .flatten()
            .filter(|entry| entry.code.len() <= 4)
        {
            for length in 1..entry.code.len() {
                prefixes
                    .entry(entry.code[..length].to_owned())
                    .or_default()
                    .push(entry);
            }
        }
        let completions = prefixes
            .into_iter()
            .map(|(prefix, mut candidates)| {
                candidates.sort_by(|a, b| {
                    a.code
                        .len()
                        .cmp(&b.code.len())
                        .then(b.frequency.cmp(&a.frequency))
                        .then(a.code.cmp(&b.code))
                        .then(a.rank.cmp(&b.rank))
                });
                let mut seen = HashSet::new();
                candidates.retain(|entry| seen.insert(entry.text.as_str()));
                let candidates = candidates
                    .into_iter()
                    .map(|entry| (entry.code.clone(), entry.rank))
                    .collect();
                (prefix, candidates)
            })
            .collect();
        Ok(Self {
            entries,
            sort_by_weight,
            completions,
        })
    }

    /// 返回某段完整编码对应的候选。
    pub fn lookup(&self, code: &str) -> &[CodeEntry] {
        self.entries.get(code).map(Vec::as_slice).unwrap_or(&[])
    }

    /// 补码索引按全码长度排序；只取比已输入部分长一码的词条。
    pub(crate) fn one_key_completions(&self, prefix: &str) -> impl Iterator<Item = &CodeEntry> {
        let length = prefix.len() + 1;
        self.completions
            .get(prefix)
            .into_iter()
            .flatten()
            .take_while(move |(code, _)| code.len() == length)
            .map(|(code, rank)| &self.entries[code][*rank])
    }

    /// 精确短码候选遵循字典排序声明，去重后保留全部候选。
    pub fn lookup_ordered(&self, code: &str) -> Vec<&CodeEntry> {
        let mut candidates: Vec<_> = self.lookup(code).iter().collect();
        if self.sort_by_weight {
            candidates.sort_by_key(|entry| std::cmp::Reverse(entry.frequency));
        }
        let mut seen = HashSet::new();
        candidates.retain(|entry| seen.insert(entry.text.as_str()));
        candidates
    }

    /// 短码交互：精确简码在前，补码提示在后；四码仅精确匹配。
    pub fn lookup_wubi(&self, code: &str) -> Vec<&CodeEntry> {
        let mut candidates = self.lookup_ordered(code);
        let mut seen: HashSet<_> = candidates.iter().map(|entry| entry.text.as_str()).collect();
        if let Some(completions) = self.completions.get(code) {
            for (full_code, rank) in completions {
                let entry = &self.entries[full_code][*rank];
                if seen.insert(entry.text.as_str()) {
                    candidates.push(entry);
                }
            }
        }
        candidates
    }

    /// 编码种类数量。
    pub fn code_count(&self) -> usize {
        self.entries.len()
    }

    /// 编码映射总条数。
    pub fn entry_count(&self) -> usize {
        self.entries.values().map(Vec::len).sum()
    }

    /// 全部词条，用于核对语言模型的字符覆盖；不改变码表候选。
    pub fn entries(&self) -> impl Iterator<Item = &CodeEntry> {
        self.entries.values().flatten()
    }
}

/// 码表加载错误。
#[derive(Debug, thiserror::Error)]
pub enum CodeTableError {
    #[error("cannot import code table: {0}")]
    Import(String),
    #[error("cannot read code table: {0}")]
    Io(#[from] io::Error),

    #[error("invalid code table line {line}: {reason}")]
    InvalidLine { line: usize, reason: &'static str },

    #[error("code table is empty")]
    Empty,
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::CodeTable;

    #[test]
    fn imports_nested_tables_once_and_reports_missing_or_cyclic_imports() {
        let dir = tempfile::tempdir().unwrap();
        let main = dir.path().join("main.dict.yaml");
        let extra = dir.path().join("extra.dict.yaml");
        let nested = dir.path().join("nested.dict.yaml");
        std::fs::write(&main, "---\nsort: by_weight\nimport_tables:\n  - extra # comment\n  - nested\n...\n发\tv\t20\n").unwrap();
        std::fs::write(
            &extra,
            "---\nimport_tables:\n  - nested\n...\n附加词\tabcd\t\n白狐\t白狐\t5\n",
        )
        .unwrap();
        std::fs::write(&nested, "---\n...\n女\tv\t10\n").unwrap();
        let table = CodeTable::from_path(&main).unwrap();
        assert_eq!(table.entry_count(), 3);
        assert_eq!(table.lookup("abcd")[0].text, "附加词");
        assert_eq!(table.lookup_ordered("v")[0].text, "发");
        std::fs::write(&nested, "---\nimport_tables:\n  - main\n...\n女\tv\t10\n").unwrap();
        assert!(
            CodeTable::from_path(&main)
                .unwrap_err()
                .to_string()
                .contains("循环引用")
        );
        std::fs::remove_file(&nested).unwrap();
        assert!(
            CodeTable::from_path(&main)
                .unwrap_err()
                .to_string()
                .contains("nested.dict.yaml")
        );
    }

    #[test]
    fn short_candidates_respect_weights_and_keep_original_sort_when_requested() {
        for (sort, expected) in [
            ("by_weight", vec!["跳跃", "蹒跚"]),
            ("original", vec!["蹒跚", "跳跃"]),
        ] {
            let table = CodeTable::from_reader(
                Cursor::new(format!(
                    "---\nsort: {sort} # test\n...\n蹒跚\tkhkh\t0\n跳跃\tkhkh\t60\n跳跃\tkhkh\t10\n"
                )),
                true,
            )
            .unwrap();
            assert_eq!(
                table
                    .lookup_ordered("khkh")
                    .iter()
                    .map(|entry| entry.text.as_str())
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn completion_keeps_all_candidates_and_does_not_create_new_exact_codes() {
        let table = CodeTable::from_reader(
            Cursor::new("q\t我\nqqqq\t金\nqa\t钳\t2\nqb\t钳\t1\nqqqq\t金\n"),
            false,
        )
        .unwrap();
        assert_eq!(
            table
                .lookup_wubi("q")
                .iter()
                .map(|entry| entry.text.as_str())
                .collect::<Vec<_>>(),
            ["我", "钳", "金"]
        );
        assert!(table.lookup("qq").is_empty());
        assert_eq!(table.lookup_wubi("qqqq").len(), 1);
        let mut source = String::from("a\t简码\n");
        for n in 0..100 {
            source.push_str(&format!(
                "ab{}{}\t词{n}\n",
                char::from(b'a' + (n / 26) as u8),
                char::from(b'a' + (n % 26) as u8)
            ));
            source.push_str(&format!("bbbb\t同码词{n}\n"));
        }
        let table = CodeTable::from_reader(Cursor::new(source), false).unwrap();
        assert_eq!(table.lookup_wubi("a").len(), 101);
        assert_eq!(table.lookup_wubi("bbbb").len(), 100);
    }

    #[test]
    fn loads_native_tsv_and_preserves_rank() {
        let table =
            CodeTable::from_reader(Cursor::new("a\t甲\t10\na\t乙\t3\nbc\t丙\n"), false).unwrap();

        assert_eq!(table.code_count(), 2);
        assert_eq!(table.lookup("a")[1].rank, 1);
        assert_eq!(table.lookup("bc")[0].text, "丙");
    }

    #[test]
    fn skips_rime_yaml_header() {
        let source = "---\nname: test\n...\n甲\ta\t10\n乙\tbc\t2\n";
        let table = CodeTable::from_reader(Cursor::new(source), true).unwrap();

        assert_eq!(table.lookup("a")[0].text, "甲");
        assert_eq!(table.lookup("bc")[0].frequency, 2);
    }

    #[test]
    fn preserves_full_width_space_entry() {
        let source = "---\n...\n\u{3000}\tcokg\t10\t全角空格\n";
        let table = CodeTable::from_reader(Cursor::new(source), true).unwrap();

        assert_eq!(table.lookup("cokg")[0].text, "\u{3000}");
    }

    #[test]
    fn skips_rime_entry_with_missing_text() {
        let source = "---\n...\n\tcokg\t10\t全角空格\n甲\ta\t10\n";
        let table = CodeTable::from_reader(Cursor::new(source), true).unwrap();

        assert!(table.lookup("cokg").is_empty());
        assert_eq!(table.lookup("a")[0].text, "甲");
    }
}
