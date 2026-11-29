//! 平台无关的输入会话。系统宿主只负责送入事件和应用返回的上屏操作。

pub const PAGE_SIZE: usize = 9;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Key {
    Text(String),
    KeypadText(String),
    Backspace,
    Escape,
    Space,
    /// Finish the complete input before the document moves its cursor.
    Confirm,
    Enter,
    Up,
    Down,
    PageUp,
    PageDown,
    ToggleEnglish,
    InlineEnglish,
    CommitTextEnglish,
    ClearEnglish,
    TogglePunctuation,
    ToggleFullShape,
    Tab,
    BackTab,
    /// 快捷键、光标移动等由应用处理，先结束未上屏编码。
    PassThrough,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Action {
    pub handled: bool,
    pub changed: bool,
    pub commit: Option<String>,
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
enum InputMode {
    #[default]
    Wubi,
    Ascii,
    DigitSeparator,
    Symbols,
    ReverseLookup,
}

#[derive(Default, Debug, Clone)]
pub struct Composition {
    pub keys: String,
    pub candidates: Vec<String>,
    pub candidate_codes: Vec<String>,
    /// Missing entries consume the complete key string (traditional candidates).
    pub candidate_ends: Vec<usize>,
    word_edits: Vec<Option<crate::presentation::WordEdit>>,
    pub selected: usize,
    pub english: bool,
    pub chinese_punctuation: bool,
    pub context: String,
    pub full_shape: bool,
    pub punctuation_paging: bool,
    pub digit_separators: String,
    mode: InputMode,
    ascii_backup: Option<String>,
    selection_locked: bool,
    double_quote_open: bool,
    single_quote_open: bool,
    last_was_digit: bool,
}

impl Composition {
    pub fn new() -> Self {
        Self {
            chinese_punctuation: true,
            digit_separators: ".:".into(),
            ..Self::default()
        }
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.candidate_codes.clear();
        self.candidate_ends.clear();
        self.candidates.clear();
        self.word_edits.clear();
        self.selected = 0;
        self.selection_locked = false;
        self.last_was_digit = false;
        self.mode = InputMode::Wubi;
        self.ascii_backup = None;
    }

    /// 只接受当前编码的结果；用户开始选词后固定候选顺序。
    pub fn update_candidates(&mut self, keys: &str, candidates: Vec<String>) -> bool {
        if !self.is_wubi() || keys != self.keys || self.keys.is_empty() || self.selection_locked {
            return false;
        }
        self.candidates = candidates;
        self.word_edits.clear();
        self.candidate_codes.clear();
        self.candidate_ends.clear();
        self.selected = 0;
        true
    }

    pub fn update_candidates_with_codes(
        &mut self,
        keys: &str,
        candidates: Vec<String>,
        codes: Vec<String>,
    ) -> bool {
        if !self.update_candidates(keys, candidates) {
            return false;
        }
        self.candidate_codes = codes;
        true
    }

    pub fn candidate_label(&self, index: usize) -> String {
        if let Some(edit) = self.word_edit(index) {
            let first = &self.candidates[0];
            let position = first[..edit.range.start].chars().count() + 1;
            return format!(
                "第{position}字起　{} → {}",
                self.output(&first[edit.range.clone()]),
                self.output(&edit.replacement)
            );
        }
        let text = self.output(&self.candidates[index]);
        if self
            .candidate_ends
            .get(index)
            .is_some_and(|&end| end < self.keys.len())
        {
            return format!("{text} 〔分段〕");
        }
        match self
            .candidate_codes
            .get(index)
            .filter(|code| !code.is_empty())
        {
            Some(code) => format!("{text}  {code}"),
            None => text,
        }
    }

    pub fn update_choices(
        &mut self,
        keys: &str,
        choices: Vec<crate::presentation::Choice>,
    ) -> bool {
        if choices.iter().any(|c| {
            c.consumed == 0 || c.consumed > keys.len() || !keys.is_char_boundary(c.consumed)
        }) {
            return false;
        }
        let ends = choices.iter().map(|c| c.consumed).collect();
        let codes = choices
            .iter()
            .map(|c| {
                c.completion
                    .as_deref()
                    .and_then(|code| code.strip_prefix(keys))
                    .unwrap_or("")
                    .to_owned()
            })
            .collect();
        let (candidates, edits) = choices.into_iter().map(|c| (c.text, c.edit)).unzip();
        if !self.update_candidates_with_codes(keys, candidates, codes) {
            return false;
        }
        self.candidate_ends = ends;
        self.word_edits = edits;
        true
    }

    pub fn word_edit(&self, index: usize) -> Option<&crate::presentation::WordEdit> {
        if !self.is_wubi() || index >= self.candidates.len() {
            return None;
        }
        self.word_edits
            .get(index)?
            .as_ref()
            .filter(|e| e.matches(&self.candidates[0], &self.candidates[index]))
    }

    pub fn update_reverse_candidates(
        &mut self,
        keys: &str,
        candidates: Vec<String>,
        codes: Vec<String>,
    ) -> bool {
        if !self.is_reverse_lookup() || keys != self.keys || self.selection_locked {
            return false;
        }
        self.candidates = candidates;
        self.candidate_codes = codes;
        self.candidate_ends.clear();
        self.selected = 0;
        true
    }

    pub fn page_start(&self) -> usize {
        self.selected / PAGE_SIZE * PAGE_SIZE
    }

    pub fn choose(&mut self, index: usize) -> Action {
        if let Some(edit) = self.word_edit(index) {
            return self.commit(edit.apply(&self.candidates[0]), true);
        }
        match self.candidates.get(index).cloned() {
            Some(text) => {
                let end = self
                    .candidate_ends
                    .get(index)
                    .copied()
                    .unwrap_or(self.keys.len());
                if self.is_wubi()
                    && end > 0
                    && end < self.keys.len()
                    && self.keys.is_char_boundary(end)
                {
                    let remaining = self.keys[end..].to_owned();
                    let action = self.commit(text, true);
                    self.keys = remaining;
                    action
                } else {
                    self.commit(text, true)
                }
            }
            None => Action {
                handled: !self.keys.is_empty(),
                ..Action::default()
            },
        }
    }

    fn commit(&mut self, text: String, handled: bool) -> Action {
        self.context.push_str(&text);
        self.context = self
            .context
            .chars()
            .rev()
            .take(64)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        self.clear();

        Action {
            handled,
            changed: true,
            commit: Some(self.output(&text)),
        }
    }

    fn preferred(&self) -> String {
        self.candidates
            // Punctuation and shortcut completion must not discard a partial suffix.
            .get(
                if self
                    .candidate_ends
                    .get(self.selected)
                    .is_some_and(|&end| end < self.keys.len())
                {
                    0
                } else {
                    self.selected
                },
            )
            .cloned()
            .unwrap_or_else(|| self.keys.clone())
    }

    pub fn is_wubi(&self) -> bool {
        self.mode == InputMode::Wubi
    }

    pub fn is_ascii(&self) -> bool {
        self.mode == InputMode::Ascii
    }

    pub fn is_reverse_lookup(&self) -> bool {
        self.mode == InputMode::ReverseLookup
    }

    pub fn reset_session(&mut self) {
        self.clear();
        self.context.clear();
        self.double_quote_open = false;
        self.single_quote_open = false;
    }

    fn output(&self, text: &str) -> String {
        if !self.full_shape || self.english {
            return text.into();
        }
        text.chars()
            .map(|c| match c {
                ' ' => '　',
                '!'..='~' => char::from_u32(c as u32 + 0xfee0).unwrap(),
                _ => c,
            })
            .collect()
    }

    fn commit_raw(&mut self, text: String, handled: bool) -> Action {
        let digit = text.ends_with(|c: char| c.is_ascii_digit());
        let action = self.commit(text, handled);
        self.last_was_digit = digit;
        action
    }

    fn changed() -> Action {
        Action {
            handled: true,
            changed: true,
            commit: None,
        }
    }

    fn symbols(text: &str) -> Option<&'static [&'static str]> {
        Some(match text {
            "/" => &["、", "/", "／", "÷"],
            "\\" => &["、", "\\", "＼"],
            "<" => &["《", "〈", "«", "‹"],
            ">" => &["》", "〉", "»", "›"],
            "[" => &["【", "「", "〔", "［"],
            "]" => &["】", "」", "〕", "］"],
            "{" => &["『", "〖", "｛"],
            "}" => &["』", "〗", "｝"],
            "$" => &["￥", "$", "€", "£", "¥", "¢"],
            "%" => &["%", "％", "°", "℃"],
            "|" => &["·", "|", "｜", "§"],
            "*" => &["*", "×", "※", "·"],
            "~" => &["~", "～"],
            _ => return None,
        })
    }

    fn punctuation(&mut self, text: &str) -> Option<&'static str> {
        if !self.chinese_punctuation {
            return None;
        }
        Some(match text {
            "," => "，",
            "." => "。",
            "?" => "？",
            "!" => "！",
            ":" => "：",
            ";" => "；",
            "(" => "（",
            ")" => "）",
            "^" => "……",
            "_" => "——",
            "\"" => {
                self.double_quote_open = !self.double_quote_open;
                if self.double_quote_open { "“" } else { "”" }
            }
            "'" => {
                self.single_quote_open = !self.single_quote_open;
                if self.single_quote_open { "‘" } else { "’" }
            }
            _ => return None,
        })
    }

    fn recognizes_ascii(&self, text: &str) -> bool {
        let initial = self
            .keys
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic);
        (text.len() == 1 && text.as_bytes()[0].is_ascii_uppercase())
            || (text == "@"
                && initial
                && self
                    .keys
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c)))
            || (text == "." && ["www", "ftp"].contains(&self.keys.as_str()))
            || (text == ":"
                && ["http", "https", "ftp", "mailto", "file"].contains(&self.keys.as_str()))
    }

    // Confirm an old fragment and process the new event without deleting committed text.
    fn finish_then(&mut self, text: String, key: Key) -> Action {
        let prefix = self.commit(text, true).commit.unwrap();
        let mut next = self.handle(key);
        next.commit = Some(prefix + next.commit.as_deref().unwrap_or(""));
        next.changed = true;
        next
    }

    pub fn handle(&mut self, key: Key) -> Action {
        if let Key::KeypadText(text) = key {
            if !self.english
                && !self.keys.is_empty()
                && (self.is_wubi() || self.is_reverse_lookup())
            {
                self.mode = InputMode::Ascii;
                self.candidates.clear();
                self.candidate_codes.clear();
                self.candidate_ends.clear();
            }
            return self.handle(Key::Text(text));
        }
        let after_digit = std::mem::take(&mut self.last_was_digit);
        match key {
            Key::Confirm if !self.keys.is_empty() => return self.commit(self.preferred(), true),
            Key::TogglePunctuation => {
                self.chinese_punctuation = !self.chinese_punctuation;
                return Self::changed();
            }
            Key::ToggleFullShape => {
                self.full_shape = !self.full_shape;
                return Self::changed();
            }
            Key::InlineEnglish if self.is_ascii() => {
                if self.ascii_backup.as_deref() == Some(self.keys.as_str()) {
                    self.mode = if self.keys.starts_with('z') {
                        InputMode::ReverseLookup
                    } else {
                        InputMode::Wubi
                    };
                    self.ascii_backup = None;
                    self.selected = 0;
                    self.selection_locked = false;
                    return Self::changed();
                }
                return self.commit_raw(self.keys.clone(), true);
            }
            Key::InlineEnglish if !self.keys.is_empty() => {
                self.ascii_backup = Some(self.keys.clone());
                self.mode = InputMode::Ascii;
                self.candidates.clear();
                self.candidate_codes.clear();
                self.candidate_ends.clear();
                return Self::changed();
            }
            Key::ToggleEnglish
            | Key::InlineEnglish
            | Key::CommitTextEnglish
            | Key::ClearEnglish => {
                let action = if self.keys.is_empty() || key == Key::ClearEnglish {
                    self.clear();
                    Self::changed()
                } else if key == Key::CommitTextEnglish {
                    self.commit(self.preferred(), true)
                } else {
                    self.commit_raw(self.keys.clone(), true)
                };
                self.english = !self.english;
                return action;
            }
            _ => {}
        }
        if self.english {
            self.context.clear();
            return Action::default();
        }
        if self.mode == InputMode::Ascii {
            return match key {
                Key::Text(text) => {
                    self.keys.push_str(&text);
                    Self::changed()
                }
                Key::Space => self.commit_raw(self.keys.clone() + " ", true),
                Key::Enter => self.commit_raw(self.keys.clone(), true),
                Key::Backspace => {
                    self.keys.pop();
                    if self.keys.is_empty() {
                        self.clear();
                    }
                    Self::changed()
                }
                Key::Escape => {
                    self.clear();
                    Self::changed()
                }
                Key::PassThrough
                | Key::Up
                | Key::Down
                | Key::PageUp
                | Key::PageDown
                | Key::Tab
                | Key::BackTab => {
                    let action = self.commit_raw(self.keys.clone(), false);
                    self.last_was_digit = false;
                    self.context.clear();
                    action
                }
                _ => Action::default(),
            };
        }
        if self.mode == InputMode::DigitSeparator {
            return match key {
                Key::Text(text) if text == self.keys => {
                    let punct = self.punctuation(&text).unwrap_or(&text).to_owned();
                    self.commit(punct, true)
                }
                Key::Text(text) if text.len() == 1 && text.as_bytes()[0].is_ascii_digit() => {
                    self.commit_raw(self.keys.clone() + &text, true)
                }
                Key::Space => self.commit_raw(self.keys.clone() + " ", true),
                Key::Enter => self.commit_raw(self.keys.clone(), true),
                Key::Backspace | Key::Escape => {
                    self.clear();
                    Self::changed()
                }
                _ => self.finish_then(self.keys.clone(), key),
            };
        }
        if self.mode == InputMode::Symbols {
            match &key {
                Key::Text(text) if *text == self.keys => {
                    self.selected = (self.selected + 1) % self.candidates.len();
                    return Self::changed();
                }
                Key::Text(text) if text.len() == 1 && text.as_bytes()[0].is_ascii_lowercase() => {
                    return self.finish_then(self.preferred(), key);
                }
                Key::Text(text)
                    if text.len() == 1 && !(b'1'..=b'9').contains(&text.as_bytes()[0]) =>
                {
                    return self.finish_then(self.preferred(), key);
                }
                _ => {}
            }
        }
        if self.is_reverse_lookup()
            && let Key::Text(text) = &key
            && (text == "'"
                || (self.keys.ends_with('\'') && text.bytes().all(|c| c.is_ascii_lowercase())))
        {
            if text == "'" && !self.keys.ends_with('\'') {
                self.keys.push('\'');
                self.candidates.clear();
                self.candidate_codes.clear();
                self.candidate_ends.clear();
                self.selected = 0;
                self.selection_locked = false;
            }
            return Self::changed();
        }
        if (self.is_wubi() || self.is_reverse_lookup())
            && let Key::Text(text) = &key
            && self.recognizes_ascii(text)
        {
            self.mode = InputMode::Ascii;
            self.keys.push_str(text);
            self.candidates.clear();
            self.candidate_codes.clear();
            self.candidate_ends.clear();
            return Self::changed();
        }
        let composing = !self.keys.is_empty();
        if self.punctuation_paging
            && composing
            && !self.candidates.is_empty()
            && let Key::Text(text) = &key
        {
            if [".", "="].contains(&text.as_str()) {
                return self.handle(Key::PageDown);
            }
            if text == "-" || (text == "," && self.page_start() > 0) {
                return self.handle(Key::PageUp);
            }
        }
        match key {
            Key::Text(text) if text.len() == 1 && text.as_bytes()[0].is_ascii_lowercase() => {
                if self.keys.is_empty() && text == "z" {
                    self.mode = InputMode::ReverseLookup;
                }
                self.keys.push_str(&text);
                self.candidates.clear();
                self.candidate_codes.clear();
                self.candidate_ends.clear();
                self.selected = 0;
                self.selection_locked = false;
                Self::changed()
            }
            Key::Backspace if composing => {
                if self.mode == InputMode::Symbols {
                    self.clear();
                } else {
                    self.keys.pop();
                    if self.keys.is_empty() {
                        self.clear();
                    }
                    self.candidates.clear();
                    self.candidate_codes.clear();
                    self.candidate_ends.clear();
                    self.selected = 0;
                    self.selection_locked = false;
                }
                Self::changed()
            }
            Key::Escape if composing => {
                self.clear();
                Self::changed()
            }
            Key::Space if composing && !self.candidates.is_empty() => self.choose(self.selected),
            Key::Space if composing => self.commit(self.preferred(), true),
            Key::Enter if composing && self.mode == InputMode::Symbols => {
                self.commit(self.preferred(), true)
            }
            Key::Enter if composing => self.commit_raw(self.keys.clone(), true),
            Key::Text(text)
                if composing && text.len() == 1 && (b'1'..=b'9').contains(&text.as_bytes()[0]) =>
            {
                self.choose(self.page_start() + (text.as_bytes()[0] - b'1') as usize)
            }
            Key::Up | Key::Down | Key::PageUp | Key::PageDown | Key::Tab | Key::BackTab
                if composing =>
            {
                if !self.candidates.is_empty() {
                    self.selected = match key {
                        Key::Up => self.selected.saturating_sub(1),
                        Key::Down => (self.selected + 1).min(self.candidates.len() - 1),
                        Key::Tab => (self.selected + 1) % self.candidates.len(),
                        Key::BackTab => {
                            (self.selected + self.candidates.len() - 1) % self.candidates.len()
                        }
                        Key::PageUp => self.selected.saturating_sub(PAGE_SIZE),
                        _ => (self.selected + PAGE_SIZE).min(self.candidates.len() - 1),
                    };
                    self.selection_locked = true;
                }
                Self::changed()
            }
            Key::Text(text) => {
                if self.chinese_punctuation
                    && !composing
                    && after_digit
                    && text.len() == 1
                    && self.digit_separators.contains(&text)
                {
                    self.mode = InputMode::DigitSeparator;
                    self.keys = text.clone();
                    self.candidates = vec![text];
                    return Self::changed();
                }
                if self.chinese_punctuation
                    && let Some(symbols) = Self::symbols(&text)
                {
                    let prefix = if composing {
                        self.commit(self.preferred(), true).commit
                    } else {
                        None
                    };
                    self.mode = InputMode::Symbols;
                    self.keys = text;
                    self.candidates = symbols.iter().map(|s| (*s).into()).collect();
                    return Action {
                        commit: prefix,
                        ..Self::changed()
                    };
                }
                if let Some(punct) = self.punctuation(&text) {
                    self.commit(
                        if composing {
                            self.preferred() + punct
                        } else {
                            punct.into()
                        },
                        true,
                    )
                } else if composing {
                    self.commit(self.preferred() + &text, true)
                } else if self.full_shape && text.is_ascii() {
                    self.commit_raw(text, true)
                } else {
                    self.context.clear();
                    self.last_was_digit = text.len() == 1 && text.as_bytes()[0].is_ascii_digit();
                    Action::default()
                }
            }
            Key::PassThrough if composing => {
                let action = self.commit_raw(self.keys.clone(), false);
                self.last_was_digit = false;
                self.context.clear();
                action
            }
            Key::Space if self.full_shape => self.commit(" ".into(), true),
            _ => {
                self.context.clear();
                Action::default()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inline_english_restores_candidates_after_navigation() {
        for keys in ["abc", "zni"] {
            let mut state = Composition::new();
            raw_input(&mut state, keys);
            let refresh = |state: &mut Composition| {
                let words = vec!["甲".into(), "乙".into()];
                if state.is_reverse_lookup() {
                    state.update_reverse_candidates(keys, words, vec![])
                } else {
                    state.update_candidates(keys, words)
                }
            };
            assert!(refresh(&mut state));
            state.handle(Key::Down);
            state.handle(Key::InlineEnglish);
            state.handle(Key::InlineEnglish);
            assert!(refresh(&mut state));
            assert_eq!(state.handle(Key::Space).commit.as_deref(), Some("甲"));
        }
    }

    #[test]
    fn idle_editing_and_cursor_keys_forget_the_old_context() {
        for key in [
            Key::Backspace,
            Key::Enter,
            Key::Up,
            Key::PageUp,
            Key::PageDown,
            Key::Tab,
        ] {
            let mut state = composing();
            state.handle(Key::Space);
            assert!(!state.context.is_empty());
            assert!(!state.handle(key).handled);
            assert!(state.context.is_empty());
        }
    }
    #[test]
    fn pinyin_reverse_mode_selects_characters_and_rejects_wubi_results() {
        let mut state = Composition::new();
        raw_input(&mut state, "zni");
        assert!(state.is_reverse_lookup());
        assert!(!state.update_candidates("zni", vec!["旧模型结果".into()]));
        assert!(state.update_reverse_candidates(
            "zni",
            vec!["你".into(), "泥".into()],
            vec!["wqiy".into(), "inx".into()]
        ));
        assert_eq!(state.candidate_label(0), "你  wqiy");
        state.handle(Key::Down);
        assert!(!state.update_reverse_candidates("zni", vec!["你".into()], vec![]));
        assert_eq!(state.handle(Key::Space).commit.as_deref(), Some("泥"));
        assert!(state.is_wubi());
        raw_input(&mut state, "zni");
        state.handle(Key::InlineEnglish);
        assert!(state.is_ascii());
        state.handle(Key::InlineEnglish);
        assert!(state.is_reverse_lookup());
        state.handle(Key::Text("'".into()));
        assert_eq!(state.keys, "zni'");
        state.handle(Key::Text("a".into()));
        assert_eq!(state.keys, "zni'");
        state.handle(Key::Backspace);
        assert_eq!(state.keys, "zni");
        state.update_reverse_candidates("zni", vec!["你".into()], vec!["wqiy".into()]);
        assert_eq!(
            state.handle(Key::Text("1".into())).commit.as_deref(),
            Some("你")
        );
        raw_input(&mut state, "z");
        state.handle(Key::Backspace);
        assert!(state.is_wubi());
        raw_input(&mut state, "zni");
        assert_eq!(state.handle(Key::Enter).commit.as_deref(), Some("zni"));
        raw_input(&mut state, "zni");
        state.handle(Key::Escape);
        assert!(state.keys.is_empty());
        assert!(state.is_wubi());
    }
    #[test]
    fn numbers_are_pending_and_repeated_separator_restores_chinese() {
        let mut state = Composition::new();
        for (separator, expected) in [(".", "。"), (":", "：")] {
            assert!(!state.handle(Key::Text("1".into())).handled);
            assert_eq!(state.handle(Key::Text(separator.into())).commit, None);
            assert_eq!(state.keys, separator);
            assert!(!state.is_wubi());
            assert_eq!(
                state.handle(Key::Text(separator.into())).commit.as_deref(),
                Some(expected)
            );
        }
        state.handle(Key::Text("3".into()));
        state.handle(Key::Text(".".into()));
        assert_eq!(
            state.handle(Key::Text("1".into())).commit.as_deref(),
            Some(".1")
        );
        assert!(!state.handle(Key::Text("4".into())).handled);
        state.handle(Key::Text(".".into()));
        assert_eq!(state.handle(Key::Space).commit.as_deref(), Some(". "));
        for key in [Key::Space, Key::Enter, Key::Backspace, Key::PassThrough] {
            state.handle(Key::Text("1".into()));
            state.handle(key);
            assert_eq!(
                state.handle(Key::Text(".".into())).commit.as_deref(),
                Some("。")
            );
        }
        for key in [Key::Backspace, Key::Escape] {
            state.handle(Key::Text("1".into()));
            state.handle(Key::Text(".".into()));
            assert_eq!(state.handle(key).commit, None);
            assert!(state.keys.is_empty());
        }
        state.handle(Key::Text("a".into()));
        state.update_candidates("a", vec!["版本1".into()]);
        state.handle(Key::Text("1".into()));
        assert_eq!(
            state.handle(Key::Text(".".into())).commit.as_deref(),
            Some("。")
        );
    }

    fn raw_input(state: &mut Composition, input: &str) -> String {
        let mut output = String::new();
        for c in input.chars() {
            let action = state.handle(Key::Text(c.to_string()));
            if let Some(text) = action.commit {
                output.push_str(&text);
            }
            if !action.handled {
                output.push(c);
            }
        }
        output
    }

    #[test]
    fn ascii_fragments_keep_original_input_and_bypass_model_results() {
        for text in [
            "www.example.com",
            "https://example.com/a?x=1",
            "user@example.com",
            "User123",
            "myApp",
            "file:/tmp/a",
            "ftp://host/a",
        ] {
            let mut state = Composition::new();
            assert!(raw_input(&mut state, text).is_empty());
            assert!(state.is_ascii(), "{text}");
            assert_eq!(state.keys, text);
            assert!(!state.update_candidates(text, vec!["旧模型结果".into()]));
            assert_eq!(state.handle(Key::Enter).commit.as_deref(), Some(text));
            assert!(state.is_wubi());
        }
        for text in ["3.14", "12:30", "1.2.3"] {
            let mut state = Composition::new();
            assert_eq!(raw_input(&mut state, text), text);
        }
        let mut state = Composition::new();
        raw_input(&mut state, "hello");
        assert!(state.is_wubi());
        state.handle(Key::InlineEnglish);
        assert!(state.is_ascii());
        state.handle(Key::InlineEnglish);
        assert!(state.is_wubi());
        assert_eq!(state.keys, "hello");
        state.handle(Key::InlineEnglish);
        state.handle(Key::Text("!".into()));
        assert_eq!(
            state.handle(Key::InlineEnglish).commit.as_deref(),
            Some("hello!")
        );
        raw_input(&mut state, "User");
        state.handle(Key::Backspace);
        assert_eq!(state.handle(Key::Space).commit.as_deref(), Some("Use "));
        raw_input(&mut state, "User");
        state.handle(Key::Escape);
        assert!(state.keys.is_empty());
        raw_input(&mut state, "User123");
        state.handle(Key::PassThrough);
        assert_eq!(
            state.handle(Key::Text(".".into())).commit.as_deref(),
            Some("。")
        );
        state.digit_separators = ".:,'".into();
        assert_eq!(raw_input(&mut state, "1,000"), "1,000");
        assert_eq!(raw_input(&mut state, "1'000"), "1'000");
    }

    #[test]
    fn symbols_pairs_modes_and_stateful_keys() {
        let mut state = Composition::new();
        state.handle(Key::Text("/".into()));
        assert_eq!(state.candidates, ["、", "/", "／", "÷"]);
        state.handle(Key::Text("/".into()));
        assert_eq!(state.handle(Key::Space).commit.as_deref(), Some("/"));
        state.handle(Key::Text("$".into()));
        assert_eq!(
            state.handle(Key::Text("3".into())).commit.as_deref(),
            Some("€")
        );
        for (key, expected) in [("^", "……"), ("_", "——"), ("\"", "“"), ("\"", "”")] {
            assert_eq!(
                state.handle(Key::Text(key.into())).commit.as_deref(),
                Some(expected)
            );
        }
        state.reset_session();
        assert_eq!(
            state.handle(Key::Text("\"".into())).commit.as_deref(),
            Some("“")
        );
        state.handle(Key::TogglePunctuation);
        assert!(!state.handle(Key::Text(".".into())).handled);
        state.handle(Key::TogglePunctuation);
        state.handle(Key::ToggleFullShape);
        assert_eq!(
            state.handle(Key::Text("1".into())).commit.as_deref(),
            Some("１")
        );
        state.handle(Key::Text(".".into()));
        assert_eq!(
            state.handle(Key::Text("2".into())).commit.as_deref(),
            Some("．２")
        );
        state.handle(Key::ToggleFullShape);
        let mut state = composing();
        state.handle(Key::Tab);
        assert_eq!(
            state.handle(Key::CommitTextEnglish).commit.as_deref(),
            Some("其它")
        );
        assert!(state.english);
        state.handle(Key::ClearEnglish);
        state.handle(Key::Text("q".into()));
        state.handle(Key::ClearEnglish);
        assert!(state.keys.is_empty());
        let mut state = composing();
        state.handle(Key::KeypadText("1".into()));
        assert!(state.is_ascii());
        assert_eq!(
            state.handle(Key::Enter).commit.as_deref(),
            Some("qimyagghxfjs1")
        );
        let mut state = composing();
        state.punctuation_paging = true;
        state.update_candidates("qimyagghxfjs", (0..20).map(|i| i.to_string()).collect());
        state.handle(Key::Text(".".into()));
        assert_eq!(state.selected, 9);
        state.handle(Key::Text("-".into()));
        assert_eq!(state.selected, 0);
        state.handle(Key::BackTab);
        assert_eq!(state.selected, 19);
    }
    #[test]
    fn completion_codes_are_display_only_and_clear_after_commit() {
        let mut state = Composition::new();
        state.handle(Key::Text("q".into()));
        state.update_candidates_with_codes(
            "q",
            vec!["我".into(), "金".into()],
            vec!["".into(), "qqq".into()],
        );
        assert_eq!(state.candidate_label(1), "金  qqq");
        assert_eq!(state.choose(1).commit.as_deref(), Some("金"));
        assert!(state.candidate_codes.is_empty());
    }

    fn composing() -> Composition {
        let mut state = Composition::new();
        for c in "qimyagghxfjs".chars() {
            assert!(state.handle(Key::Text(c.to_string())).handled);
        }
        state.update_candidates("qimyagghxfjs", vec!["我测试一下结果".into(), "其它".into()]);
        state
    }

    #[test]
    fn space_commits_and_retains_context() {
        let mut state = composing();
        assert_eq!(
            state.handle(Key::Space).commit.as_deref(),
            Some("我测试一下结果")
        );
        assert!(state.keys.is_empty());
        assert_eq!(state.context, "我测试一下结果");
        assert!(!state.handle(Key::Space).handled);
    }

    #[test]
    fn stale_results_and_selection_drift_are_rejected() {
        let mut state = composing();
        assert!(!state.update_candidates("qimy", vec!["旧结果".into()]));
        state.handle(Key::Down);
        assert!(!state.update_candidates("qimyagghxfjs", vec!["新结果".into()]));
        assert_eq!(state.handle(Key::Space).commit.as_deref(), Some("其它"));
        assert!(!state.update_candidates("qimyagghxfjs", vec!["晚到".into()]));
    }

    #[test]
    fn paging_numbers_and_missing_candidate() {
        let mut state = composing();
        state.update_candidates("qimyagghxfjs", (0..20).map(|i| i.to_string()).collect());
        state.handle(Key::PageDown);
        assert_eq!(
            state.handle(Key::Text("2".into())).commit.as_deref(),
            Some("10")
        );
        let mut state = composing();
        assert!(state.handle(Key::Text("9".into())).handled);
        assert!(!state.keys.is_empty());
    }

    #[test]
    fn backspace_escape_enter_and_shortcuts() {
        let mut state = composing();
        state.handle(Key::Backspace);
        assert_eq!(state.keys, "qimyagghxfj");
        assert!(state.candidates.is_empty());
        assert_eq!(
            state.handle(Key::Enter).commit.as_deref(),
            Some("qimyagghxfj")
        );
        let mut state = composing();
        assert_eq!(state.handle(Key::Escape).commit, None);
        assert!(state.keys.is_empty());
        let mut state = composing();
        let action = state.handle(Key::PassThrough);
        assert!(!action.handled);
        assert_eq!(action.commit.as_deref(), Some("qimyagghxfjs"));
        assert!(state.context.is_empty());
    }

    #[test]
    fn english_punctuation_and_raw_fallback() {
        let mut state = composing();
        assert_eq!(
            state.handle(Key::Text(",".into())).commit.as_deref(),
            Some("我测试一下结果，")
        );
        state.handle(Key::ToggleEnglish);
        assert!(!state.handle(Key::Text("q".into())).handled);
        state.handle(Key::ToggleEnglish);
        state.handle(Key::Text("z".into()));
        assert_eq!(state.handle(Key::Space).commit.as_deref(), Some("z"));
        assert_eq!(
            state.handle(Key::Text("\"".into())).commit.as_deref(),
            Some("“")
        );
        assert_eq!(
            state.handle(Key::Text("\"".into())).commit.as_deref(),
            Some("”")
        );
    }

    #[test]
    fn partial_selection_keeps_suffix_context_and_rejects_old_results() {
        let mut state = Composition::new();
        raw_input(&mut state, "abcdef");
        let make_choices = || {
            vec![
                crate::presentation::Choice {
                    text: "查看文件".into(),
                    consumed: 6,
                    completion: None,
                    edit: None,
                },
                crate::presentation::Choice {
                    text: "查看".into(),
                    consumed: 2,
                    completion: None,
                    edit: None,
                },
            ]
        };
        assert!(state.update_choices("abcdef", make_choices()));
        assert_eq!(state.candidate_label(1), "查看 〔分段〕");
        let action = state.handle(Key::Text("2".into()));
        assert_eq!(action.commit.as_deref(), Some("查看"));
        assert_eq!(state.keys, "cdef");
        assert_eq!(state.context, "查看");
        assert!(!state.update_choices("abcdef", make_choices()));
        state.update_candidates("cdef", vec!["文件".into()]);
        assert_eq!(state.handle(Key::Space).commit.as_deref(), Some("文件"));
        assert!(state.keys.is_empty());
        assert_eq!(state.context, "查看文件");

        raw_input(&mut state, "abcdef");
        state.update_choices("abcdef", make_choices());
        state.handle(Key::Down);
        assert!(!state.update_choices("abcdef", make_choices()));
        let mut clicked = state.clone();
        assert_eq!(
            clicked.handle(Key::Confirm).commit.as_deref(),
            Some("查看文件")
        );
        assert!(clicked.keys.is_empty());
        assert_eq!(state.handle(Key::Space).commit.as_deref(), Some("查看"));
        assert_eq!(state.keys, "cdef");
        state.handle(Key::Escape);
        assert!(state.keys.is_empty());
    }
}
