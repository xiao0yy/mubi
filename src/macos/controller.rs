use super::{panel::CandidatePanel, with_runtime};
use mubi::ime::{Action, Composition, Key};
use objc2::{
    AnyThread, DefinedClass, MainThreadOnly, define_class, msg_send,
    rc::{Allocated, Retained},
    runtime::AnyObject,
    sel,
};
use objc2_app_kit::{
    NSButton, NSEvent, NSEventModifierFlags, NSEventType, NSMarkedClauseSegmentAttributeName,
    NSMenu, NSMenuItem, NSUnderlineStyleAttributeName,
};
use objc2_foundation::{
    NSAttributedString, NSDictionary, NSNumber, NSObjectProtocol, NSRange, NSString, NSTimer,
};
use objc2_input_method_kit::{IMKInputController, IMKServer};
use std::{
    cell::{Cell, RefCell},
    panic::{AssertUnwindSafe, catch_unwind},
    rc::Rc,
    time::Instant,
};

const NOT_FOUND: usize = isize::MAX as usize;
const REPLACE_SELECTION: NSRange = NSRange::new(NOT_FOUND, NOT_FOUND);

#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    fn IsSecureEventInputEnabled() -> bool;
}

pub struct State {
    composition: RefCell<Composition>,
    marked_keys: RefCell<String>,
    panel: RefCell<Option<Rc<CandidatePanel>>>,
    timer: RefCell<Option<Retained<NSTimer>>>,
    active: Cell<bool>,
    shift_pressed: Cell<Option<(u16, Instant)>>,
    test_client: Option<Retained<AnyObject>>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            composition: RefCell::new(Composition::new()),
            marked_keys: RefCell::new(String::new()),
            panel: RefCell::new(None),
            timer: RefCell::new(None),
            active: Cell::new(false),
            shift_pressed: Cell::new(None),
            test_client: None,
        }
    }
}

fn guarded<T>(f: impl FnOnce() -> T) -> Option<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(value) => Some(value),
        Err(_) => {
            eprintln!("木笔：输入会话异常，已拦截以避免跨越系统回调边界");
            None
        }
    }
}

fn debug(stage: &str) {
    if std::env::var_os("MUBI_DEBUG").is_some() {
        eprintln!("木笔 IMK：{stage}");
    }
}

fn slow_call(stage: &str, started: Instant) {
    let elapsed = started.elapsed();
    if elapsed.as_millis() >= 16 {
        // Only stage/timing, never keys, candidates or surrounding document text.
        eprintln!(
            "木笔输入延迟：{stage} {:.1} ms",
            elapsed.as_secs_f64() * 1000.
        );
    }
}

define_class!(
    // SAFETY: IMKInputController supports subclassing; callbacks and all ivars are main-thread only.
    #[unsafe(super(IMKInputController))]
    #[thread_kind = MainThreadOnly]
    #[name = "MubiInputController"]
    #[ivars = State]
    pub struct MubiController;

    impl MubiController {
        #[unsafe(method(recognizedEvents:))]
        fn recognized_events(&self, _sender: Option<&AnyObject>) -> usize {
            // KeyDown, FlagsChanged and LeftMouseDown; mouse clicks are handled below.
            (1 << 10) | (1 << 12) | (1 << 1)
        }
        #[unsafe(method_id(initWithServer:delegate:client:))]
        fn init(this: Allocated<Self>, server: Option<&IMKServer>, delegate: Option<&AnyObject>, client: Option<&AnyObject>) -> Option<Retained<Self>> {
            debug("新建会话");
            let this = this.set_ivars(State::default());
            // SAFETY: designated IMK initializer; ivars initialized before calling superclass.
            unsafe { msg_send![super(this), initWithServer: server, delegate: delegate, client: client] }
        }

        #[unsafe(method(handleEvent:client:))]
        fn event(&self, event: Option<&NSEvent>, client: Option<&AnyObject>) -> bool {
            guarded(|| match (event, client) {
                (Some(event), Some(client)) => self.dispatch(event, client),
                _ => false,
            }).unwrap_or(false)
        }

        #[unsafe(method(activateServer:))]
        fn activate(&self, _sender: Option<&AnyObject>) {
            guarded(|| self.begin());
        }

        #[unsafe(method(deactivateServer:))]
        fn deactivate(&self, _sender: Option<&AnyObject>) {
            guarded(|| {
                self.commit_raw();
                self.stop();
                self.ivars().composition.borrow_mut().reset_session();
                self.ivars().shift_pressed.set(None);
                self.ivars().active.set(false);
            });
        }

        #[unsafe(method(commitComposition:))]
        fn commit_composition(&self, _sender: Option<&AnyObject>) {
            guarded(|| {
                self.commit_raw();
                self.ivars().composition.borrow_mut().reset_session();
                self.stop();
            });
        }

        #[unsafe(method(inputControllerWillClose))]
        fn close(&self) {
            guarded(|| { self.stop(); self.ivars().active.set(false); });
        }

        #[unsafe(method(hidePalettes))]
        fn hide(&self) {
            guarded(|| {
                let panel = self.ivars().panel.borrow().clone();
                if let Some(panel) = panel { panel.hide(); }
            });
        }

        #[unsafe(method(pollModel:))]
        fn poll_model(&self, _timer: &NSTimer) {
            if guarded(|| self.poll()).is_none() {
                self.stop_timer();
            }
        }

        #[unsafe(method(chooseCandidate:))]
        fn choose_candidate(&self, sender: &NSButton) {
            guarded(|| {
                if let Some(client) = self.text_client() {
                    self.choose_index(sender.tag() as usize, &client);
                }
            });
        }

        #[unsafe(method(openFeedback:))]
        fn open_feedback(&self, _sender: Option<&AnyObject>) { guarded(super::open_feedback); }

        #[unsafe(method(clearFeedback:))]
        fn clear_feedback(&self, _sender: Option<&AnyObject>) { guarded(super::clear_feedback); }

        #[unsafe(method(toggleFeedback:))]
        fn toggle_feedback(&self, _sender: Option<&AnyObject>) {
            guarded(|| with_runtime(|runtime| runtime.local_learning = !runtime.local_learning));
        }

        #[unsafe(method(toggleEnglish:))]
        fn toggle_english(&self, _sender: Option<&AnyObject>) {
            guarded(|| if let Some(client) = self.text_client() {
                self.process(Key::ToggleEnglish, &client);
            });
        }

        #[unsafe(method(togglePunctuation:))]
        fn toggle_punctuation(&self, _sender: Option<&AnyObject>) {
            guarded(|| {
                let mut state = self.ivars().composition.borrow_mut();
                state.chinese_punctuation = !state.chinese_punctuation;
            });
        }

        #[unsafe(method(toggleFullShape:))]
        fn toggle_full_shape(&self, _sender: Option<&AnyObject>) {
            guarded(|| if let Some(client) = self.text_client() {
                self.process(Key::ToggleFullShape, &client);
            });
        }

        #[unsafe(method(openConfiguration:))]
        fn open_configuration(&self, _sender: Option<&AnyObject>) {
            guarded(super::open_configuration);
        }

        #[unsafe(method_id(menu))]
        fn menu(&self) -> Option<Retained<NSMenu>> {
            guarded(|| self.make_menu())
        }
    }

    unsafe impl NSObjectProtocol for MubiController {}
);

impl MubiController {
    fn identity(&self) -> usize {
        self as *const Self as usize
    }

    fn text_client(&self) -> Option<Retained<AnyObject>> {
        if let Some(client) = &self.ivars().test_client {
            return Some(client.clone());
        }
        // SAFETY: IMK owns this text input client and exposes it through client.
        unsafe { msg_send![self, client] }
    }

    pub fn begin(&self) {
        debug("激活会话");
        let identity = self.identity();
        with_runtime(|runtime| {
            if runtime.active != identity {
                if let Some(worker) = &mut runtime.worker {
                    worker.begin_sample();
                }
                runtime.active = identity;
            }
            self.ivars().composition.borrow_mut().chinese_punctuation = runtime.chinese_punctuation;
            let mut state = self.ivars().composition.borrow_mut();
            state.full_shape = runtime.full_shape;
            state.punctuation_paging = runtime.punctuation_paging;
            state.digit_separators.clone_from(&runtime.digit_separators);
        });
        // Create AppKit controls on activation, before the first typing event.
        if self.ivars().panel.borrow().is_none() {
            let panel = Rc::new(CandidatePanel::new(self, self.mtm()));
            self.ivars().panel.replace(Some(panel));
        }
        self.ivars().active.set(true);
    }

    fn dispatch(&self, event: &NSEvent, client: &AnyObject) -> bool {
        debug("收到事件");
        // Secure fields and login UI must receive unmodified keys, with no model work.
        if unsafe { IsSecureEventInputEnabled() } {
            self.ivars().composition.borrow_mut().clear();
            self.stop();
            return false;
        }
        if event.r#type() == NSEventType::LeftMouseDown {
            self.click_text(client);
            return false;
        }
        if !self.ivars().active.get() {
            self.begin();
        }
        let flags = event.modifierFlags();
        let code = event.keyCode();
        if event.r#type() == NSEventType::FlagsChanged {
            return self.process_modifiers(code, flags, client);
        }
        if event.r#type() != NSEventType::KeyDown {
            return false;
        }
        self.ivars().shift_pressed.set(None);
        if code == 47 && flags == NSEventModifierFlags::Control {
            return self.process(Key::TogglePunctuation, client);
        }
        if code == 49 && flags == NSEventModifierFlags::Shift {
            return self.process(Key::ToggleFullShape, client);
        }
        if code == 49 && flags.contains(NSEventModifierFlags::Control | NSEventModifierFlags::Shift)
        {
            return self.process(Key::ToggleEnglish, client);
        }
        if flags.intersects(
            NSEventModifierFlags::Command
                | NSEventModifierFlags::Control
                | NSEventModifierFlags::Option,
        ) {
            return self.process(Key::PassThrough, client);
        }
        let key = match code {
            51 => Key::Backspace,
            53 => Key::Escape,
            49 => Key::Space,
            36 | 76 => Key::Enter,
            126 => Key::Up,
            125 => Key::Down,
            123 | 116 => Key::PageUp,
            124 | 121 => Key::PageDown,
            48 => {
                if flags.contains(NSEventModifierFlags::Shift) {
                    Key::BackTab
                } else {
                    Key::Tab
                }
            }
            115 | 119 | 117 => Key::PassThrough,
            _ => match event.characters() {
                Some(text) if !text.is_empty() => {
                    if flags.contains(NSEventModifierFlags::NumericPad)
                        && text
                            .to_string()
                            .chars()
                            .all(|c| c.is_ascii_digit() || c == '.')
                    {
                        Key::KeypadText(text.to_string())
                    } else {
                        Key::Text(text.to_string())
                    }
                }
                _ => Key::PassThrough,
            },
        };
        self.process(key, client)
    }

    pub fn click_text(&self, client: &AnyObject) {
        if !self.ivars().composition.borrow().keys.is_empty() {
            let key = if self.ivars().composition.borrow().is_wubi()
                || self.ivars().composition.borrow().is_reverse_lookup()
            {
                Key::Space
            } else {
                Key::Enter
            };
            self.process(key, client);
        }
        self.ivars().composition.borrow_mut().reset_session();
        self.ivars().shift_pressed.set(None);
        self.stop();
    }

    pub fn process_modifiers(
        &self,
        code: u16,
        flags: NSEventModifierFlags,
        client: &AnyObject,
    ) -> bool {
        if code == 56 || code == 60 {
            if flags.contains(NSEventModifierFlags::Shift) {
                if !flags.intersects(
                    NSEventModifierFlags::Command
                        | NSEventModifierFlags::Control
                        | NSEventModifierFlags::Option,
                ) {
                    self.ivars().shift_pressed.set(Some((code, Instant::now())));
                }
            } else if self
                .ivars()
                .shift_pressed
                .take()
                .is_some_and(|(pressed, started)| {
                    pressed == code && started.elapsed().as_millis() <= 500
                })
            {
                return self.process(
                    if code == 56 {
                        Key::InlineEnglish
                    } else {
                        Key::CommitTextEnglish
                    },
                    client,
                );
            }
        } else {
            self.ivars().shift_pressed.set(None);
            if code == 57 {
                let english = flags.contains(NSEventModifierFlags::CapsLock);
                if self.ivars().composition.borrow().english != english {
                    return self.process(Key::ClearEnglish, client);
                }
                self.ivars().composition.borrow_mut().clear();
                self.display(client);
                self.stop();
                return true;
            }
        }
        false
    }

    pub fn process(&self, key: Key, client: &AnyObject) -> bool {
        let selected = {
            let state = self.ivars().composition.borrow();
            match &key {
                _ if !state.is_wubi() || state.english => None,
                Key::Space => Some(state.selected),
                Key::Text(text)
                    if text.len() == 1
                        && text.as_bytes()[0].is_ascii_digit()
                        && ('1'..='9').contains(&text.chars().next().unwrap()) =>
                {
                    Some(state.page_start() + (text.as_bytes()[0] - b'1') as usize)
                }
                _ => None,
            }
        };
        if let Some(index) = selected {
            self.learn_selection(index);
        }
        let old_keys = self.ivars().composition.borrow().keys.clone();
        let old_wubi = self.ivars().composition.borrow().is_wubi();
        let old_reverse = self.ivars().composition.borrow().is_reverse_lookup();
        let mut action = self.ivars().composition.borrow_mut().handle(key);
        let handled = action.handled;
        let new_keys = self.ivars().composition.borrow().keys.clone();
        let is_wubi = self.ivars().composition.borrow().is_wubi();
        let is_reverse = self.ivars().composition.borrow().is_reverse_lookup();
        let decoding = !new_keys.is_empty()
            && (new_keys != old_keys || is_wubi != old_wubi || is_reverse != old_reverse)
            && (is_wubi || is_reverse);
        if !is_wubi {
            self.stop_timer();
            with_runtime(|runtime| {
                if let Some(worker) = &mut runtime.worker {
                    worker.invalidate();
                }
            });
        }
        if decoding {
            // Decode before rendering so a keystroke never paints an empty intermediate list.
            action.changed = false;
        }
        self.apply(action, client);
        if decoding {
            self.decode(client);
        }
        handled
    }

    fn learn_selection(&self, selected: usize) {
        if selected == 0 {
            return;
        }
        let state = self.ivars().composition.borrow();
        if !state.is_wubi() || state.english {
            return;
        }
        if state
            .candidate_ends
            .get(selected)
            .is_some_and(|&end| end < state.keys.len())
        {
            return;
        }
        super::learn(&state.context, &state.keys, &state.candidates, selected);
    }

    fn choose_index(&self, index: usize, client: &AnyObject) {
        self.learn_selection(index);
        let mut action = self.ivars().composition.borrow_mut().choose(index);
        let remaining = !self.ivars().composition.borrow().keys.is_empty()
            && self.ivars().composition.borrow().is_wubi();
        if remaining {
            action.changed = false;
        }
        self.apply(action, client);
        if remaining {
            self.decode(client);
        }
    }

    fn apply(&self, action: Action, client: &AnyObject) {
        let committed = action.commit.is_some();
        if let Some(text) = action.commit {
            // insertText consumes marked text. Publish this before any client reentry;
            // sending setMarkedText("") afterwards adds another synchronous IMK round trip.
            self.ivars().marked_keys.borrow_mut().clear();
            let started = Instant::now();
            // SAFETY: IMKTextInput insertText:replacementRange: consumes current marked range.
            unsafe {
                let _: () = msg_send![client, insertText: &*NSString::from_str(&text), replacementRange: REPLACE_SELECTION];
            }
            slow_call("insertText", started);
            self.stop();
        }
        if action.changed {
            self.display(client);
        }
        if !committed && self.ivars().composition.borrow().keys.is_empty() {
            self.stop();
        }
    }

    fn decode(&self, client: &AnyObject) {
        let started = Instant::now();
        let keys = self.ivars().composition.borrow().keys.clone();
        let context = self.ivars().composition.borrow().context.clone();
        if self.ivars().composition.borrow().is_reverse_lookup() {
            let (candidates, codes) =
                with_runtime(|runtime| runtime.reverse_lookup.candidates(&keys));
            self.ivars()
                .composition
                .borrow_mut()
                .update_reverse_candidates(&keys, candidates, codes);
            self.display(client);
            return;
        }
        let result = with_runtime(|runtime| {
            let first = mubi::engine::fast_candidates(&runtime.decoder, &keys);
            match first {
                Ok(first) => {
                    let mut preview = first.clone();
                    runtime.personalize(&context, &keys, &mut preview);
                    let choices = mubi::presentation::choices(&keys, &preview, &runtime.lexicon);
                    let pending = keys.len() > 4 && runtime.worker.is_some();
                    if pending && let Some(worker) = &mut runtime.worker {
                        worker.submit(
                            &context,
                            &keys,
                            first,
                            started.elapsed().as_secs_f64() * 1000.,
                        );
                    } else if let Some(worker) = &mut runtime.worker {
                        worker.invalidate();
                    }
                    Some((choices, pending))
                }
                Err(error) => {
                    if let Some(worker) = &mut runtime.worker {
                        worker.invalidate();
                    }
                    eprintln!("木笔：快速解码失败：{error}");
                    None
                }
            }
        });
        if let Some((choices, pending)) = result {
            slow_call("候选查询", started);
            self.update_choices(&context, &keys, choices);
            self.display(client);
            if pending {
                self.start_timer();
            } else {
                self.stop_timer();
            }
        } else {
            self.display(client);
        }
    }

    fn update_choices(
        &self,
        _context: &str,
        keys: &str,
        choices: Vec<mubi::presentation::Choice>,
    ) -> bool {
        self.ivars()
            .composition
            .borrow_mut()
            .update_choices(keys, choices)
    }

    pub fn poll(&self) {
        let identity = self.identity();
        let completed = with_runtime(|runtime| {
            if runtime.active != identity {
                return None;
            }
            runtime.worker.as_ref().and_then(|worker| worker.poll())
        });
        if let Some(completed) = completed {
            match completed.result {
                Ok(mut row) => {
                    let context = self.ivars().composition.borrow().context.clone();
                    let choices = with_runtime(|runtime| {
                        runtime.personalize(&context, &completed.keys, &mut row.candidates);
                        let primary = row
                            .score_breakdown
                            .iter()
                            .map(|s| {
                                (
                                    s.text.as_str(),
                                    s.word
                                        + if runtime.local_learning {
                                            runtime.feedback.as_ref().map_or(0., |f| {
                                                f.adjustment(&context, &s.text, &runtime.lexicon)
                                            })
                                        } else {
                                            0.
                                        },
                                )
                            })
                            .collect();
                        mubi::presentation::choices_by_score(
                            &completed.keys,
                            &row.candidates,
                            &runtime.lexicon,
                            &primary,
                        )
                    });
                    let changed = self.update_choices(&context, &completed.keys, choices);
                    if changed && let Some(client) = self.text_client() {
                        self.display(&client);
                    }
                }
                Err(error) => eprintln!("木笔：模型解码失败，保留快速候选：{error}"),
            }
            self.stop_timer();
        }
    }

    fn display(&self, client: &AnyObject) {
        let keys = self.ivars().composition.borrow().keys.clone();
        let changed = *self.ivars().marked_keys.borrow() != keys;
        if changed {
            // Client calls can synchronously reenter this controller. Publish the cache first,
            // and never hold a RefCell borrow while calling a client or AppKit.
            self.ivars().marked_keys.replace(keys.clone());
            let underline = NSNumber::new_isize(1);
            let clause = NSNumber::new_isize(0);
            let started = Instant::now();
            // SAFETY: AppKit attribute keys have NSNumber values; IMK accepts attributed text.
            unsafe {
                let attributes = NSDictionary::<NSString, AnyObject>::from_slices(
                    &[
                        NSUnderlineStyleAttributeName,
                        NSMarkedClauseSegmentAttributeName,
                    ],
                    &[&*underline, &*clause],
                );
                let text = NSAttributedString::initWithString_attributes(
                    NSAttributedString::alloc(),
                    &NSString::from_str(&keys),
                    Some(&attributes),
                );
                let _: () = msg_send![client, setMarkedText: &*text, selectionRange: NSRange::new(keys.encode_utf16().count(), 0), replacementRange: REPLACE_SELECTION];
            }
            slow_call("setMarkedText", started);
            if self.ivars().composition.borrow().keys != keys {
                return;
            }
        }
        let state = self.ivars().composition.borrow().clone();
        let mtm = self.mtm();
        let mut panel = self.ivars().panel.borrow().clone();
        if panel.is_none() && !state.keys.is_empty() {
            panel = Some(Rc::new(CandidatePanel::new(self, mtm)));
            self.ivars().panel.replace(panel.clone());
        }
        if let Some(panel) = panel {
            let started = Instant::now();
            panel.show(&state, client, mtm);
            slow_call("候选窗更新", started);
        }
    }

    pub fn commit_raw(&self) {
        if self.ivars().composition.borrow().keys.is_empty() {
            return;
        }
        if let Some(client) = self.text_client() {
            self.process(Key::PassThrough, &client);
        }
    }

    fn start_timer(&self) {
        if self.ivars().timer.borrow().is_some() {
            return;
        }
        // SAFETY: pollModel: is implemented above. The timer is invalidated on commit/deactivation.
        let timer = unsafe {
            NSTimer::scheduledTimerWithTimeInterval_target_selector_userInfo_repeats(
                0.008,
                self,
                sel!(pollModel:),
                None,
                true,
            )
        };
        self.ivars().timer.replace(Some(timer));
    }

    fn stop_timer(&self) {
        if let Some(timer) = self.ivars().timer.borrow_mut().take() {
            timer.invalidate();
        }
    }

    fn stop(&self) {
        self.stop_timer();
        let identity = self.identity();
        with_runtime(|runtime| {
            if runtime.active == identity
                && let Some(worker) = &mut runtime.worker
            {
                worker.invalidate();
            }
        });
        let panel = self.ivars().panel.borrow().clone();
        if let Some(panel) = panel {
            panel.hide();
        }
    }

    fn make_menu(&self) -> Retained<NSMenu> {
        let mtm = self.mtm();
        let menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("木笔"));
        let state = self.ivars().composition.borrow();
        for (title, action) in [
            (
                if state.english {
                    "切换中文（Ctrl ⇧ Space）"
                } else {
                    "切换英文（Ctrl ⇧ Space）"
                },
                sel!(toggleEnglish:),
            ),
            (
                if state.chinese_punctuation {
                    "切换英文标点"
                } else {
                    "切换中文标点"
                },
                sel!(togglePunctuation:),
            ),
            (
                if state.full_shape {
                    "切换半角（⇧ Space）"
                } else {
                    "切换全角（⇧ Space）"
                },
                sel!(toggleFullShape:),
            ),
            ("编辑配置（重启生效）", sel!(openConfiguration:)),
            (
                if with_runtime(|r| r.local_learning) {
                    "暂停本次自动学习"
                } else {
                    "启用本次自动学习"
                },
                sel!(toggleFeedback:),
            ),
            ("查看本地改选反馈", sel!(openFeedback:)),
            ("清空本地学习记录", sel!(clearFeedback:)),
        ] {
            // SAFETY: actions accept a single optional sender and the controller owns the menu.
            let item = unsafe {
                NSMenuItem::initWithTitle_action_keyEquivalent(
                    NSMenuItem::alloc(mtm),
                    &NSString::from_str(title),
                    Some(action),
                    &NSString::from_str(""),
                )
            };
            unsafe {
                item.setTarget(Some(self));
            }
            menu.addItem(&item);
        }
        menu
    }

    pub fn candidate_texts(&self) -> Vec<String> {
        self.ivars().composition.borrow().candidates.clone()
    }

    pub fn model_pending(&self) -> bool {
        self.ivars().timer.borrow().is_some()
    }

    /// IMK's designated initializer only accepts its own distant proxy. The self-test
    /// injects a local client and exercises event/display/commit callbacks separately.
    pub fn test_new(mtm: objc2::MainThreadMarker, client: Retained<AnyObject>) -> Retained<Self> {
        let allocated = Self::alloc(mtm).set_ivars(State {
            test_client: Some(client),
            ..State::default()
        });
        unsafe { msg_send![super(allocated), init] }
    }
}
