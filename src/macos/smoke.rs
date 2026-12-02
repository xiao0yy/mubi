//! 真实 NSEvent、控制器、AppKit 候选窗与模型，客户端存储上屏内容。
use super::{Error, controller::MubiController, panel::CandidatePanel};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, rc::Retained};
use objc2_app_kit::{NSEvent, NSEventModifierFlags, NSEventType, NSUnderlineStyleAttributeName};
use objc2_foundation::{
    NSAttributedString, NSDate, NSNumber, NSObject, NSObjectProtocol, NSPoint, NSRange, NSRect,
    NSRunLoop, NSSize, NSString,
};
use std::{
    cell::{Cell, RefCell},
    ptr,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Text {
    marked: RefCell<String>,
    committed: RefCell<String>,
    invalid_caret: Cell<bool>,
    caret: Cell<Option<NSRect>>,
    marked_writes: Cell<usize>,
    marked_style_valid: Cell<bool>,
    reenter_controller: Cell<*const MubiController>,
    reentry_handled: Cell<bool>,
    secure_session: Cell<bool>,
}

define_class!(
    // SAFETY: main-thread NSObject subclass implementing the IMKTextInput methods under test.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "MubiTestTextClient"]
    #[ivars = Text]
    struct TestClient;
    impl TestClient {
        #[unsafe(method(setMarkedText:selectionRange:replacementRange:))]
        fn mark(&self, text: &NSAttributedString, selection: NSRange, _replacement: NSRange) {
            self.ivars().marked_writes.set(self.ivars().marked_writes.get() + 1);
            let underline = if text.length() > 0 {
                unsafe { text.attribute_atIndex_effectiveRange(NSUnderlineStyleAttributeName, 0, ptr::null_mut()) }
            } else {
                None
            };
            let valid = text.length() == 0 || underline.as_ref().and_then(|v| v.downcast_ref::<NSNumber>()).is_some_and(|v| v.as_isize() == 1);
            self.ivars().marked_style_valid.set(valid && selection == NSRange::new(text.length(), 0));
            self.ivars().marked.replace(text.string().to_string());
            let controller = self.ivars().reenter_controller.replace(ptr::null());
            if !controller.is_null() {
                // Test-only weak pointer; run() keeps the controller alive through this callback.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    unsafe { &*controller }.process(mubi::ime::Key::Escape, self)
                }));
                self.ivars().reentry_handled.set(matches!(result, Ok(true)));
            }
        }
        #[unsafe(method(insertText:replacementRange:))]
        fn insert(&self, text: &NSString, _replacement: NSRange) {
            self.ivars().committed.borrow_mut().push_str(&text.to_string());
            self.ivars().marked.borrow_mut().clear();
        }
        #[unsafe(method(attributesForCharacterIndex:lineHeightRectangle:))]
        fn attributes(&self, index: usize, rect: *mut NSRect) -> *mut objc2::runtime::AnyObject {
            if !rect.is_null() {
                let caret = if index == 0 && !self.ivars().invalid_caret.get() {
                    self.ivars().caret.get().unwrap_or_else(|| NSRect::new(NSPoint::new(300., 500.), NSSize::new(2., 20.)))
                } else {
                    NSRect::ZERO
                };
                unsafe { rect.write(caret); }
            }
            ptr::null_mut()
        }
        #[unsafe(method(selectedRange))]
        fn selection(&self) -> NSRange { NSRange::new(self.ivars().committed.borrow().encode_utf16().count(), 0) }
        #[unsafe(method(markedRange))]
        fn marked_range(&self) -> NSRange { NSRange::new(0, self.ivars().marked.borrow().len()) }
        #[unsafe(method(hasMarkedText))]
        fn has_marked(&self) -> bool { !self.ivars().marked.borrow().is_empty() }
        #[unsafe(method_id(bundleIdentifier))]
        fn bundle_id(&self) -> Retained<NSString> { NSString::from_str("org.mubi.testclient") }
    }
    unsafe impl NSObjectProtocol for TestClient {}
);

fn send(
    controller: &MubiController,
    client: &TestClient,
    text: &str,
    code: u16,
    flags: NSEventModifierFlags,
) -> Result<bool, Error> {
    let text = NSString::from_str(text);
    let event = NSEvent::keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode(
        NSEventType::KeyDown, NSPoint::ZERO, flags, 0., 0, None, &text, &text, false, code,
    ).ok_or("无法构造键盘事件")?;
    // A secure session rejects IMK events. Only this local client supplies test fixtures.
    if client.ivars().secure_session.get() {
        return Ok(controller.process_event(&event, client));
    }
    Ok(unsafe { msg_send![controller, handleEvent: &*event, client: client] })
}

pub fn run(mtm: MainThreadMarker) -> Result<(), Error> {
    let client: Retained<TestClient> = {
        let allocated = TestClient::alloc(mtm).set_ivars(Text::default());
        unsafe { msg_send![super(allocated), init] }
    };
    let controller = MubiController::test_new(mtm, client.clone().into_super().into_super());
    controller.begin();
    if super::controller::secure_input_enabled() {
        if send(&controller, &client, "j", 0, NSEventModifierFlags::empty())?
            || !controller.candidate_texts().is_empty()
            || controller.model_pending()
        {
            return Err("安全输入时 IMK 仍处理了测试事件".into());
        }
        client.ivars().secure_session.set(true);
        println!(
            "PASS Secure Event Input passthrough; exercising the controller with local synthetic events"
        );
    }
    // No sleeps or model polling: reproduce rapid single-character input on the controller.
    let mut key_ms = Vec::new();
    let mut commit_ms = Vec::new();
    client.ivars().committed.borrow_mut().clear();
    for _ in 0..10 {
        for (key, expected) in [("j", "是"), ("i", "不"), ("j", "是")] {
            let started = Instant::now();
            send(&controller, &client, key, 0, NSEventModifierFlags::empty())?;
            key_ms.push(started.elapsed().as_secs_f64() * 1000.);
            if controller.candidate_texts().first().map(String::as_str) != Some(expected) {
                return Err("快速单字输入首选不符".into());
            }
            let started = Instant::now();
            let writes = client.ivars().marked_writes.get();
            send(&controller, &client, " ", 49, NSEventModifierFlags::empty())?;
            commit_ms.push(started.elapsed().as_secs_f64() * 1000.);
            if client.ivars().marked_writes.get() != writes {
                return Err("上屏后重复发送空预编辑文本".into());
            }
        }
    }
    if client.ivars().committed.borrow().as_str() != "是不是".repeat(10) {
        return Err("快速单字输入丢字或上屏错误".into());
    }
    for (label, mut samples) in [("key", key_ms), ("space", commit_ms)] {
        samples.sort_by(f64::total_cmp);
        println!(
            "PERF rapid j-space-i-space-j-space {label}: p50={:.3}ms p95={:.3}ms max={:.3}ms",
            samples[15], samples[28], samples[29]
        );
    }
    for (keys, expected) in [
        ("qimyagghxfjs", "我测试一下结果"),
        ("vkjsqpsupgncetftc", "如果我这样写能行么"),
        ("gmfimyagghuqjsknx", "再测试一下效果呢"),
    ] {
        client.ivars().committed.borrow_mut().clear();
        for c in keys.chars() {
            let writes = client.ivars().marked_writes.get();
            if !send(
                &controller,
                &client,
                &c.to_string(),
                0,
                NSEventModifierFlags::empty(),
            )? {
                return Err("五笔字母未被接收".into());
            }
            if client.ivars().marked_writes.get() != writes + 1 {
                return Err("单次按键重复写入预编辑文本".into());
            }
            if !client.ivars().marked_style_valid.get() {
                return Err("预编辑下划线样式或末尾光标不正确".into());
            }
        }
        let writes = client.ivars().marked_writes.get();
        let started = Instant::now();
        while controller.candidate_texts().first().map(String::as_str) != Some(expected) {
            if started.elapsed() > Duration::from_secs(10) {
                return Err(format!("首选不符：{}", expected).into());
            }
            NSRunLoop::currentRunLoop().runUntilDate(&NSDate::dateWithTimeIntervalSinceNow(0.008));
            controller.poll();
        }
        if client.ivars().marked_writes.get() != writes {
            return Err("后台重排重复写入预编辑文本".into());
        }
        send(&controller, &client, " ", 49, NSEventModifierFlags::empty())?;
        if *client.ivars().committed.borrow() != expected
            || !client.ivars().marked.borrow().is_empty()
        {
            return Err("选词上屏或清空 markedText 失败".into());
        }
        println!("PASS native events → model → candidate → commit: {expected}");
        unsafe {
            let _: () = msg_send![&*controller, deactivateServer: &*client];
        }
        controller.begin();
    }
    for (keys, expected, first_page) in [
        ("etwftcwgwysjrhivuerumkk", "用什么命令查看当前的端口", false),
        ("ltsfjexedhtc", "图标是有缓存么", false),
        ("vkjsceryt", "如果能的话", true),
        ("ygegymgkwhtfpwkkrqyywulf", "请调整候选窗口的位置", true),
    ] {
        client.ivars().committed.borrow_mut().clear();
        for c in keys.chars() {
            send(
                &controller,
                &client,
                &c.to_string(),
                0,
                NSEventModifierFlags::empty(),
            )?;
        }
        wait_model(&controller)?;
        let position = controller
            .candidate_texts()
            .iter()
            .position(|text| text == expected)
            .ok_or_else(|| format!("候选窗缺少整句：{expected}"))?;
        if first_page && position >= mubi::ime::PAGE_SIZE {
            return Err(format!("首页缺少整句：{expected}").into());
        }
        for _ in 0..position / mubi::ime::PAGE_SIZE {
            send(&controller, &client, "", 124, NSEventModifierFlags::empty())?;
        }
        let number = position % mubi::ime::PAGE_SIZE + 1;
        send(
            &controller,
            &client,
            &number.to_string(),
            0,
            NSEventModifierFlags::empty(),
        )?;
        if client.ivars().committed.borrow().as_str() != expected {
            return Err(format!("候选未正确上屏：{expected}").into());
        }
        println!("PASS candidate {} → commit: {expected}", position + 1);
        unsafe {
            let _: () = msg_send![&*controller, deactivateServer: &*client];
        }
        controller.begin();
    }
    for selection in ["number", "mouse", "space", "document"] {
        client.ivars().committed.borrow_mut().clear();
        for c in "etwftcwgwysjrhivue".chars() {
            send(
                &controller,
                &client,
                &c.to_string(),
                0,
                NSEventModifierFlags::empty(),
            )?;
        }
        wait_model(&controller)?;
        let candidates = controller.candidate_texts();
        if candidates.first().map(String::as_str) != Some("用什么命令查看当前") {
            return Err(format!("截图案例首选不符：{candidates:?}").into());
        }
        let partial = candidates
            .iter()
            .position(|text| text == "用什么命令")
            .ok_or("缺少词组边界上的分段候选")?;
        let before = super::with_runtime(|runtime| serde_json::to_value(&runtime.feedback))?;
        match selection {
            "mouse" => {
                let button = unsafe {
                    objc2_app_kit::NSButton::buttonWithTitle_target_action(
                        &NSString::from_str(""),
                        None,
                        None,
                        mtm,
                    )
                };
                button.setTag(partial as isize);
                unsafe {
                    let _: () = msg_send![&*controller, chooseCandidate: &*button];
                }
            }
            "space" | "document" => {
                for _ in 0..partial {
                    send(&controller, &client, "", 125, NSEventModifierFlags::empty())?;
                }
                if selection == "document" {
                    controller.click_text(&client);
                } else {
                    send(&controller, &client, " ", 49, NSEventModifierFlags::empty())?;
                }
            }
            _ => {
                send(
                    &controller,
                    &client,
                    &(partial + 1).to_string(),
                    0,
                    NSEventModifierFlags::empty(),
                )?;
            }
        }
        if selection != "document" {
            if client.ivars().committed.borrow().as_str() != "用什么命令"
                || client.ivars().marked.borrow().as_str() != "sjrhivue"
            {
                return Err("分段选词未正确保留剩余编码".into());
            }
            wait_model(&controller)?;
            if controller.candidate_texts().first().map(String::as_str) != Some("查看当前") {
                return Err("分段后的前文或剩余编码解码不正确".into());
            }
            send(&controller, &client, " ", 49, NSEventModifierFlags::empty())?;
        }
        if client.ivars().committed.borrow().as_str() != "用什么命令查看当前"
            || !client.ivars().marked.borrow().is_empty()
        {
            return Err("分段上屏丢字或重复".into());
        }
        if before != super::with_runtime(|runtime| serde_json::to_value(&runtime.feedback))? {
            return Err("分段选词被错误学习为整句纠错".into());
        }
        println!(
            "PASS screenshot case → partial selection → suffix decode → commit, feedback isolation"
        );
        unsafe {
            let _: () = msg_send![&*controller, deactivateServer: &*client];
        }
        controller.begin();
    }
    send(&controller, &client, "q", 0, NSEventModifierFlags::empty())?;
    send(&controller, &client, "", 53, NSEventModifierFlags::empty())?;
    if !client.ivars().marked.borrow().is_empty() {
        return Err("Esc 未清空预编辑".into());
    }
    if send(&controller, &client, "c", 8, NSEventModifierFlags::Command)? {
        return Err("Command 快捷键被吞掉".into());
    }
    unsafe {
        let _: () = msg_send![&*controller, deactivateServer: &*client];
    }
    println!("PASS escape and shortcut passthrough");
    controller.begin();
    client.ivars().committed.borrow_mut().clear();
    if send(&controller, &client, "1", 18, NSEventModifierFlags::empty())? {
        return Err("普通数字不应被输入法吞掉".into());
    }
    // 模拟客户端接收透传数字；后续点号由输入法上屏。
    client.ivars().committed.borrow_mut().push('1');
    send(&controller, &client, ".", 47, NSEventModifierFlags::empty())?;
    send(&controller, &client, ".", 47, NSEventModifierFlags::empty())?;
    if *client.ivars().committed.borrow() != "1。" {
        return Err("数字后点号或普通中文句号不正确".into());
    }
    send(&controller, &client, "1", 18, NSEventModifierFlags::empty())?;
    unsafe {
        let _: () = msg_send![&*controller, deactivateServer: &*client];
    }
    controller.begin();
    client.ivars().committed.borrow_mut().clear();
    send(&controller, &client, ".", 47, NSEventModifierFlags::empty())?;
    if *client.ivars().committed.borrow() != "。" {
        return Err("数字标点状态跨会话残留".into());
    }
    println!("PASS digit → ASCII dot, ordinary Chinese period and session reset");
    unsafe {
        let _: () = msg_send![&*controller, deactivateServer: &*client];
    }
    controller.begin();
    let feedback_before =
        super::with_runtime(|runtime| serde_json::to_value(&runtime.feedback)).unwrap();
    for text in [
        "www.example.com",
        "https://example.com/a?x=1",
        "user@example.com",
        "User123",
    ] {
        client.ivars().committed.borrow_mut().clear();
        for c in text.chars() {
            if !send(
                &controller,
                &client,
                &c.to_string(),
                0,
                NSEventModifierFlags::empty(),
            )? {
                return Err(format!("ASCII 片段字符未被接收：{text}").into());
            }
        }
        if controller.model_pending()
            || *client.ivars().marked.borrow() != text
            || !controller.candidate_texts().is_empty()
        {
            return Err("ASCII 片段仍有模型任务、候选或预编辑丢失".into());
        }
        send(&controller, &client, "", 36, NSEventModifierFlags::empty())?;
        if *client.ivars().committed.borrow() != text {
            return Err("ASCII 片段未原样上屏".into());
        }
    }
    client.ivars().committed.borrow_mut().clear();
    send(&controller, &client, "$", 0, NSEventModifierFlags::empty())?;
    if controller.model_pending() {
        return Err("符号候选调用了模型".into());
    }
    send(&controller, &client, "3", 20, NSEventModifierFlags::empty())?;
    if *client.ivars().committed.borrow() != "€" {
        return Err("符号候选数字选词错误".into());
    }
    send(&controller, &client, "", 49, NSEventModifierFlags::Shift)?;
    send(&controller, &client, "1", 18, NSEventModifierFlags::empty())?;
    if *client.ivars().committed.borrow() != "€１" {
        return Err("全角快捷键未生效".into());
    }
    controller.click_text(&client);
    if *client.ivars().committed.borrow() != "€１" {
        return Err("全角模式空预编辑点击插入了空格".into());
    }
    send(&controller, &client, "", 49, NSEventModifierFlags::Shift)?;
    let feedback_after =
        super::with_runtime(|runtime| serde_json::to_value(&runtime.feedback)).unwrap();
    if feedback_before != feedback_after {
        return Err("ASCII 或符号操作污染了学习反馈".into());
    }
    println!("PASS ASCII fragments, symbol selection, full-shape shortcut and feedback isolation");
    client.ivars().committed.borrow_mut().clear();
    send(&controller, &client, "q", 0, NSEventModifierFlags::empty())?;
    controller.process_modifiers(56, NSEventModifierFlags::Shift, &client);
    controller.process_modifiers(56, NSEventModifierFlags::empty(), &client);
    if !controller.candidate_texts().is_empty() || *client.ivars().marked.borrow() != "q" {
        return Err("左 Shift 未进入临时英文".into());
    }
    controller.process_modifiers(56, NSEventModifierFlags::Shift, &client);
    controller.process_modifiers(56, NSEventModifierFlags::empty(), &client);
    if controller.candidate_texts().first().map(String::as_str) != Some("我") {
        return Err("未编辑临时英文不能恢复五笔候选".into());
    }
    controller.process_modifiers(60, NSEventModifierFlags::Shift, &client);
    controller.process_modifiers(60, NSEventModifierFlags::empty(), &client);
    if *client.ivars().committed.borrow() != "我"
        || send(&controller, &client, "x", 0, NSEventModifierFlags::empty())?
    {
        return Err("右 Shift 未提交候选并进入英文模式".into());
    }
    controller.process_modifiers(57, NSEventModifierFlags::empty(), &client);
    controller.process_modifiers(56, NSEventModifierFlags::Shift, &client);
    send(&controller, &client, "Q", 0, NSEventModifierFlags::Shift)?;
    controller.process_modifiers(56, NSEventModifierFlags::empty(), &client);
    send(&controller, &client, "", 36, NSEventModifierFlags::empty())?;
    if *client.ivars().committed.borrow() != "我Q" {
        return Err("Shift 加字母误触发中英文切换".into());
    }
    let mask: usize = unsafe { msg_send![&*controller, recognizedEvents: &*client] };
    if mask & ((1 << 10) | (1 << 12) | (1 << 1)) != (1 << 10) | (1 << 12) | (1 << 1) {
        return Err("未注册按键、修饰键和鼠标事件".into());
    }
    println!("PASS modifier transitions, inline restoration and Shift chord protection");
    client.ivars().committed.borrow_mut().clear();
    let feedback_before =
        super::with_runtime(|runtime| serde_json::to_string(runtime.feedback.as_ref().unwrap()))?;
    for key in ["z", "n", "i", "'"] {
        send(&controller, &client, key, 0, NSEventModifierFlags::empty())?;
    }
    if controller.candidate_texts().first().map(String::as_str) != Some("你") {
        return Err("z 拼音反查未产生「你」候选".into());
    }
    send(&controller, &client, " ", 49, NSEventModifierFlags::empty())?;
    if *client.ivars().committed.borrow() != "你" {
        return Err("拼音反查空格未上屏单字".into());
    }
    for key in ["z", "n", "i"] {
        send(&controller, &client, key, 0, NSEventModifierFlags::empty())?;
    }
    controller.click_text(&client);
    if *client.ivars().committed.borrow() != "你你" {
        return Err("反查后点击编辑区误上屏原始拼音".into());
    }
    for key in ["z", "n", "i"] {
        send(&controller, &client, key, 0, NSEventModifierFlags::empty())?;
    }
    let second = controller
        .candidate_texts()
        .get(1)
        .cloned()
        .ok_or("反查缺少第二候选")?;
    send(&controller, &client, "2", 0, NSEventModifierFlags::empty())?;
    if *client.ivars().committed.borrow() != format!("你你{second}") {
        return Err("反查数字选择未上屏第二候选".into());
    }
    for (keys, expected) in [("znihao", "你好"), ("zxi'an", "西安")] {
        client.ivars().committed.borrow_mut().clear();
        for key in keys.chars() {
            send(
                &controller,
                &client,
                &key.to_string(),
                0,
                NSEventModifierFlags::empty(),
            )?;
        }
        if controller.candidate_texts().first().map(String::as_str) != Some(expected) {
            return Err(format!("拼音反查 {keys} 缺少首选「{expected}」").into());
        }
        send(&controller, &client, " ", 49, NSEventModifierFlags::empty())?;
        if client.ivars().committed.borrow().as_str() != expected {
            return Err(format!("拼音反查未上屏「{expected}」").into());
        }
    }
    if super::with_runtime(|runtime| serde_json::to_string(runtime.feedback.as_ref().unwrap()))?
        != feedback_before
    {
        return Err("拼音反查污染了五笔改选反馈".into());
    }
    println!("PASS z + pinyin → character and phrase selection, commit and feedback isolation");
    unsafe {
        let _: () = msg_send![&*controller, deactivateServer: &*client];
    }
    controller.begin();
    for key in ["e", "t", "w", "f", "t"] {
        send(&controller, &client, key, 0, NSEventModifierFlags::empty())?;
    }
    let preview = controller.candidate_texts();
    let scores = super::with_runtime(|runtime| runtime.observed_scores.clone());
    if !controller.model_pending()
        || preview.len() < 2
        || scores.as_ref().map(|s| s.1.as_str()) != Some("etwft")
    {
        return Err("后台重排测试缺少快速预览".into());
    }
    send(&controller, &client, "", 125, NSEventModifierFlags::empty())?;
    wait_model(&controller)?;
    if controller.candidate_texts() != preview
        || scores != super::with_runtime(|runtime| runtime.observed_scores.clone())
    {
        return Err("后台重排更改了锁定的候选或反馈分数".into());
    }
    send(&controller, &client, "", 53, NSEventModifierFlags::empty())?;
    for key in ["e", "t", "w", "f"] {
        send(&controller, &client, key, 0, NSEventModifierFlags::empty())?;
    }
    client.ivars().reenter_controller.set(&*controller);
    send(&controller, &client, "t", 0, NSEventModifierFlags::empty())?;
    if !client.ivars().reentry_handled.get()
        || !client.ivars().marked.borrow().is_empty()
        || controller.model_pending()
    {
        return Err("客户端预编辑重入失败或取消后被旧状态覆盖".into());
    }
    println!("PASS synchronous client callback during marked-text update");
    // A nonzero document selection must not be passed as an inline-session index.
    client.ivars().committed.replace("已有前文".into());
    let panel = CandidatePanel::new(&controller, mtm);
    let mut composition = mubi::ime::Composition::new();
    composition.keys = "q".into();
    composition.candidates = vec!["我".into()];
    panel.show(&composition, &client, mtm);
    let frame = panel.visible_frame().ok_or("有效光标未显示候选窗")?;
    if (frame.origin.x - 300.).abs() > 1. || (frame.origin.y + frame.size.height - 496.).abs() > 1.
    {
        return Err("候选窗未定位在预编辑光标下方".into());
    }
    client.ivars().caret.set(Some(NSRect::new(
        NSPoint::new(350., 550.),
        NSSize::new(2., 20.),
    )));
    if (frame.size.height - 88.).abs() > 1. {
        return Err("单候选窗口未收缩".into());
    }
    for count in [9, 2, 8, 1, 0] {
        composition.candidates = vec!["候选".into(); count];
        panel.show(&composition, &client, mtm);
        let updated = panel.visible_frame().ok_or("候选更新隐藏了窗口")?;
        if (updated.size.height - (58. + count as f64 * 30.)).abs() > 1.
            || (updated.origin.x - frame.origin.x).abs() > 1.
            || (updated.origin.y + updated.size.height - frame.origin.y - frame.size.height).abs()
                > 1.
        {
            return Err("候选窗口没有按条目数收缩，或丢失光标锚点".into());
        }
    }
    super::panel::verify_updates(&panel, &mut composition, &client, mtm)?;
    println!("PASS unchanged panel deduplication, selection-only update, paging and reopening");
    panel.hide();
    client.ivars().invalid_caret.set(true);
    panel.show(&composition, &client, mtm);
    if panel.visible_frame().is_some() {
        return Err("无效光标仍显示候选窗".into());
    }
    println!("PASS inline caret placement, compact candidate frame and invalid caret hiding");
    client.ivars().invalid_caret.set(false);
    // Both complete alternatives are meaningful; partial choices are not corrections.
    let keys = "qcnhgc";
    for c in keys.chars() {
        send(
            &controller,
            &client,
            &c.to_string(),
            0,
            NSEventModifierFlags::empty(),
        )?;
    }
    wait_model(&controller)?;
    let selected = controller
        .candidate_texts()
        .get(1)
        .cloned()
        .ok_or("学习回归需要第二候选")?;
    send(&controller, &client, "2", 19, NSEventModifierFlags::empty())?;
    unsafe {
        let _: () = msg_send![&*controller, deactivateServer: &*client];
    }
    controller.begin();
    for c in keys.chars() {
        send(
            &controller,
            &client,
            &c.to_string(),
            0,
            NSEventModifierFlags::empty(),
        )?;
    }
    if !super::with_runtime(|runtime| {
        runtime
            .feedback
            .as_ref()
            .unwrap()
            .adjustment("", &selected, &runtime.lexicon)
            > 0.
    }) {
        return Err("改选没有立即更新个人评分".into());
    }
    wait_model(&controller)?;
    if controller.candidate_texts().first() != Some(&selected) {
        return Err("模型更新覆盖了本地改选反馈".into());
    }
    send(&controller, &client, "", 53, NSEventModifierFlags::empty())?;
    super::clear_feedback();
    for c in keys.chars() {
        send(
            &controller,
            &client,
            &c.to_string(),
            0,
            NSEventModifierFlags::empty(),
        )?;
    }
    wait_model(&controller)?;
    if controller.candidate_texts().first().map(String::as_str) != Some("我马上到") {
        return Err("清空学习后没有恢复原模型排序".into());
    }
    send(&controller, &client, "", 53, NSEventModifierFlags::empty())?;
    println!(
        "PASS explicit correction → immediate feature score/model promotion → clear restores baseline"
    );
    let training_keys = "etwftcwgwysjrhivuerumkk";
    let choices = vec![
        "用什么命令查看当前的商品".to_string(),
        "用什么命令查看当前的端口".to_string(),
    ];
    super::learn("历史反馈", training_keys, &choices, 1);
    let transfer_keys = "ypwhumkknnxcpuhcadpxtkychket";
    let mut transfer: Vec<_> = ["这个商品已经被其它程序占用", "这个端口已经被其它程序占用"]
        .into_iter()
        .map(|text| mubi::llm_search::LlmCandidate {
            text: text.into(),
            score: 0.,
            completion: None,
            segments: Vec::new(),
        })
        .collect();
    super::with_runtime(|runtime| {
        if transfer
            .iter()
            .any(|c| !mubi::feedback::legal_text(&runtime.decoder, transfer_keys, &c.text))
        {
            return Err("迁移测试候选不是合法码表路径".into());
        }
        runtime.personalize("不同前文", transfer_keys, &mut transfer);
        if transfer[0].text != "这个端口已经被其它程序占用"
            || transfer[0].score <= transfer[1].score
        {
            return Err("词评分未迁移到不同编码、前文及位置".into());
        }
        Ok::<_, Error>(())
    })?;
    super::clear_feedback();
    println!("PASS word feedback transfers across code strings, contexts and sentence positions");
    Ok(())
}

fn wait_model(controller: &MubiController) -> Result<(), Error> {
    let started = Instant::now();
    while controller.model_pending() {
        if started.elapsed() > Duration::from_secs(10) {
            return Err("模型学习回归超时".into());
        }
        NSRunLoop::currentRunLoop().runUntilDate(&NSDate::dateWithTimeIntervalSinceNow(0.008));
        controller.poll();
    }
    Ok(())
}
