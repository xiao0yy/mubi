use mubi::ime::{Composition, PAGE_SIZE};
use objc2::{MainThreadMarker, MainThreadOnly, msg_send, rc::Retained, runtime::AnyObject, sel};
use objc2_app_kit::{
    NSBackingStoreType, NSButton, NSColor, NSFont, NSPanel, NSScreen, NSTextAlignment, NSTextField,
    NSWindowAnimationBehavior, NSWindowCollectionBehavior, NSWindowStyleMask,
};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[derive(PartialEq)]
struct PanelContent {
    heading: String,
    rows: Vec<(usize, String)>,
    footer: String,
    size: NSSize,
}

/// Native self-test: verify that deduplication does not suppress real updates.
pub(super) fn verify_updates(
    panel: &CandidatePanel,
    state: &mut Composition,
    client: &AnyObject,
    mtm: MainThreadMarker,
) -> Result<(), super::Error> {
    state.candidates = (0..12).map(|i| format!("候选{i}")).collect();
    state.selected = 0;
    panel.show(state, client, mtm);
    let content = panel.content.borrow().clone().unwrap();
    let frame = panel.visible_frame();
    panel.show(state, client, mtm);
    if !Rc::ptr_eq(&content, panel.content.borrow().as_ref().unwrap()) {
        return Err("相同候选仍触发窗口内容更新".into());
    }
    state.selected = 1;
    panel.show(state, client, mtm);
    if panel.visible_frame() != frame
        || !panel.rows[1].title().to_string().starts_with("▸ 2")
        || panel.rows[0].title().to_string().starts_with('▸')
    {
        return Err("选中项变化没有正确更新，或改变了窗口布局".into());
    }
    state.selected = 9;
    panel.show(state, client, mtm);
    if panel.rows[0].tag() != 9
        || !panel.rows[0].title().to_string().contains("候选9")
        || !panel.rows[3].isHidden()
    {
        return Err("翻页后按钮文字、标签或隐藏状态错误".into());
    }
    panel.hide();
    panel.show(state, client, mtm);
    if panel.visible_frame().is_none() {
        return Err("相同内容隐藏后不能重新显示".into());
    }
    Ok(())
}

pub struct CandidatePanel {
    window: Retained<NSPanel>,
    heading: Retained<NSTextField>,
    footer: Retained<NSTextField>,
    rows: Vec<Retained<NSButton>>,
    anchor: Cell<Option<NSRect>>,
    content: RefCell<Option<Rc<PanelContent>>>,
}

impl CandidatePanel {
    pub fn new(target: &AnyObject, mtm: MainThreadMarker) -> Self {
        let window = NSPanel::initWithContentRect_styleMask_backing_defer(
            NSPanel::alloc(mtm),
            NSRect::new(NSPoint::new(0., 0.), NSSize::new(420., 320.)),
            NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel,
            NSBackingStoreType::Buffered,
            false,
        );
        window.setFloatingPanel(true);
        window.setBecomesKeyOnlyIfNeeded(true);
        window.setHidesOnDeactivate(false);
        // Candidates open and close for every single-character commit.
        window.setAnimationBehavior(NSWindowAnimationBehavior::None);
        window.setLevel(20);
        window.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::FullScreenAuxiliary,
        );
        window.setBackgroundColor(Some(&NSColor::windowBackgroundColor()));
        window.setHasShadow(true);
        let view = window.contentView().expect("候选窗内容视图");
        let heading = NSTextField::labelWithString(&NSString::from_str(""), mtm);
        heading.setFont(Some(&NSFont::systemFontOfSize(14.)));
        view.addSubview(&heading);
        let footer = NSTextField::labelWithString(&NSString::from_str(""), mtm);
        footer.setFont(Some(&NSFont::systemFontOfSize(11.)));
        footer.setTextColor(Some(&NSColor::secondaryLabelColor()));
        view.addSubview(&footer);
        let rows = (0..PAGE_SIZE)
            .map(|_| {
                // SAFETY: target lives as long as this controller's panel; action has one sender.
                let button = unsafe {
                    NSButton::buttonWithTitle_target_action(
                        &NSString::from_str(""),
                        Some(target),
                        Some(sel!(chooseCandidate:)),
                        mtm,
                    )
                };
                button.setBordered(false);
                button.setAlignment(NSTextAlignment::Left);
                button.setFont(Some(&NSFont::systemFontOfSize(16.)));
                view.addSubview(&button);
                button
            })
            .collect();
        Self {
            window,
            heading,
            footer,
            rows,
            anchor: Cell::new(None),
            content: RefCell::new(None),
        }
    }

    pub fn hide(&self) {
        if self.window.isVisible() {
            self.window.orderOut(None);
        }
        self.anchor.set(None);
    }

    pub fn visible_frame(&self) -> Option<NSRect> {
        self.window.isVisible().then(|| self.window.frame())
    }

    pub fn show(&self, state: &Composition, client: &AnyObject, mtm: MainThreadMarker) {
        if state.keys.is_empty() || state.english || state.is_ascii() {
            self.hide();
            return;
        }
        let start = state.page_start();
        let count = state.candidates.len().saturating_sub(start).min(PAGE_SIZE);
        let height = 58. + count as f64 * 30.;
        let longest = state
            .candidates
            .iter()
            .skip(start)
            .take(count)
            .enumerate()
            .map(|(row, _)| state.candidate_label(start + row).chars().count())
            .max()
            .unwrap_or(0);
        let width = (50. + longest as f64 * 16.)
            .max(24. + state.keys.len() as f64 * 8.)
            .clamp(300., 640.);
        let heading = if state.is_reverse_lookup() {
            format!("[拼音] {}", state.keys)
        } else {
            state.keys.clone()
        };
        let rows = (0..count)
            .map(|row| {
                let index = start + row;
                let marker = if index == state.selected { "▸" } else { " " };
                (
                    index,
                    format!("{marker} {}  {}", row + 1, state.candidate_label(index)),
                )
            })
            .collect();
        let footer = if count == 0 {
            "暂无候选，继续输入；回车上屏编码".into()
        } else {
            format!(
                "{}/{}  ·  空格选词  ↑↓选择  ←→翻页",
                start / PAGE_SIZE + 1,
                state.candidates.len().div_ceil(PAGE_SIZE)
            )
        };
        let content = PanelContent {
            heading,
            rows,
            footer,
            size: NSSize::new(width, height),
        };
        if self.content.borrow().as_deref() == Some(&content)
            && self.window.isVisible()
            && self.anchor.get().is_some()
        {
            return;
        }
        // Do not hold a RefCell borrow across AppKit calls.
        let current = Rc::new(content);
        let previous = self.content.replace(Some(current.clone()));
        let layout_changed = previous.as_ref().is_none_or(|p| p.size != current.size);
        if previous
            .as_ref()
            .is_none_or(|p| p.heading != current.heading)
        {
            self.heading
                .setStringValue(&NSString::from_str(&current.heading));
        }
        if layout_changed {
            self.heading.setFrame(NSRect::new(
                NSPoint::new(12., height - 27.),
                NSSize::new(width - 24., 20.),
            ));
            self.footer.setFrame(NSRect::new(
                NSPoint::new(12., 6.),
                NSSize::new(width - 24., 17.),
            ));
        }
        for (row, button) in self.rows.iter().enumerate() {
            let old = previous.as_ref().and_then(|p| p.rows.get(row));
            let new = current.rows.get(row);
            if previous.is_none() || old.is_some() != new.is_some() {
                button.setHidden(new.is_none());
            }
            if let Some((index, title)) = new {
                if old.is_none_or(|(_, old_title)| old_title != title) {
                    button.setTitle(&NSString::from_str(title));
                }
                if old.is_none_or(|(old_index, _)| old_index != index) {
                    button.setTag(*index as isize);
                }
                if layout_changed || old.is_none() {
                    button.setFrame(NSRect::new(
                        NSPoint::new(10., height - 58. - row as f64 * 30.),
                        NSSize::new(width - 20., 28.),
                    ));
                }
            }
        }
        if previous.as_ref().is_none_or(|p| p.footer != current.footer) {
            self.footer
                .setStringValue(&NSString::from_str(&current.footer));
        }
        let mut caret = self.anchor.get().unwrap_or(NSRect::ZERO);
        // SAFETY: IMK supplies an IMKTextInput client; SDK method fills a screen-space rect.
        if self.anchor.get().is_none() {
            let started = std::time::Instant::now();
            unsafe {
                // IMK indices are relative to the inline session, not the document.
                // Anchor the panel to the beginning of the current marked text.
                let _: *mut AnyObject = msg_send![client, attributesForCharacterIndex: 0usize, lineHeightRectangle: &mut caret];
            }
            let elapsed = started.elapsed();
            if elapsed.as_millis() >= 16 {
                eprintln!(
                    "木笔输入延迟：光标位置查询 {:.1} ms",
                    elapsed.as_secs_f64() * 1000.
                );
            }
        }
        if !caret.origin.x.is_finite()
            || !caret.origin.y.is_finite()
            || !caret.size.width.is_finite()
            || !caret.size.height.is_finite()
            || caret.size.width < 0.
            || caret.size.height <= 0.
        {
            self.hide();
            return;
        }
        self.anchor.set(Some(caret));
        let screens = NSScreen::screens(mtm);
        let screen = screens
            .iter()
            .find(|s| {
                let f = s.frame();
                caret.origin.x >= f.origin.x
                    && caret.origin.x < f.origin.x + f.size.width
                    && caret.origin.y >= f.origin.y
                    && caret.origin.y < f.origin.y + f.size.height
            })
            .or_else(|| screens.firstObject());
        let mut point = NSPoint::new(caret.origin.x, caret.origin.y - height - 4.);
        if let Some(screen) = screen {
            let frame = screen.visibleFrame();
            // Choose a side using the full-page height, so adding rows cannot flip sides.
            if caret.origin.y - (58. + PAGE_SIZE as f64 * 30.) - 4. < frame.origin.y {
                point.y = caret.origin.y + caret.size.height + 4.;
            }
            point.x = point.x.clamp(
                frame.origin.x,
                (frame.origin.x + frame.size.width - width).max(frame.origin.x),
            );
            point.y = point.y.clamp(
                frame.origin.y,
                (frame.origin.y + frame.size.height - height).max(frame.origin.y),
            );
        }
        let frame = NSRect::new(point, NSSize::new(width, height));
        if self.window.frame() != frame {
            self.window.setFrame_display(frame, true);
        }
        if !self.window.isVisible() {
            self.window.orderFrontRegardless();
        }
    }
}
