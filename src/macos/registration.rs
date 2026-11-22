//! Text Input Sources 的小型 Rust FFI；CF Create/Copy 对应的对象均显式释放。
use super::{Error, IDENTIFIER};
use objc2::rc::Retained;
use objc2_foundation::{NSBundle, NSURL};
use std::{
    ffi::{CStr, c_char, c_void},
    ptr,
};

type Cf = *const c_void;
#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    fn TISRegisterInputSource(location: Cf) -> i32;
    fn TISCreateInputSourceList(properties: Cf, all: u8) -> Cf;
    fn TISGetInputSourceProperty(source: Cf, key: Cf) -> Cf;
    fn TISEnableInputSource(source: Cf) -> i32;
    fn TISSelectInputSource(source: Cf) -> i32;
    fn TISCopyCurrentKeyboardInputSource() -> Cf;
    static kTISPropertyInputSourceID: Cf;
    static kTISPropertyInputSourceIsEnabled: Cf;
    static kTISPropertyInputSourceIsSelectCapable: Cf;
}
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(object: Cf);
    fn CFArrayGetCount(array: Cf) -> isize;
    fn CFArrayGetValueAtIndex(array: Cf, index: isize) -> Cf;
    fn CFStringGetCString(string: Cf, buffer: *mut c_char, capacity: isize, encoding: u32) -> u8;
    fn CFBooleanGetValue(boolean: Cf) -> u8;
}

struct Owned(Cf);
impl Drop for Owned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                CFRelease(self.0);
            }
        }
    }
}

unsafe fn identifier(source: Cf) -> String {
    if source.is_null() {
        return String::new();
    }
    let property = unsafe { TISGetInputSourceProperty(source, kTISPropertyInputSourceID) };
    let mut bytes = [0 as c_char; 512];
    if property.is_null()
        || unsafe {
            CFStringGetCString(
                property,
                bytes.as_mut_ptr(),
                bytes.len() as isize,
                0x08000100,
            )
        } == 0
    {
        return String::new();
    }
    unsafe { CStr::from_ptr(bytes.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub fn run(register: bool, select: bool) -> Result<(), Error> {
    if register {
        let url = NSURL::fileURLWithPath(&NSBundle::mainBundle().bundlePath());
        // NSURL and CFURL are toll-free bridged. The NSURL remains retained during the call.
        let status = unsafe { TISRegisterInputSource(Retained::as_ptr(&url).cast()) };
        if status != 0 {
            return Err(format!("注册输入源失败：{status}").into());
        }
    }
    let list = Owned(unsafe { TISCreateInputSourceList(ptr::null(), 1) });
    if list.0.is_null() {
        return Err("读取系统输入源列表失败".into());
    }
    let current = Owned(unsafe { TISCopyCurrentKeyboardInputSource() });
    let current_id = unsafe { identifier(current.0) };
    println!("current={current_id}");
    let mut found = false;
    for i in 0..unsafe { CFArrayGetCount(list.0) } {
        let source = unsafe { CFArrayGetValueAtIndex(list.0, i) };
        let id = unsafe { identifier(source) };
        if id != format!("{IDENTIFIER}.wubi") {
            continue;
        }
        found = true;
        let capable =
            unsafe { TISGetInputSourceProperty(source, kTISPropertyInputSourceIsSelectCapable) };
        if register {
            let status = unsafe { TISEnableInputSource(source) };
            if status != 0 {
                return Err(format!("启用输入源失败：{status}").into());
            }
        }
        if select {
            let status = unsafe { TISSelectInputSource(source) };
            if status != 0 {
                return Err(format!("切换输入源失败：{status}").into());
            }
        }
        let enabled =
            unsafe { TISGetInputSourceProperty(source, kTISPropertyInputSourceIsEnabled) };
        println!(
            "{id}: selectable={}, enabled={}, selected={}",
            !capable.is_null() && unsafe { CFBooleanGetValue(capable) } != 0,
            !enabled.is_null() && unsafe { CFBooleanGetValue(enabled) } != 0,
            current_id == id || select
        );
    }
    if !found {
        return Err(
            "系统尚未发现木笔。请安装 Mubi.app 后在系统设置添加；首次安装可能需要注销再登录。"
                .into(),
        );
    }
    Ok(())
}

pub fn restore_abc() -> Result<(), Error> {
    let list = Owned(unsafe { TISCreateInputSourceList(ptr::null(), 0) });
    if list.0.is_null() {
        return Err("读取输入源失败".into());
    }
    for index in 0..unsafe { CFArrayGetCount(list.0) } {
        let source = unsafe { CFArrayGetValueAtIndex(list.0, index) };
        if unsafe { identifier(source) } == "com.apple.keylayout.ABC" {
            let status = unsafe { TISSelectInputSource(source) };
            return if status == 0 {
                println!("已恢复 ABC");
                Ok(())
            } else {
                Err(format!("恢复 ABC 失败：{status}").into())
            };
        }
    }
    Err("已启用的输入源中没有 ABC".into())
}
