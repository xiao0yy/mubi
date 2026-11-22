#[cfg(target_os = "macos")]
#[path = "../macos/mod.rs"]
mod macos;

fn main() {
    #[cfg(target_os = "macos")]
    if let Err(error) = macos::run() {
        eprintln!("木笔：{error}");
        std::process::exit(1);
    }
    #[cfg(not(target_os = "macos"))]
    {
        eprintln!("mubi-macos 需要 macOS");
        std::process::exit(1);
    }
}
