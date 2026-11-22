#![cfg(unix)]

use std::{fs, os::unix::fs::PermissionsExt, process::Command};

fn postinstall(
    user: &str,
    target: &str,
    install_status: i32,
) -> (tempfile::TempDir, std::process::Output) {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut source = include_str!("../platforms/macos/pkg-postinstall").to_owned();
    for (name, body) in [
        ("stat", format!("echo '{user}'")),
        ("id", "echo 501".to_owned()),
        (
            "mktemp",
            format!(
                "mkdir '{}'\necho '{}'",
                root.join("stage").display(),
                root.join("stage").display()
            ),
        ),
        (
            "ditto",
            "test \"$1 $2\" = '-x -k'\ntest -f \"$3\"\nmkdir -p \"$4/Mubi.app\"".to_owned(),
        ),
        (
            "launchctl",
            format!(
                "printf '%s\\n' \"$@\" > '{}'/invocation\nexit {install_status}",
                root.display()
            ),
        ),
    ] {
        let path = root.join(name);
        fs::write(&path, format!("#!/bin/sh\nset -eu\n{body}\n")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        let system_path = if name == "launchctl" {
            "/bin/launchctl".to_owned()
        } else {
            format!("/usr/bin/{name}")
        };
        source = source.replace(&system_path, &path.to_string_lossy());
    }
    fs::write(root.join("postinstall"), source).unwrap();
    fs::write(root.join("bundle.zip"), "archive").unwrap();
    fs::write(root.join("install-macos"), "installer").unwrap();
    let output = Command::new("sh")
        .arg(root.join("postinstall"))
        .args(["package.pkg", "/", target])
        .output()
        .unwrap();
    (directory, output)
}

#[test]
fn pkg_installs_in_console_user_session_and_propagates_failure() {
    for status in [0, 7] {
        let (directory, output) = postinstall("testuser", "/", status);
        assert_eq!(
            output.status.code(),
            Some(status),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let invocation = fs::read_to_string(directory.path().join("invocation")).unwrap();
        assert!(invocation.starts_with("asuser\n501\n/usr/bin/sudo\n-H\n-u\ntestuser\n/bin/sh\n"));
        assert!(invocation.ends_with("/Mubi.app\n--restart\n"));
        assert!(!directory.path().join("stage").exists());
    }
}

#[test]
fn pkg_rejects_login_screen_and_other_target_disks() {
    for (user, target) in [
        ("root", "/"),
        ("loginwindow", "/"),
        ("_mbsetupuser", "/"),
        ("testuser", "/Volumes/Other"),
    ] {
        let (directory, output) = postinstall(user, target, 0);
        assert!(!output.status.success());
        assert!(!directory.path().join("invocation").exists());
        assert!(!directory.path().join("stage").exists());
    }
}
