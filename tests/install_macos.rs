#![cfg(unix)]

use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};

fn script(path: &Path, content: &str) {
    fs::write(path, content).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

// 隔离 HOME 和系统命令；不安装真实输入法、不停止用户进程。
fn install(environment: &[(&str, &str)]) -> (tempfile::TempDir, std::process::Output) {
    install_with_bundle(environment, false)
}

fn install_with_bundle(
    environment: &[(&str, &str)],
    prebuilt: bool,
) -> (tempfile::TempDir, std::process::Output) {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    for path in [
        "tools",
        "mock-bin",
        "artifacts/Mubi.app/Contents/MacOS",
        "artifacts/Mubi.app/Contents/Resources",
        "home/Library/Input Methods/Mubi.app",
    ] {
        fs::create_dir_all(root.join(path)).unwrap();
    }
    fs::write(
        root.join("home/Library/Input Methods/Mubi.app/marker"),
        "old",
    )
    .unwrap();
    fs::create_dir_all(root.join("home/Library/Application Support/Mubi")).unwrap();
    fs::write(
        root.join("home/Library/Application Support/Mubi/feedback.json"),
        "personal-data",
    )
    .unwrap();
    fs::write(root.join("artifacts/Mubi.app/marker"), "new").unwrap();
    fs::write(
        root.join("artifacts/Mubi.app/Contents/Resources/config.toml"),
        "",
    )
    .unwrap();
    script(
        &root.join("tools/install-macos"),
        include_str!("../tools/install-macos"),
    );
    script(
        &root.join("tools/build-macos"),
        "#!/bin/sh\ntouch build.called\n",
    );
    script(&root.join("mock-bin/codesign"), "#!/bin/sh\nexit 0\n");
    script(
        &root.join("mock-bin/ditto"),
        "#!/bin/sh\n/bin/cp -R \"$1\" \"$2\"\n",
    );
    script(
        &root.join("mock-bin/ps"),
        "#!/bin/sh\ncount=0\ntest ! -f ps.count || count=$(cat ps.count)\ncount=$((count + 1))\necho \"$count\" > ps.count\nif test \"${HOST_RUNNING:-0}\" = 1 || { test \"${HOST_STARTS_LATE:-0}\" = 1 && test \"$count\" -gt 1; }; then\n  echo \"1234 $HOME/Library/Input Methods/Mubi.app/Contents/MacOS/mubi-macos\"\nfi\n",
    );
    script(
        &root.join("artifacts/Mubi.app/Contents/MacOS/mubi-macos"),
        "#!/bin/sh\ncase \"$1\" in\n --check-resources) case \"$*\" in *'--tiny-backend cpu') exit \"${CPU_CHECK_STATUS:-${CHECK_STATUS:-0}}\" ;; esac; exit \"${CHECK_STATUS:-0}\" ;;\n --register) exit \"${REGISTER_STATUS:-0}\" ;;\n *) exit 9 ;;\nesac\n",
    );
    let mut command = Command::new("sh");
    command.arg(root.join("tools/install-macos"));
    if prebuilt {
        command.arg("--bundle").arg(root.join("artifacts/Mubi.app"));
    }
    let output = command
        .env("HOME", root.join("home"))
        .env(
            "PATH",
            format!("{}:/usr/bin:/bin", root.join("mock-bin").display()),
        )
        .envs(environment.iter().copied())
        .output()
        .unwrap();
    (directory, output)
}

#[test]
fn prebuilt_install_does_not_require_build_tools_and_preserves_rollback() {
    for status in ["0", "5"] {
        let (directory, output) = install_with_bundle(&[("REGISTER_STATUS", status)], true);
        assert_eq!(output.status.success(), status == "0");
        assert!(!directory.path().join("build.called").exists());
        assert_eq!(
            fs::read_to_string(
                directory
                    .path()
                    .join("home/Library/Application Support/Mubi/feedback.json")
            )
            .unwrap(),
            "personal-data"
        );
        let marker = directory
            .path()
            .join("home/Library/Input Methods/Mubi.app/marker");
        assert_eq!(
            fs::read_to_string(marker).unwrap(),
            if status == "0" { "new" } else { "old" }
        );
    }
}

#[test]
fn install_checks_resources_and_rolls_back_failed_registration() {
    for environment in [vec![("CHECK_STATUS", "4")], vec![("REGISTER_STATUS", "5")]] {
        let (directory, output) = install(&environment);
        assert!(!output.status.success());
        assert_eq!(
            fs::read_to_string(
                directory
                    .path()
                    .join("home/Library/Input Methods/Mubi.app/marker")
            )
            .unwrap(),
            "old"
        );
        assert_eq!(
            fs::read_dir(directory.path().join("home/Library/Input Methods"))
                .unwrap()
                .count(),
            1
        );
    }
    let (directory, output) = install(&[("CHECK_STATUS", "4"), ("CPU_CHECK_STATUS", "0")]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        fs::read_to_string(
            directory
                .path()
                .join("home/Library/Input Methods/Mubi.app/marker")
        )
        .unwrap(),
        "new"
    );
}

#[test]
fn running_host_is_never_overwritten_without_explicit_restart() {
    for environment in [vec![("HOST_RUNNING", "1")], vec![("HOST_STARTS_LATE", "1")]] {
        let (directory, output) = install(&environment);
        assert_eq!(output.status.code(), Some(3));
        assert_eq!(
            fs::read_to_string(
                directory
                    .path()
                    .join("home/Library/Input Methods/Mubi.app/marker")
            )
            .unwrap(),
            "old"
        );
    }
}
