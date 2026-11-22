#![cfg(unix)]

use std::{fs, os::unix::fs::PermissionsExt, process::Command};

#[test]
fn package_defaults_follow_architecture_and_explicit_backend_wins() {
    for (architecture, flag, expected) in [
        ("arm64", None, "mlx"),
        ("x86_64", None, "cpu"),
        ("arm64", Some("--cpu"), "cpu"),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        for path in [
            "tools",
            "mock-bin",
            "build",
            "target/resources/models",
            "target/release",
            "target/mlx-metal",
            "platforms/macos/zh-Hans.lproj",
            "platforms/macos/en.lproj",
            "third_party/chinese-ime-lm",
            "third_party/mlx",
            "third_party/libime-lm",
            "third_party/word-ranker",
            "third_party/jidian",
        ] {
            fs::create_dir_all(root.join(path)).unwrap();
        }
        for path in [
            "target/resources/models/sentence-model.safetensors",
            "target/resources/models/word-model.bin",
            "target/resources/models/word-ranker.json",
            "target/mlx-metal/mlx.metallib",
            "platforms/macos/Info.plist",
            "platforms/macos/Mubi.icns",
            "platforms/macos/MubiMenu.tiff",
            "NOTICE",
            "LICENSE",
            "third_party/chinese-ime-lm/NOTICE",
            "third_party/mlx/LICENSE-MLX",
            "third_party/libime-lm/LICENSE",
            "third_party/word-ranker/LICENSE",
        ] {
            fs::write(root.join(path), path).unwrap();
        }
        let host = root.join("target/release/mubi-macos");
        fs::write(&host, "#!/bin/sh\ntest \"$1\" = --check-resources\n").unwrap();
        fs::set_permissions(&host, fs::Permissions::from_mode(0o755)).unwrap();
        let dictionaries =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("third_party/rime-wubi86-jidian");
        std::os::unix::fs::symlink(&dictionaries, root.join("third_party/rime-wubi86-jidian"))
            .unwrap();
        let prepare = root.join("build/prepare-resources");
        fs::write(&prepare, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(prepare, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(
            root.join("tools/build-macos"),
            include_str!("../tools/build-macos"),
        )
        .unwrap();
        for (name, content) in [
            ("uname", format!("#!/bin/sh\necho {architecture}\n")),
            (
                "cargo",
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > cargo.args\n".into(),
            ),
            ("codesign", "#!/bin/sh\nexit 0\n".into()),
        ] {
            let path = root.join("mock-bin").join(name);
            fs::write(&path, content).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let mut command = Command::new("sh");
        command.arg(root.join("tools/build-macos"));
        if let Some(flag) = flag {
            command.arg(flag);
        }
        let output = command
            .env(
                "PATH",
                format!("{}:/usr/bin:/bin", root.join("mock-bin").display()),
            )
            .env_remove("CARGO_TARGET_DIR")
            .env_remove("MLX_RS_METAL_PATH")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let resources = root.join("artifacts/Mubi.app/Contents/Resources");
        let config = fs::read_to_string(resources.join("config.toml")).unwrap();
        assert!(resources.join("Mubi.icns").exists());
        assert!(resources.join("MubiMenu.tiff").exists());
        assert!(resources.join("LICENSE").exists());
        assert!(config.contains(&format!("tiny_backend = \"{expected}\"")));
        assert!(config.contains("tiny_model = \"models/sentence-model.safetensors\""));
        assert!(config.contains("mode = \"hybrid-search\""));
        assert!(config.contains("word_model = \"models/word-model.bin\""));
        assert!(resources.join("models/word-model.bin").exists());
        assert!(resources.join("licenses/libime-lm/LICENSE").exists());
        assert!(config.contains("ranker = \"models/word-ranker.json\""));
        assert!(resources.join("models/word-ranker.json").exists());
        assert_eq!(
            root.join("artifacts/Mubi.app/Contents/MacOS/mlx.metallib")
                .exists(),
            expected == "mlx"
        );
        let features = if expected == "mlx" {
            "macos-ime,mlx"
        } else {
            "macos-ime"
        };
        assert!(
            fs::read_to_string(root.join("cargo.args"))
                .unwrap()
                .lines()
                .any(|line| line == features)
        );
        assert!(resources.join("jidian/pinyin_simp.dict.yaml").exists());
        mubi::CodeTable::from_path(resources.join("jidian/wubi86_jidian.dict.yaml")).unwrap();
        assert_eq!(
            fs::read(resources.join("licenses/jidian/LICENSE")).unwrap(),
            fs::read(dictionaries.join("LICENSE")).unwrap()
        );
    }
}
