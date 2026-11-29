use std::{fs, process::Command};

#[test]
fn decode_uses_the_configured_limit_and_accepts_an_override() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("table.tsv"), "a\t甲\na\t乙\n").unwrap();
    fs::write(dir.path().join("config.toml"), "top_k = 1\n").unwrap();
    for (args, count) in [(vec![], 1), (vec!["--top-k", "2"], 2)] {
        let output = Command::new(env!("CARGO_BIN_EXE_mubi"))
            .current_dir(dir.path())
            .args([
                "decode",
                "a",
                "--table",
                "table.tsv",
                "--config",
                "config.toml",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8(output.stdout).unwrap().lines().count(),
            count
        );
    }
}

#[test]
fn export_rejects_input_aliases_and_preserves_the_previous_output_on_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name| dir.path().join(name);
    let export = |output| {
        Command::new(env!("CARGO_BIN_EXE_mubi"))
            .current_dir(dir.path())
            .args([
                "export-candidates",
                "--table",
                "table.tsv",
                "--dataset",
                "samples.tsv",
                "--output",
                output,
            ])
            .output()
            .unwrap()
            .status
    };

    fs::write(path("table.tsv"), "a\t甲\n").unwrap();
    fs::write(path("samples.tsv"), "a\t甲\n").unwrap();
    fs::hard_link(path("samples.tsv"), path("alias.tsv")).unwrap();
    assert!(!export("samples.tsv").success());
    assert!(!export("alias.tsv").success());
    assert_eq!(fs::read_to_string(path("samples.tsv")).unwrap(), "a\t甲\n");

    fs::write(path("samples.tsv"), "a\t甲\ninvalid row\n").unwrap();
    fs::write(path("out.jsonl"), "previous\n").unwrap();
    assert!(!export("out.jsonl").success());
    assert_eq!(fs::read_to_string(path("out.jsonl")).unwrap(), "previous\n");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 4);
    fs::write(path("samples.tsv"), "a\t甲\n").unwrap();
    assert!(export("new.jsonl").success());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("samples.tsv", path("input-link.tsv")).unwrap();
        assert!(!export("input-link.tsv").success());
        std::os::unix::fs::symlink("out.jsonl", path("link.jsonl")).unwrap();
        assert!(export("link.jsonl").success());
        assert!(path("link.jsonl").is_symlink());
        let row: serde_json::Value =
            serde_json::from_slice(&fs::read(path("out.jsonl")).unwrap()).unwrap();
        assert_eq!(row["candidates"][0]["text"], "甲");
        std::os::unix::fs::symlink("missing.jsonl", path("new-link.jsonl")).unwrap();
        assert!(export("new-link.jsonl").success());
        assert!(path("new-link.jsonl").is_symlink() && path("missing.jsonl").is_file());
        std::os::unix::fs::symlink("cycle", path("cycle")).unwrap();
        assert!(!export("cycle").success());
    }
}
