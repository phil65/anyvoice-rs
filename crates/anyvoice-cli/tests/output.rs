//! What the commands print.

use std::process::{Command, Stdio};

#[test]
fn a_reader_that_closes_the_pipe_early_is_no_error() {
    for args in [
        &["voices", "-p", "openai"][..],
        &["voices", "-p", "openai", "--json"],
    ] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let output = Command::new(env!("CARGO_BIN_EXE_anyvoice"))
            .args(args)
            .args(["--api-key", "key"])
            .stdout(writer)
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{args:?}: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
}
