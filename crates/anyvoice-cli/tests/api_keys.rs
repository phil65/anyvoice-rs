//! Which API key a server given with `--base-url` gets to see.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};
use std::sync::mpsc;
use std::thread;

const KEYS: [(&str, &str); 6] = [
    ("openai", "OPENAI_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    ("elevenlabs", "ELEVENLABS_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
    ("cartesia", "CARTESIA_API_KEY"),
    ("deepgram", "DEEPGRAM_API_KEY"),
];

/// Run `anyvoice synthesize` against a local server, with a key for every provider in the
/// environment. Returns the output and the head of the first request, if one came.
fn synthesize(provider: &str, args: &[&str]) -> (Output, Option<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut head = Vec::new();
            let mut byte = [0];
            while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) > 0 {
                head.push(byte[0]);
            }
            let _ = tx.send(String::from_utf8_lossy(&head).into_owned());
            let _ = stream.write_all(
                b"HTTP/1.1 400 Bad Request\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
            );
        }
    });
    let mut command = Command::new(env!("CARGO_BIN_EXE_anyvoice"));
    command
        .args(["synthesize", "hello", "-o", "never-written.wav", "-p"])
        .args([provider, "--base-url", &url])
        .args(args)
        .env("NO_PROXY", "127.0.0.1");
    for (_, variable) in KEYS {
        command.env(variable, "key-from-env");
    }
    let output = command.output().unwrap();
    (output, rx.try_recv().ok())
}

#[test]
fn the_key_of_the_environment_is_not_sent_to_a_custom_server() {
    for (provider, variable) in KEYS {
        let (output, request) = synthesize(provider, &[]);
        assert!(!output.status.success(), "{provider}");
        if provider == "openai" {
            let request = request.expect("local servers work without a key");
            assert!(!request.contains("key-from-env"), "{request}");
            assert!(request.contains("Bearer local"), "{request}");
        } else {
            assert_eq!(request, None, "{provider}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains(variable), "{provider}: {stderr}");
        }
    }
}

#[test]
fn an_explicit_key_is_sent_to_a_custom_server() {
    for (provider, _) in KEYS {
        let (_, request) = synthesize(provider, &["--api-key", "my-key"]);
        let request = request.unwrap_or_else(|| panic!("{provider}: no request"));
        assert!(request.contains("my-key"), "{provider}: {request}");
        assert!(!request.contains("key-from-env"), "{provider}: {request}");
    }
}
