//! The stdio server ends on SIGTERM while its client keeps stdin open.
#![cfg(unix)]

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[test]
fn stdio_server_exits_on_sigterm_with_stdin_open() {
    let temp = tempfile::tempdir().unwrap();
    let repo = temp.path().join("repo");
    let runtime_dir = temp.path().join("runtime");
    std::fs::create_dir_all(&repo).unwrap();
    std::fs::create_dir_all(&runtime_dir).unwrap();
    std::fs::write(repo.join("xyz.c"), "void xyz_main(void) {}\n").unwrap();

    let mut server = Command::new(env!("CARGO_BIN_EXE_narsil-xref"))
        .arg("--repos")
        .arg(&repo)
        .arg("--verbose")
        .env("XDG_RUNTIME_DIR", &runtime_dir)
        .env("XDG_CACHE_HOME", temp.path().join("cache"))
        .env("XDG_CONFIG_HOME", temp.path().join("config"))
        .env("XDG_DATA_HOME", temp.path().join("data"))
        .env("HOME", temp.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _stdin = server.stdin.take().unwrap();

    // A SIGTERM sent before the handler exists kills the server by default.
    let mut log = BufReader::new(server.stderr.take().unwrap());
    let mut line = String::new();
    loop {
        line.clear();
        assert!(log.read_line(&mut line).unwrap() > 0, "server log ended");
        if line.contains("SIGTERM handler installed") {
            break;
        }
    }
    std::thread::spawn(move || std::io::copy(&mut log, &mut std::io::sink()));

    let status = Command::new("kill")
        .arg("-TERM")
        .arg(server.id().to_string())
        .status()
        .unwrap();
    assert!(status.success());

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut exit = server.try_wait().unwrap();
    while exit.is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
        exit = server.try_wait().unwrap();
    }
    if exit.is_none() {
        server.kill().unwrap();
        server.wait().unwrap();
    }
    let exit = exit.expect("the stdio server kept running after SIGTERM");
    assert!(exit.success(), "{exit:?}");
}
