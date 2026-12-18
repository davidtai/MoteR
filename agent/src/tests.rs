//! The four tools on real files and a real bash: the replies that the model reads, byte for byte. mote has no
//! test of these; its tests/api.sh runs the agent end to end on a model, and so does this port's.

use json::Value;

use crate::{bash, edit, read, write};

/// A new, empty directory for one test, under Bazel's temporary directory.
fn scratch(name: &str) -> String {
    let base = match std::env::var("TEST_TMPDIR") {
        Ok(dir) => dir,
        Err(_) => "/tmp".to_string(),
    };
    let dir = format!("{}/moter-agent-{}-{}", base, name, server::clock_ns());
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn args(text: &str) -> Value {
    json::parse(text.as_bytes()).unwrap()
}

fn said(reply: Vec<u8>) -> String {
    String::from_utf8(reply).unwrap()
}

fn check(got: String, want: &str) {
    assert!(got.as_str() == want, "got {:?}, want {:?}", got, want);
}

#[test]
fn write_makes_the_directories_and_read_gives_the_file_back() {
    let dir = scratch("write");
    let path = format!("{}/a/b/c.txt", dir);
    let reply = write(&args(&format!(r#"{{"path":"{}","content":"one\ntwo\n"}}"#, path)));
    check(said(reply), &format!("Successfully wrote 8 bytes to {}", path));
    check(said(read(&args(&format!(r#"{{"path":"{}"}}"#, path)))), "one\ntwo\n");
}

#[test]
fn read_pages_by_offset_and_limit() {
    let dir = scratch("read");
    let path = format!("{}/five.txt", dir);
    std::fs::write(&path, b"1\n2\n3\n4\n5\n").unwrap();
    let page = read(&args(&format!(r#"{{"path":"{}","offset":2,"limit":2}}"#, path)));
    check(said(page), "2\n3\n\n[Showing lines 2-3 of 5. Use offset=4 to continue.]");
    let rest = read(&args(&format!(r#"{{"path":"{}","offset":4}}"#, path)));
    check(said(rest), "4\n5\n");
    let past = read(&args(&format!(r#"{{"path":"{}","offset":7}}"#, path)));
    check(said(past), "Offset 7 is beyond end of file (5 lines total)");
    let missing = format!("{}/none.txt", dir);
    check(said(read(&args(&format!(r#"{{"path":"{}"}}"#, missing)))), &format!("Could not read {}", missing));
}

#[test]
fn edit_replaces_unique_disjoint_texts_against_the_original() {
    let dir = scratch("edit");
    let path = format!("{}/f.py", dir);
    std::fs::write(&path, b"a = 1\nb = 2\nc = 3\n").unwrap();
    let two = format!(r#"{{"path":"{}","edits":[{{"oldText":"c = 3","newText":"c = 30"}},{{"oldText":"a = 1","newText":"a = 10"}}]}}"#, path);
    check(said(edit(&args(&two))), &format!("Successfully replaced 2 block(s) in {}.", path));
    check(String::from_utf8(std::fs::read(&path).unwrap()).unwrap(), "a = 10\nb = 2\nc = 30\n");

    // The list as its JSON text, as some models send it.
    let as_text = format!(r#"{{"path":"{}","edits":"[{{\"oldText\":\"b = 2\",\"newText\":\"b = 20\"}}]"}}"#, path);
    check(said(edit(&args(&as_text))), &format!("Successfully replaced 1 block(s) in {}.", path));

    let missing = format!(r#"{{"path":"{}","oldText":"z = 9","newText":""}}"#, path);
    check(
        said(edit(&args(&missing))),
        &format!("Could not find edits[0] in {}. The oldText must match exactly including all whitespace and newlines.", path),
    );
    let twice = format!(r#"{{"path":"{}","edits":[{{"oldText":" = ","newText":"="}}]}}"#, path);
    check(
        said(edit(&args(&twice))),
        &format!("Found 3 occurrences of edits[0] in {}. Each oldText must be unique. Please provide more context to make it unique.", path),
    );
    let overlap = format!(r#"{{"path":"{}","edits":[{{"oldText":"a = 10\nb","newText":"x"}},{{"oldText":"b = 20","newText":"y"}}]}}"#, path);
    check(said(edit(&args(&overlap))), &format!("Edits overlap in {}. Merge them into one edit or target disjoint regions.", path));
    let same = format!(r#"{{"path":"{}","edits":[{{"oldText":"b = 20","newText":"b = 20"}}]}}"#, path);
    check(said(edit(&args(&same))), &format!("No changes made to {}. The replacements produced identical content.", path));
    check(said(edit(&args(&format!(r#"{{"path":"{}"}}"#, path)))), "Edit tool input is invalid. edits must contain at least one replacement.");
}

#[test]
fn bash_gives_output_errors_and_exit_code() {
    check(said(bash(&args(r#"{"command":"echo out; echo err >&2"}"#))), "out\nerr\n");
    check(said(bash(&args(r#"{"command":"printf a; exit 3"}"#))), "a\n\nCommand exited with code 3");
    check(said(bash(&args(r#"{"command":"true"}"#))), "(no output)");
    // Standard input is /dev/null, so a command that reads it ends.
    check(said(bash(&args(r#"{"command":"cat"}"#))), "(no output)");
}

#[test]
fn bash_kills_a_command_past_its_timeout() {
    let started = std::time::Instant::now();
    check(said(bash(&args(r#"{"command":"sleep 30","timeout":0.5}"#))), "(no output)\n\nCommand timed out after 0.5 seconds");
    assert!(started.elapsed().as_secs() < 10, "the timeout did not end the command");
}

#[test]
fn bash_keeps_the_last_lines_and_saves_the_rest() {
    let reply = said(bash(&args(r#"{"command":"seq 1 3000"}"#)));
    // 2000 lines, the last one's line end included, then where the whole output went.
    let lines: Vec<&str> = reply.split('\n').collect();
    assert!(lines[0] == "1001", "the reply starts at {:?}", lines[0]);
    let note = lines[lines.len() - 1];
    assert!(note.starts_with("[Showing the end of the output. Full output: /tmp/mote-bash-"), "note {:?}", note);
    let path = &note["[Showing the end of the output. Full output: ".len()..note.len() - 1];
    let whole = std::fs::read(path).unwrap();
    assert!(whole.starts_with(b"1\n2\n") && whole.ends_with(b"2999\n3000\n"), "the saved output is not the whole");
    let _ = std::fs::remove_file(path);
}
