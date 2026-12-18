//! The reply parser's pieces on their own, and the parser on a real vocabulary. The renderer's test is
//! `moter selftest`, which replays tests/fixtures/oracle.json against the release's own chat encoder.

use crate::{Call, Parser, Side, parse_call, py_strip, utf8_ready};
use json::Value;

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn tools(schema: &str) -> Vec<Value> {
    let v = json::parse(schema.as_bytes()).unwrap();
    v.as_array().expect("tools are a list").to_vec()
}

#[test]
fn call_values_are_typed_by_the_tools_schema() {
    let tools = tools(
        r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}, "ok": {"type": "boolean"},
            "tag": {"type": ["null", "string"]}, "n": {"type": ["integer", "null"]}}}}}]"#,
    );
    let body = concat!(
        "<function= get_weather >\n",
        "<parameter=city>\n42\n</parameter>\n",
        "<parameter=days>\n2\n</parameter>\n",
        "<parameter=ok>\nTrue\n</parameter>\n",
        "<parameter=tag>\n7\n</parameter>\n",
        "<parameter=n>\n[1, 2]\n</parameter>\n",
        "<parameter=other>\nnot json\n</parameter>\n",
        "<parameter=obj>\n{\"a\": 1}\n</parameter>\n",
        "</function>\n",
    );
    let call = parse_call(body.as_bytes(), &tools).unwrap();
    assert!(call.name.as_slice() == &b"get_weather"[..], "name {}", text(&call.name));
    let want = r#"{"city":"42","days":2,"ok":true,"tag":"7","n":[1, 2],"other":"not json","obj":{"a": 1}}"#;
    assert!(call.arguments.as_slice() == want.as_bytes(), "arguments {}", text(&call.arguments));
}

#[test]
fn call_bodies_that_stop_short() {
    // No function: no call.
    assert!(parse_call(b"<parameter=x>\n1\n</parameter>", &[]).is_none());
    assert!(parse_call(b"<function=f", &[]).is_none());
    // An unclosed parameter runs to the end; an unknown tool types nothing, so `true` stays JSON.
    let call = parse_call(b"<function=f>\n<parameter=x>\nabc", &[]).unwrap();
    assert!(call.arguments.as_slice() == &br#"{"x":"abc"}"#[..], "{}", text(&call.arguments));
    let call = parse_call(b"<function=f>\n<parameter=x>\ntrue\n</parameter>\n<parameter=y\n", &[]).unwrap();
    assert!(call.arguments.as_slice() == &br#"{"x":true}"#[..], "{}", text(&call.arguments));
}

#[test]
fn python_strip_takes_unicode_spaces_only() {
    let s = "\u{3000} \t\u{85}a b\u{2028}\n\u{a0}".as_bytes();
    assert!(py_strip(s, Side::Left) == "a b\u{2028}\n\u{a0}".as_bytes());
    assert!(py_strip(s, Side::Right) == "\u{3000} \t\u{85}a b".as_bytes());
    // U+200B is no space for Python, and a byte that is no UTF-8 stops either side.
    assert!(py_strip("\u{200b} x".as_bytes(), Side::Left) == "\u{200b} x".as_bytes());
    assert!(py_strip(b"  \xff  ", Side::Left) == &b"\xff  "[..]);
    assert!(py_strip(b"  \xff  ", Side::Right) == &b"  \xff"[..]);
    assert!(py_strip(b"   ", Side::Right).is_empty());
}

#[test]
fn utf8_ready_holds_back_a_cut_character() {
    assert!(utf8_ready(b"ab") == 2);
    assert!(utf8_ready(b"ab\xe2\x82") == 2);
    assert!(utf8_ready(b"ab\xe2\x82\xac") == 5);
    assert!(utf8_ready(b"\xf0\x9f\x98") == 0);
    assert!(utf8_ready(b"\xf0\x9f\x98\x80") == 4);
    // A stray continuation byte or a byte that leads nothing is no character to wait for.
    assert!(utf8_ready(b"a\x80") == 2);
    assert!(utf8_ready(b"a\xff") == 2);
}

/// The ids of `text` with control tokens recognized, as the model would emit them.
fn ids(tok: &tokenizer::Tokenizer, text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    tok.encode(text.as_bytes(), true, &mut out).unwrap();
    out
}

fn vocabulary() -> tokenizer::Tokenizer {
    let path = std::env::var("MOTE_TEST_GGUF").expect("MOTE_TEST_GGUF names the first shard of a Qwen4-35B-A3B pack");
    let f = gguf::File::open(&path).unwrap();
    tokenizer::Tokenizer::new(&f).unwrap()
}

#[test]
fn a_reply_splits_into_reasoning_content_and_calls() {
    let tok = vocabulary();
    let reply = concat!(
        "Let me look.\n</think>\n\n  It is sunny.  \n",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        "\n<tool_call>\n<function=unfinished>\n",
    );
    let stops: Vec<Vec<u8>> = Vec::new();
    let mut p = Parser::new(&tok, &[], &stops, true).unwrap();
    let mut shown = 0;
    for id in ids(&tok, reply) {
        p.feed(id);
        // What is out stays out: each step only adds.
        assert!(p.content.len() >= shown);
        shown = p.content.len();
    }
    p.finish();
    assert!(p.reasoning.as_slice() == &b"Let me look."[..], "reasoning {}", text(&p.reasoning));
    assert!(p.content.as_slice() == &b"It is sunny."[..], "content {}", text(&p.content));
    assert!(p.calls.len() == 1, "{} calls", p.calls.len());
    let Call { name, arguments } = &p.calls[0];
    assert!(name.as_slice() == &b"get_weather"[..]);
    assert!(arguments.as_slice() == &br#"{"city":"Paris"}"#[..], "{}", text(arguments));
    assert!(!p.stopped);
}

#[test]
fn a_stop_sequence_ends_the_content() {
    let tok = vocabulary();
    let stops: Vec<Vec<u8>> = vec![b"STOP".to_vec(), Vec::new()];
    let mut p = Parser::new(&tok, &[], &stops, false).unwrap();
    for id in ids(&tok, "abc ST") {
        p.feed(id);
    }
    // `ST` may begin the stop sequence, so it and the space before it wait.
    assert!(p.content.as_slice() == &b"abc"[..], "content {}", text(&p.content));
    for id in ids(&tok, "OP and more") {
        p.feed(id);
        if p.stopped {
            break;
        }
    }
    assert!(p.stopped);
    assert!(p.content.as_slice() == &b"abc"[..], "content {}", text(&p.content));
}
