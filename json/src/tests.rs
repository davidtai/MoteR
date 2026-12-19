//! The reader against Zig's std.json grammar, and `py_dumps` against what Python's `json.dumps(v,
//! ensure_ascii=False)` writes. The documents with Python's own output come from tests/fixtures/oracle.json, which
//! tests/gen_oracle.py wrote with Python.

use crate::{Error, Number, Value, fixed32, fixed64, number, parse, py_dumps, py_dumps_str, validate, write_string};

fn dumped(text: &str) -> String {
    let v = parse(text.as_bytes()).unwrap();
    let mut out = Vec::new();
    py_dumps(&v, &mut out);
    String::from_utf8(out).unwrap()
}

#[test]
fn python_output_round_trips() {
    // Each is json.dumps output: the oracle's tool call arguments and tool schemas.
    let documents = [
        r#"{"city": "Paris", "days": 2, "units": {"t": "C"}, "ok": true, "x": 1.5, "y": 1e-07, "z": 1e+22, "w": 100.0}"#,
        r#"{"type": "function", "function": {"name": "get_weather", "description": "Wetter für eine Stadt “heute”", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 0.5, "default": 1}}, "required": ["city"]}}}"#,
        r#"{"name": "bare", "description": "a bare schema\twith tab", "parameters": {"type": "object", "properties": {}}}"#,
        r#"{"function": {"name": "untyped", "parameters": {}}}"#,
        r#"[null, [], {}, "", "a\"b\\c\nd\re\b\f\u0001"]"#,
    ];
    for text in documents {
        let got = dumped(text);
        assert!(got.as_str() == text, "dumps gave {}, want {}", got, text);
    }
}

#[test]
fn compact_input_gets_python_separators() {
    let got = dumped("{\"b\":[1,2.0,{\"a\":null}],\"a\":\"x\"}");
    assert!(got.as_str() == "{\"b\": [1, 2.0, {\"a\": null}], \"a\": \"x\"}", "got {}", got);
}

#[test]
fn floats_are_written_as_python_repr() {
    // (JSON text, Python's repr of float(text)) but where noted.
    let cases = [
        ("0.1", "0.1"),
        ("1.50", "1.5"),
        ("123.456", "123.456"),
        ("1E5", "100000.0"),
        ("2.5e3", "2500.0"),
        ("1e15", "1000000000000000.0"),
        ("1e16", "1e+16"),
        ("9007199254740993.0", "9007199254740992.0"),
        ("0.0001", "0.0001"),
        ("0.00001", "1e-05"),
        ("-1.5e-10", "-1.5e-10"),
        ("5e-324", "5e-324"),
        ("1.7976931348623157e308", "1.7976931348623157e+308"),
        ("0.0", "0.0"),
        ("-0.0", "-0.0"),
        // Halfway between two of the fewest digits: Python takes the even one, where Rattle's `{:e}` takes the upper.
        ("272092458081716.125", "272092458081716.12"),
        ("843173852501080.25", "843173852501080.2"),
        // Zig reads `-0` as a float, so mote writes `-0.0` where Python writes `0`.
        ("-0", "-0.0"),
        // Past f64's range Zig kept the text, which mote wrote back (Python would write `Infinity`).
        ("1e400", "1e400"),
        // Integers keep their text, also past i64.
        ("0", "0"),
        ("-9223372036854775808", "-9223372036854775808"),
        ("12345678901234567890", "12345678901234567890"),
    ];
    for (text, want) in cases {
        let got = dumped(text);
        assert!(got.as_str() == want, "{} gave {}, want {}", text, got, want);
    }
}

#[test]
fn numbers_sort_as_zig_did() {
    assert!(number("42") == Number::Integer(42));
    assert!(number("-9223372036854775808") == Number::Integer(i64::MIN));
    assert!(number("9223372036854775808") == Number::Text);
    assert!(number("-0") == Number::Float(-0.0));
    assert!(number("1e2") == Number::Float(100.0));
    assert!(number("1e999") == Number::Text);
    assert!(parse(b"7").unwrap().as_i64() == Some(7));
    assert!(parse(b"7.0").unwrap().as_i64() == None);
}

#[test]
fn objects_keep_key_order() {
    let v = parse(b"{\"b\": 1, \"a\": 2, \"c\": {\"z\": 0, \"y\": 1}}").unwrap();
    let o = v.as_object().unwrap();
    let mut keys = Vec::new();
    for (k, _) in o.entries() {
        keys.push(k.as_str());
    }
    assert!(keys.len() == 3 && keys[0] == "b" && keys[1] == "a" && keys[2] == "c");
    assert!(v.get("a").unwrap().as_i64() == Some(2));
    assert!(v.get("missing").is_none());
    assert!(parse(b"[1]").unwrap().get("a").is_none());
}

#[test]
fn escapes_decode_to_utf8() {
    let v = parse(b"\"a\\u00e9\\n\\/\\\\\\\"\\ud83d\\ude00\\u0000\"").unwrap();
    assert!(v.as_str() == Some("a\u{e9}\n/\\\"\u{1F600}\u{0}"));
}

#[test]
fn a_repeated_key_fails_parse_but_not_validate() {
    let few = b"{\"a\": 1, \"b\": 2, \"a\": 3}";
    assert!(matches!(parse(few), Err(Error::DuplicateField)));
    assert!(validate(few));
    // More than eight keys take the sorted check.
    let many = b"{\"k0\":0,\"k1\":1,\"k2\":2,\"k3\":3,\"k4\":4,\"k5\":5,\"k6\":6,\"k7\":7,\"k8\":8,\"k9\":9,\"k0\":10}";
    assert!(matches!(parse(many), Err(Error::DuplicateField)));
    let distinct = b"{\"k0\":0,\"k1\":1,\"k2\":2,\"k3\":3,\"k4\":4,\"k5\":5,\"k6\":6,\"k7\":7,\"k8\":8,\"k9\":9}";
    assert!(parse(distinct).unwrap().as_object().unwrap().len() == 10);
    // A key repeated in another object is no repeat.
    assert!(parse(b"[{\"a\": 1}, {\"a\": 2}]").is_ok());
}

#[test]
fn validate_follows_zigs_grammar() {
    let accepted: [&[u8]; 12] = [
        b"0",
        b"-0",
        b"1.5e+3",
        b"-2E-3",
        b" [1, 2] \n",
        b"{\"a\": [true, false, null]}",
        b"\"\\ud83d\\ude00\"",
        b"\"\\u0000\"",
        b"\"\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80\"",
        b"{}",
        b"[]",
        b"\t\r\n\"\"",
    ];
    for text in accepted {
        assert!(validate(text), "refused {:?}", text);
        assert!(parse(text).is_ok(), "parse refused {:?}", text);
    }
    let refused: [&[u8]; 34] = [
        b"",
        b" ",
        b"01",
        b"1.",
        b"-",
        b".5",
        b"+1",
        b"1e",
        b"1e+",
        b"[1,]",
        b"{\"a\":1,}",
        b"[1 2]",
        b"{\"a\"}",
        b"{1:2}",
        b"{\"a\" 1}",
        b"[",
        b"]",
        b"[}",
        b"tru",
        b"nul",
        b"truex",
        b"true false",
        b"NaN",
        b"\"a",
        b"\"\\x\"",
        b"\"\\u12\"",
        b"\"\\ud800\"",
        b"\"\\udc00\"",
        b"\"\\ud800\\u0041\"",
        b"\"\x01\"",
        b"\"\xff\"",
        b"\"\xc0\x80\"",
        b"\"\xed\xa0\x80\"",
        b"\xef\xbb\xbf{}",
    ];
    for text in refused {
        assert!(!validate(text), "accepted {:?}", text);
        assert!(parse(text).is_err(), "parse accepted {:?}", text);
    }
}

#[test]
fn deep_nesting_parses_and_drops() {
    let depth = 200_000;
    let mut text = Vec::with_capacity(2 * depth);
    for _ in 0..depth {
        text.push(b'[');
    }
    for _ in 0..depth {
        text.push(b']');
    }
    assert!(validate(&text));
    let v = parse(&text).unwrap();
    let mut levels = 0;
    let mut at = &v;
    while let Some(items) = at.as_array() {
        levels += 1;
        if items.is_empty() {
            break;
        }
        at = &items[0];
    }
    assert!(levels == depth, "{} levels", levels);
    drop(v);
}

#[test]
fn python_strings_escape_what_python_does() {
    let mut out = Vec::new();
    py_dumps_str(b"\x08\x0c\x1f\x7f\xff \xc3\xa9", &mut out);
    assert!(out.as_slice() == &b"\"\\b\\f\\u001f\x7f\xff \xc3\xa9\""[..]);
}

#[test]
fn write_string_replaces_what_is_not_utf8() {
    let cases: [(&[u8], &str); 6] = [
        (&b"a\"b\\c\n\r\t"[..], "\"a\\\"b\\\\c\\n\\r\\t\""),
        (&b"\x01\x08\x1f\x7f"[..], "\"\\u0001\\u0008\\u001f\\u007f\""),
        (&b"\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80"[..], "\"\u{e9}\u{20ac}\u{1F600}\""),
        (&b"\xff"[..], "\"\u{FFFD}\""),
        // A cut sequence: its lead, then a byte that leads nothing.
        (&b"\xe2\x82"[..], "\"\u{FFFD}\u{FFFD}\""),
        // A surrogate half is no character.
        (&b"\xed\xa0\x80x"[..], "\"\u{FFFD}\u{FFFD}\u{FFFD}x\""),
    ];
    for (text, want) in cases {
        let mut out = Vec::new();
        write_string(&mut out, text);
        assert!(out.as_slice() == want.as_bytes(), "{:?} gave {:?}", text, out);
    }
}

#[test]
fn values_have_the_kinds_they_were_written_as() {
    let v = parse(b"[null, true, false, \"s\", 1, [], {}]").unwrap();
    let items = v.as_array().unwrap();
    assert!(matches!(items[0], Value::Null));
    assert!(matches!(items[1], Value::Bool(true)));
    assert!(matches!(items[2], Value::Bool(false)));
    assert!(items[3].as_str() == Some("s"));
    assert!(items[4].as_i64() == Some(1));
    assert!(items[5].as_array().map(|a| a.len()) == Some(0));
    assert!(items[6].as_object().map(|o| o.is_empty()) == Some(true));
}

#[test]
fn fixed_rounds_the_fewest_digits_as_zig_does() {
    // (value, precision, what Zig 0.17.1's `{d:.N}` writes): Zig rounds the fewest digits half up, so 0.95 is 1.0
    // where Rust's `{:.1}` writes 0.9, and an exact tie of the fewest digits goes to the even one (51.601562).
    let singles: [(f32, usize, &str); 5] = [
        (f32::from_bits(0x424e6800), 6, "51.601562"),
        (1876.78125, 4, "1876.7812"),
        (f32::from_bits(0xc0701cac), 4, "-3.7518"),
        (-0.0, 1, "-0.0"),
        (f32::NAN, 2, "nan"),
    ];
    for (x, prec, want) in singles {
        let got = fixed32(x, prec);
        assert!(got.as_str() == want, "fixed32({:e}, {}) gave {}, want {}", x, prec, got, want);
    }
    let doubles: [(f64, usize, &str); 12] = [
        (f64::from_bits(0x42eeeeeec9ebb684), 3, "272092458081716.120"),
        (2.5, 0, "3"),
        (0.5, 0, "1"),
        (0.00006, 4, "0.0001"),
        (0.00004, 4, "0.0000"),
        (9.99995, 4, "10.0000"),
        (0.0, 4, "0.0000"),
        (123.0, 0, "123"),
        (1e-7, 6, "0.000000"),
        (1e20, 1, "100000000000000000000.0"),
        (0.95, 1, "1.0"),
        (f64::NEG_INFINITY, 1, "-inf"),
    ];
    for (x, prec, want) in doubles {
        let got = fixed64(x, prec);
        assert!(got.as_str() == want, "fixed64({:e}, {}) gave {}, want {}", x, prec, got, want);
    }
}
