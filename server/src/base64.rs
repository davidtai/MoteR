//! Base64 as Zig's `std.base64.standard.Decoder` reads it: the standard alphabet, `=` padding required (the length
//! a multiple of 4), the pad only at the end and as long as the last group needs, and no stray bits in it.

fn index(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a') as u32 + 26),
        b'0'..=b'9' => Some((c - b'0') as u32 + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// The bytes that `text` encodes, `None` where Zig's `calcSizeForSlice` or `decode` gave an error.
pub fn decode(text: &[u8]) -> Option<Vec<u8>> {
    if text.len() % 4 != 0 {
        return None;
    }
    let mut out: Vec<u8> = Vec::with_capacity(text.len() / 4 * 3);
    let mut acc: u32 = 0;
    let mut acc_len: u32 = 0;
    let mut leftover: Option<usize> = None;
    for (i, &c) in text.iter().enumerate() {
        let d = match index(c) {
            Some(d) => d,
            None => {
                if c != b'=' {
                    return None;
                }
                leftover = Some(i);
                break;
            }
        };
        acc = ((acc << 6) + d) & 0xfff;
        acc_len += 6;
        if acc_len >= 8 {
            acc_len -= 8;
            out.push((acc >> acc_len) as u8);
        }
    }
    if acc_len > 4 || acc & ((1 << acc_len) - 1) != 0 {
        return None;
    }
    if let Some(at) = leftover {
        let padding_len = acc_len / 2;
        let mut padding_chars: u32 = 0;
        for &c in &text[at..] {
            if c != b'=' {
                return None;
            }
            padding_chars += 1;
        }
        if padding_chars != padding_len {
            return None;
        }
    }
    Some(out)
}
