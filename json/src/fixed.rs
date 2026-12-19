//! Zig's `{d:.N}` of a float: std.fmt's `render` in decimal mode with a precision (Zig 0.17.1, std/fmt/float.zig).
//!
//! Zig rounds the fewest digits that give the float back, and not the float itself: it keeps them to one place
//! past the precision, then rounds that place half up. Rust's `{:.N}` rounds the float's exact value. So the two
//! differ where the fewest digits end in a 5 at the place past the precision (Zig's -3.75175 of an f32 is -3.7518,
//! and Rust's -3.7517). mote printed log-probabilities (`moter logits`, the API's `logprob`), speeds and sizes so.
//!
//! The fewest digits are `shortest32` and `shortest64`, which `py_float` takes too. They start from Rust's `{:e}`,
//! which gives them for the value's own type. Where two of the fewest digits are as near to the float as each
//! other (its exact value ends in a 5 one place past them, as 51.6015625 of an f32 does), Rattle's `{:e}` takes
//! the upper one. Zig's Ryu and Python's repr take the even one (51.601562), so these do too.

/// `x` as Zig's `{d:.prec}` writes an f32.
pub fn fixed32(x: f32, prec: usize) -> String {
    if x.is_nan() || x.is_infinite() {
        return special(x.is_sign_negative(), x.is_nan());
    }
    let (mantissa, exponent) = shortest32(x.abs());
    layout(x.is_sign_negative(), mantissa, exponent, prec)
}

/// `x` as Zig's `{d:.prec}` writes an f64.
pub fn fixed64(x: f64, prec: usize) -> String {
    if x.is_nan() || x.is_infinite() {
        return special(x.is_sign_negative(), x.is_nan());
    }
    let (mantissa, exponent) = shortest64(x.abs());
    layout(x.is_sign_negative(), mantissa, exponent, prec)
}

/// The fewest digits that give a finite `x >= 0` back as an f32, ties to the even one: an integer and the power
/// of ten of its last digit. Zig's `binaryToDecimal` of an f32.
pub fn shortest32(x: f32) -> (u64, i32) {
    let (digits, exponent) = sci_digits(&format!("{:e}", x));
    let bits = x.to_bits();
    let e = (bits >> 23) & 0xff;
    let f = (bits & 0x7fffff) as u64;
    let (m, q) = if e == 0 { (f, -149) } else { (f | (1 << 23), e as i32 - 150) };
    to_even(digits, exponent, m, q, |d: u64, k: i32| format!("{}e{}", d, k).parse::<f32>() == Ok(x))
}

/// `shortest32` of an f64: Zig's `binaryToDecimal` of an f64, and the digits of Python's `repr`.
pub fn shortest64(x: f64) -> (u64, i32) {
    let (digits, exponent) = sci_digits(&format!("{:e}", x));
    let bits = x.to_bits();
    let e = (bits >> 52) & 0x7ff;
    let f = bits & 0xfffffffffffff;
    let (m, q) = if e == 0 { (f, -1074) } else { (f | (1 << 52), e as i32 - 1075) };
    to_even(digits, exponent, m, q, |d: u64, k: i32| format!("{}e{}", d, k).parse::<f64>() == Ok(x))
}

/// `digits` times 10^`exponent` are the fewest digits of the float m 2^q. If its last digit is odd and the float
/// lies just halfway between it and a neighbour that also gives the float back, the neighbour, which is even.
fn to_even<F: Fn(u64, i32) -> bool>(digits: u64, exponent: i32, m: u64, q: i32, gives_back: F) -> (u64, i32) {
    if digits % 2 == 0 || m == 0 {
        return (digits, exponent);
    }
    let mut m = m;
    let mut q = q;
    while m % 2 == 0 {
        m /= 2;
        q += 1;
    }
    // The halfway points, 10 digits -+ 5, at one place further.
    let below = (digits - 1, 10 * digits - 5);
    let above = (digits + 1, 10 * digits + 5);
    for (neighbour, half) in [below, above] {
        if exactly(m, q, half, exponent - 1) && gives_back(neighbour, exponent) {
            let mut d = neighbour;
            let mut k = exponent;
            while d % 10 == 0 && d != 0 {
                d /= 10;
                k += 1;
            }
            return (d, k);
        }
    }
    (digits, exponent)
}

/// Whether m 2^q = t 10^k, for odd m and odd t: then q = k, and m = t 5^k or m 5^-k = t.
fn exactly(m: u64, q: i32, t: u64, k: i32) -> bool {
    if q != k {
        return false;
    }
    let (mut v, goal, times) = if k >= 0 { (t as u128, m as u128, k) } else { (m as u128, t as u128, -k) };
    for _ in 0..times {
        v *= 5;
        if v > goal {
            return false;
        }
    }
    v == goal
}

/// float.zig `copySpecialStr`.
fn special(negative: bool, nan: bool) -> String {
    let mut text = String::new();
    if negative {
        text.push('-');
    }
    text.push_str(if nan { "nan" } else { "inf" });
    text
}

/// The digits of `d[.ddd]e[-]x` as one integer, and the power of ten of its last digit.
fn sci_digits(sci: &str) -> (u64, i32) {
    let bytes = sci.as_bytes();
    let mut mantissa: u64 = 0;
    let mut digits: i32 = 0;
    let mut at = 0;
    while at < bytes.len() && bytes[at] != b'e' {
        if bytes[at] != b'.' {
            mantissa = mantissa * 10 + (bytes[at] - b'0') as u64;
            digits += 1;
        }
        at += 1;
    }
    let exp: i32 = match sci[at + 1..].parse::<i32>() {
        Ok(exp) => exp,
        Err(_) => 0,
    };
    (mantissa, exp - (digits - 1))
}

/// float.zig `decimalLength`: the digits of `v`, 1 for 0.
fn decimal_length(v: u64) -> i32 {
    let mut n = 1;
    let mut rest = v / 10;
    while rest != 0 {
        n += 1;
        rest /= 10;
    }
    n
}

/// float.zig `isPowerOf10`: 0, 10, 100 and so on (not 1).
fn is_power_of_10(v: u64) -> bool {
    let mut n = v;
    while n != 0 {
        if n % 10 != 0 {
            return false;
        }
        n /= 10;
    }
    true
}

/// float.zig `round` in decimal mode, then `formatDecimal`'s layout, for `mantissa` times 10^`exponent`.
fn layout(negative: bool, mantissa: u64, exponent: i32, prec: usize) -> String {
    let mut output = mantissa;
    let mut exp = exponent;
    let olength = decimal_length(output);
    let p = prec as i32;
    let round_digit = if exp > 0 {
        (olength - 1) + p + exp
    } else if p + olength > -exp {
        p + olength + exp
    } else {
        0
    };
    if round_digit < olength {
        for _ in round_digit + 1..olength {
            output /= 10;
            exp += 1;
        }
        if output % 10 >= 5 {
            output /= 10;
            output += 1;
            exp += 1;
            if is_power_of_10(output) {
                output /= 10;
                exp += 1;
            }
        }
    }

    let digits = output.to_string();
    let olength = digits.len() as i32;
    let mut text = String::new();
    if negative {
        text.push('-');
    }
    let dp_offset = exp + olength;
    if dp_offset <= 0 {
        // 0.000001234
        text.push_str("0.");
        let dp_index = text.len();
        for _ in 0..-dp_offset {
            text.push('0');
        }
        text.push_str(&digits);
        let written = text.len() - dp_index;
        for _ in written..prec {
            text.push('0');
        }
        text.truncate(dp_index + prec - if prec == 0 { 1 } else { 0 });
    } else if dp_offset >= olength {
        // 123456000
        text.push_str(&digits);
        for _ in 0..dp_offset - olength {
            text.push('0');
        }
        if prec != 0 {
            text.push('.');
            for _ in 0..prec {
                text.push('0');
            }
        }
    } else {
        // 12345.6789
        let dp = dp_offset as usize;
        text.push_str(&digits[..dp]);
        text.push('.');
        let dp_index = text.len();
        text.push_str(&digits[dp..]);
        let written = digits.len() - dp;
        for _ in written..prec {
            text.push('0');
        }
        text.truncate(dp_index + prec - if prec == 0 { 1 } else { 0 });
    }
    text
}
