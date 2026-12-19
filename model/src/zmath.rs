//! mote's float math, bit for bit as Zig 0.17.1 computes it: `@cos` and `@sin` on an f32 (compiler_rt's `cosf` and
//! `sinf`, from musl), `@exp` on an f32 and an f64 (compiler_rt's `expf` and `exp`, from musl), `@log` on an f64
//! (compiler_rt's `log`, ARM's optimized routines) and `std.math.pow(f32, ..)` (Go's algorithm, over `expf`,
//! compiler_rt's `logf` and `std.math.ldexp`).
//!
//! Rattle's own `cos`, `sin`, `exp` and `powf` round correctly, and musl's are within an ulp, so the two differ in
//! the last bit now and then: rope's frequencies at 13 of 32 places and its angles at 275 of 640,000 for this model.
//! Such a bit moves an expert's routing or a QSA pick somewhere in the trunk, and then the greedy reply. The f64
//! pair makes a log-sum-exp, whose last bit shows in the 4th decimal of a log-probability. So the port computes
//! these as mote does. Each step is the Zig source's, in its order: Rattle doesn't fuse a multiply and
//! an add, and neither does Zig's strict float mode.
//!
//! The constants are the bits that Zig gives compiler_rt's literals, and log's tables are log.zig's, as bits.

/// `cosf(x)`, compiler_rt's cos.zig `cos_f32`.
pub fn cos(x: f32) -> f32 {
    let mut ix = x.to_bits();
    let sign = ix >> 31 != 0;
    ix &= 0x7fffffff;
    let xd = x as f64;

    if ix <= 0x3f490fda {
        // |x| ~<= pi/4
        if ix < 0x39800000 {
            // |x| < 2**-12
            return 1.0;
        }
        return cosdf(xd);
    }
    if ix <= 0x407b53d1 {
        // |x| ~<= 5*pi/4
        if ix > 0x4016cbe3 {
            // |x| ~> 3*pi/4
            return -cosdf(if sign { xd + pio2(2) } else { xd - pio2(2) });
        }
        return if sign { sindf(xd + pio2(1)) } else { sindf(pio2(1) - xd) };
    }
    if ix <= 0x40e231d5 {
        // |x| ~<= 9*pi/4
        if ix > 0x40afeddf {
            // |x| ~> 7*pi/4
            return cosdf(if sign { xd + pio2(4) } else { xd - pio2(4) });
        }
        return if sign { sindf(-xd - pio2(3)) } else { sindf(xd - pio2(3)) };
    }
    if ix >= 0x7f800000 {
        // cos(Inf or NaN) is NaN
        return x - x;
    }
    let (n, y) = match rem_pio2f(x) {
        Some(reduced) => reduced,
        // Past 2^28 pi/2 musl reduces with rem_pio2_large, which isn't ported: no position of the context comes
        // near it (an angle is at most the position).
        None => return x.cos(),
    };
    match n & 3 {
        0 => cosdf(y),
        1 => sindf(-y),
        2 => -cosdf(y),
        _ => sindf(y),
    }
}

/// `sinf(x)`, compiler_rt's sin.zig `sin_f32`.
pub fn sin(x: f32) -> f32 {
    let mut ix = x.to_bits();
    let sign = ix >> 31 != 0;
    ix &= 0x7fffffff;
    let xd = x as f64;

    if ix <= 0x3f490fda {
        // |x| ~<= pi/4
        if ix < 0x39800000 {
            // |x| < 2**-12
            return x;
        }
        return sindf(xd);
    }
    if ix <= 0x407b53d1 {
        // |x| ~<= 5*pi/4
        if ix <= 0x4016cbe3 {
            // |x| ~<= 3pi/4
            return if sign { -cosdf(xd + pio2(1)) } else { cosdf(xd - pio2(1)) };
        }
        return sindf(if sign { -(xd + pio2(2)) } else { -(xd - pio2(2)) });
    }
    if ix <= 0x40e231d5 {
        // |x| ~<= 9*pi/4
        if ix <= 0x40afeddf {
            // |x| ~<= 7*pi/4
            return if sign { cosdf(xd + pio2(3)) } else { -cosdf(xd - pio2(3)) };
        }
        return sindf(if sign { xd + pio2(4) } else { xd - pio2(4) });
    }
    if ix >= 0x7f800000 {
        // sin(Inf or NaN) is NaN
        return x - x;
    }
    let (n, y) = match rem_pio2f(x) {
        Some(reduced) => reduced,
        None => return x.sin(),
    };
    match n & 3 {
        0 => sindf(y),
        1 => cosdf(y),
        2 => sindf(-y),
        _ => -cosdf(y),
    }
}

/// `k` pi/2 rounded to an f64, for k from 1 to 4 (`1.0 * math.pi / 2.0` and so on).
fn pio2(k: u32) -> f64 {
    f64::from_bits(match k {
        1 => 0x3ff921fb54442d18,
        2 => 0x400921fb54442d18,
        3 => 0x4012d97c7f3321d2,
        _ => 0x401921fb54442d18,
    })
}

/// trig.zig `cosdf`: |cos(x) - c(x)| < 2**-34.1 on [-pi/4, pi/4].
fn cosdf(x: f64) -> f32 {
    let c0 = f64::from_bits(0xbfdffffffd0c5e81);
    let c1 = f64::from_bits(0x3fa55553e1053a42);
    let c2 = f64::from_bits(0xbf56c087e80f1e27);
    let c3 = f64::from_bits(0x3ef99342e0ee5069);
    let z = x * x;
    let w = z * z;
    let r = c2 + z * c3;
    (((1.0 + z * c0) + w * c1) + (w * z) * r) as f32
}

/// trig.zig `sindf`: |sin(x)/x - s(x)| < 2**-37.5 on [-pi/4, pi/4].
fn sindf(x: f64) -> f32 {
    let s1 = f64::from_bits(0xbfc5555554cbac77);
    let s2 = f64::from_bits(0x3f811110896efbb2);
    let s3 = f64::from_bits(0xbf2a00f9e2cae774);
    let s4 = f64::from_bits(0x3ec6cd878c3b46a7);
    let z = x * x;
    let w = z * z;
    let r = s3 + z * s4;
    let s = z * x;
    ((x + s * (s1 + z * s2)) + s * w * r) as f32
}

/// rem_pio2f.zig: x rem pi/2 as an f64, and the quadrant. `None` past 2^28 pi/2 (and for Inf or NaN), where musl
/// takes rem_pio2_large.
fn rem_pio2f(x: f32) -> Option<(i32, f64)> {
    let toint = f64::from_bits(0x4338000000000000);
    let pio4 = f64::from_bits(0x3fe921fb60000000);
    let invpio2 = f64::from_bits(0x3fe45f306dc9c883);
    let pio2_1 = f64::from_bits(0x3ff921fb50000000);
    let pio2_1t = f64::from_bits(0x3e5110b4611a6263);
    let ix = x.to_bits() & 0x7fffffff;
    if ix >= 0x4dc90fdb {
        return None;
    }
    let xd = x as f64;
    // A specialized rint() gives fn.
    let mut f = xd * invpio2 + toint - toint;
    let mut n = f as i32;
    let mut y = xd - f * pio2_1 - f * pio2_1t;
    if y < -pio4 {
        n -= 1;
        f -= 1.0;
        y = xd - f * pio2_1 - f * pio2_1t;
    } else if y > pio4 {
        n += 1;
        f += 1.0;
        y = xd - f * pio2_1 - f * pio2_1t;
    }
    Some((n, y))
}

/// `expf(x)`, compiler_rt's exp.zig `exp_f32`.
pub fn exp(x_: f32) -> f32 {
    let half: [f32; 2] = [0.5, -0.5];
    let ln2hi = f32::from_bits(0x3f317200);
    let ln2lo = f32::from_bits(0x35bfbe8e);
    let invln2 = f32::from_bits(0x3fb8aa3b);
    let p1 = f32::from_bits(0x3e2aaa8f);
    let p2 = f32::from_bits(0xbb355215);

    let mut x = x_;
    let mut hx = x.to_bits();
    let sign = (hx >> 31) as usize;
    hx &= 0x7fffffff;

    if x.is_nan() {
        return x;
    }
    // |x| >= -87.33655 or nan
    if hx >= 0x42aeac50 {
        if hx > 0x7f800000 {
            return x;
        }
        // x >= 88.722839
        if hx >= 0x42b17218 && sign == 0 {
            return x * f32::from_bits(0x7f000000);
        }
        // x <= -103.972084
        if sign != 0 && hx >= 0x42cff1b5 {
            return 0.0;
        }
    }

    let k: i32;
    let hi: f32;
    let lo: f32;
    if hx > 0x3eb17218 {
        // |x| > 0.5 * ln2
        if hx > 0x3f851592 {
            // |x| > 1.5 * ln2
            k = (invln2 * x + half[sign]) as i32;
        } else {
            k = 1 - sign as i32 - sign as i32;
        }
        let fk = k as f32;
        hi = x - fk * ln2hi;
        lo = fk * ln2lo;
        x = hi - lo;
    } else if hx > 0x39000000 {
        // |x| > 2^(-14)
        k = 0;
        hi = x;
        lo = 0.0;
    } else {
        return 1.0 + x;
    }

    let xx = x * x;
    let c = x - xx * (p1 + xx * p2);
    let y = 1.0 + (x * c / (2.0 - c) - lo + hi);
    if k == 0 {
        y
    } else {
        ldexp(y, k)
    }
}

/// `logf(x)`, compiler_rt's log.zig `log_f32`.
fn log(x_: f32) -> f32 {
    let ln2_hi = f32::from_bits(0x3f317180);
    let ln2_lo = f32::from_bits(0x3717f7d1);
    let lg1 = f32::from_bits(0x3f2aaaaa);
    let lg2 = f32::from_bits(0x3eccce13);
    let lg3 = f32::from_bits(0x3e91e9ee);
    let lg4 = f32::from_bits(0x3e789e26);

    let mut x = x_;
    let mut ix = x.to_bits();
    let mut k: i32 = 0;

    if ix < 0x00800000 || ix >> 31 != 0 {
        // x < 2^(-126)
        if ix << 1 == 0 {
            // log(+-0) = -inf
            return -1.0 / (x * x);
        }
        if ix >> 31 != 0 {
            // log(-#) = nan
            return (x - x) / 0.0;
        }
        // subnormal, scale x
        k -= 25;
        x *= f32::from_bits(0x4c000000);
        ix = x.to_bits();
    } else if ix >= 0x7f800000 {
        return x;
    } else if ix == 0x3f800000 {
        return 0.0;
    }

    // x into [sqrt(2) / 2, sqrt(2)]
    ix = ix.wrapping_add(0x3f800000 - 0x3f3504f3);
    k += (ix >> 23) as i32 - 0x7f;
    ix = (ix & 0x007fffff) + 0x3f3504f3;
    x = f32::from_bits(ix);

    let f = x - 1.0;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * (lg2 + w * lg4);
    let t2 = z * (lg1 + w * lg3);
    let r = t2 + t1;
    let hfsq = 0.5 * f * f;
    let dk = k as f32;
    s * (hfsq + r) + dk * ln2_lo - hfsq + f + dk * ln2_hi
}

/// `std.math.ldexp(x, n)` on an f32: x * 2^n, with Zig's rounding of a subnormal result.
fn ldexp(x: f32, n: i32) -> f32 {
    let repr = x.to_bits();
    let sign_bit = repr & 0x80000000;
    if x.is_nan() || x.is_infinite() {
        return x;
    }
    let mut exponent = ((repr << 1) >> 24) as i32;
    if exponent == 0 {
        exponent += 8 - (repr << 1).leading_zeros() as i32;
    }
    let max_biased_exponent = 254;
    let mantissa_mask: u32 = (1 << 23) - 1;
    if n >= 0 {
        if n > max_biased_exponent - exponent {
            return f32::from_bits(0x7f800000 | sign_bit);
        } else if exponent + n <= 0 {
            return f32::from_bits((repr << n as u32) | sign_bit);
        } else if exponent <= 0 {
            let mut result = ((n + exponent) as u32) << 23;
            result |= (repr << (1 - exponent) as u32) & mantissa_mask;
            return f32::from_bits(result | sign_bit);
        }
        return f32::from_bits(repr + ((n as u32) << 23));
    }
    if n <= -exponent {
        if n < -(23 + exponent) {
            return f32::from_bits(sign_bit);
        }
        let shift = if -n < -(exponent + n) + 1 { -n } else { -(exponent + n) + 1 } as u32;
        let exact_tie = repr.trailing_zeros() == shift - 1;
        let mut result = repr & mantissa_mask;
        result |= (if exponent > 0 { 1u32 } else { 0 }) << 23;
        result >>= shift - 1;
        result = ((result + 1) >> 1) & !(if exact_tie { 1u32 } else { 0 });
        return f32::from_bits(result | sign_bit);
    }
    f32::from_bits(repr - (((-n) as u32) << 23))
}

/// `std.math.frexp` on a finite, nonzero f32: x = significand * 2^exponent, the significand in [0.5, 1).
fn frexp(x: f32) -> (f32, i32) {
    let v = x.to_bits();
    let m = v & 0x007fffff;
    let e = (v >> 23) & 0xff;
    if e == 0 {
        // subnormal
        let offset = (m << 9).leading_zeros() as i32;
        let shift = offset + 1;
        let bits = (v & 0x80000000) | (126 << 23) | ((m << shift as u32) & 0x007fffff);
        return (f32::from_bits(bits), -126 - offset);
    }
    (f32::from_bits((v & 0x807fffff) | (126 << 23)), e as i32 - 126)
}

/// Whether `y` is an odd integer (pow.zig `isOddInteger`).
fn is_odd_integer(y: f64) -> bool {
    if y.abs() >= 9007199254740992.0 {
        return false;
    }
    let ipart = y.trunc();
    y - ipart == 0.0 && (ipart as i64) & 1 == 1
}

/// `std.math.pow(f32, x, y)`, Zig's port of Go's `math.Pow`.
pub fn pow(x: f32, y: f32) -> f32 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    if y == 1.0 {
        return x;
    }
    if x == 0.0 {
        let odd = is_odd_integer(y as f64);
        if y < 0.0 {
            return if odd { f32::INFINITY.copysign(x) } else { f32::INFINITY };
        }
        return if odd { x } else { 0.0 };
    }
    if y.is_infinite() {
        if x == -1.0 {
            return 1.0;
        }
        return if (x.abs() < 1.0) == (y > 0.0) { 0.0 } else { f32::INFINITY };
    }
    if x.is_infinite() {
        if x < 0.0 {
            return pow(1.0 / x, -y);
        }
        if y < 0.0 {
            return 0.0;
        }
        if y > 0.0 {
            return f32::INFINITY;
        }
    }
    if y == 0.5 {
        return x.sqrt();
    }
    if y == -0.5 {
        return 1.0 / x.sqrt();
    }

    let ay = y.abs();
    let mut yi = ay.trunc();
    let mut yf = ay - yi;
    if yf != 0.0 && x < 0.0 {
        return f32::NAN;
    }
    if yi >= 2147483648.0 {
        // yi is a large even int, so the result is always positive and the sign of x doesn't matter.
        return exp(y * log(x.abs()));
    }

    // a = a1 * 2^ae
    let mut a1: f32 = 1.0;
    let mut ae: i32 = 0;
    // a *= x^yf
    if yf != 0.0 {
        if yf > 0.5 {
            yf -= 1.0;
            yi += 1.0;
        }
        a1 = exp(yf * log(x));
    }
    // a *= x^yi
    let (mut x1, mut xe) = frexp(x);
    let mut i = yi as i32;
    while i != 0 {
        let overflow_shift = 9;
        if xe < -(1 << overflow_shift) || (1 << overflow_shift) < xe {
            ae += xe;
            break;
        }
        if i & 1 == 1 {
            a1 *= x1;
            ae += xe;
        }
        x1 *= x1;
        xe <<= 1;
        if x1 < 0.5 {
            x1 += x1;
            xe -= 1;
        }
        i >>= 1;
    }
    // a *= a1 * 2^ae
    if y < 0.0 {
        a1 = 1.0 / a1;
        ae = -ae;
    }
    ldexp(a1, ae)
}

/// `exp(x)` on an f64, compiler_rt's exp.zig `exp_f64`.
pub fn exp64(x_: f64) -> f64 {
    let half: [f64; 2] = [0.5, -0.5];
    let ln2hi: f64 = 6.93147180369123816490e-01;
    let ln2lo: f64 = 1.90821492927058770002e-10;
    let invln2: f64 = 1.44269504088896338700e+00;
    let p1: f64 = 1.66666666666666019037e-01;
    let p2: f64 = -2.77777777770155933842e-03;
    let p3: f64 = 6.61375632143793436117e-05;
    let p4: f64 = -1.65339022054652515390e-06;
    let p5: f64 = 4.13813679705723846039e-08;

    let mut x = x_;
    let mut hx = x.to_bits() >> 32;
    let sign = (hx >> 31) as usize;
    hx &= 0x7fffffff;
    if x.is_nan() {
        return x;
    }
    // |x| >= 708.39 or nan
    if hx >= 0x4086232b {
        if hx > 0x7ff00000 {
            return x;
        }
        if x > 709.782712893383973096 {
            return f64::INFINITY;
        }
        if x < -745.13321910194110842 {
            return 0.0;
        }
    }
    let k: i32;
    let hi: f64;
    let lo: f64;
    if hx > 0x3fd62e42 {
        // |x| > 0.5 * ln2
        if hx > 0x3ff0a2b2 {
            // |x| >= 1.5 * ln2
            k = (invln2 * x + half[sign]) as i32;
        } else {
            k = 1 - sign as i32 - sign as i32;
        }
        let dk = k as f64;
        hi = x - dk * ln2hi;
        lo = dk * ln2lo;
        x = hi - lo;
    } else if hx > 0x3e300000 {
        // |x| > 2^(-28)
        k = 0;
        hi = x;
        lo = 0.0;
    } else {
        return 1.0 + x;
    }
    let xx = x * x;
    let c = x - xx * (p1 + xx * (p2 + xx * (p3 + xx * (p4 + xx * p5))));
    let y = 1.0 + (x * c / (2.0 - c) - lo + hi);
    if k == 0 {
        y
    } else {
        ldexp64(y, k)
    }
}

/// `std.math.ldexp(x, n)` on an f64.
fn ldexp64(x: f64, n: i32) -> f64 {
    let repr = x.to_bits();
    let sign_bit = repr & 0x8000000000000000;
    if x.is_nan() || x.is_infinite() {
        return x;
    }
    let mut exponent = ((repr << 1) >> 53) as i32;
    if exponent == 0 {
        exponent += 11 - (repr << 1).leading_zeros() as i32;
    }
    let max_biased_exponent = 2046;
    let mantissa_mask: u64 = (1 << 52) - 1;
    if n >= 0 {
        if n > max_biased_exponent - exponent {
            return f64::from_bits(0x7ff0000000000000 | sign_bit);
        } else if exponent + n <= 0 {
            return f64::from_bits((repr << n as u32) | sign_bit);
        } else if exponent <= 0 {
            let mut result = ((n + exponent) as u64) << 52;
            result |= (repr << (1 - exponent) as u32) & mantissa_mask;
            return f64::from_bits(result | sign_bit);
        }
        return f64::from_bits(repr + ((n as u64) << 52));
    }
    if n <= -exponent {
        if n < -(52 + exponent) {
            return f64::from_bits(sign_bit);
        }
        let shift = if -n < -(exponent + n) + 1 { -n } else { -(exponent + n) + 1 } as u32;
        let exact_tie = repr.trailing_zeros() == shift - 1;
        let mut result = repr & mantissa_mask;
        result |= (if exponent > 0 { 1u64 } else { 0 }) << 52;
        result >>= shift - 1;
        result = ((result + 1) >> 1) & !(if exact_tie { 1u64 } else { 0 });
        return f64::from_bits(result | sign_bit);
    }
    f64::from_bits(repr - (((-n) as u64) << 52))
}

/// `log(x)` on an f64, compiler_rt's log.zig `log_f64` (ARM's optimized routines, without fma).
pub fn log64(x: f64) -> f64 {
    let p = |i: usize| f64::from_bits(POLY[i]);
    let q = |i: usize| f64::from_bits(POLY1[i]);
    let mut ix = x.to_bits() as i64;
    let lo_bound = 0.9375f64.to_bits() as i64;
    let hi_bound = 1.064697265625f64.to_bits() as i64;
    if lo_bound <= ix && ix < hi_bound {
        if ix == 1.0f64.to_bits() as i64 {
            return 0.0;
        }
        let r = x - 1.0;
        let r2 = r * r;
        let r3 = r * r2;
        let y = r3
            * (q(1) + r * q(2) + r2 * q(3)
                + r3 * (q(4) + r * q(5) + r2 * q(6) + r3 * (q(7) + r * q(8) + r2 * q(9) + r3 * q(10))));
        let mut w = r * 134217728.0;
        let rhi = r + w - w;
        let rlo = r - rhi;
        w = rhi * rhi * q(0);
        let hi = r + w;
        let lo = r - hi + w + q(0) * rlo * (rhi + r);
        return y + lo + hi;
    }
    let top = (ix as u64) >> 48;
    if top < 0x0010 || 0x7ff0 <= top {
        if ix << 1 == 0 {
            return -1.0 / (x * x);
        }
        if ix == f64::INFINITY.to_bits() as i64 {
            return x;
        }
        if top & 0x8000 != 0 || top & 0x7ff0 == 0x7ff0 {
            return (x - x) / 0.0;
        }
        ix = (x * 4503599627370496.0).to_bits() as i64 - (52i64 << 52);
    }
    let tmp = ix - 0x3fe6000000000000;
    let i = ((tmp >> 45) & 0x7f) as usize;
    let k = tmp >> 52;
    let iz = ix - (k << 52);
    let invc = f64::from_bits(TAB[i].0);
    let logc = f64::from_bits(TAB[i].1);
    let z = f64::from_bits(iz as u64);
    let r = (z - f64::from_bits(TAB2[i].0) - f64::from_bits(TAB2[i].1)) * invc;
    let kd = k as f64;
    let w = kd * f64::from_bits(LN2HI) + logc;
    let hi = w + r;
    let lo = w - hi + r + kd * f64::from_bits(LN2LO);
    let r2 = r * r;
    lo + r2 * p(0) + r * r2 * (p(1) + r * p(2) + r2 * (p(3) + r * p(4))) + hi
}

/// log.zig `log_f64`'s `poly1`, as bits.
static POLY1: [u64; 11] = [0xbfe0000000000000, 0x3fd5555555555577, 0xbfcffffffffffdcb, 0x3fc999999995dd0c, 0xbfc55555556745a7, 0x3fc24924a344de30, 0xbfbfffffa4423d65, 0x3fbc7184282ad6ca, 0xbfb999eb43b068ff, 0x3fb78182f7afd085, 0xbfb5521375d145cd];
/// log.zig `log_f64`'s `poly`, as bits.
static POLY: [u64; 5] = [0xbfe0000000000001, 0x3fd555555551305b, 0xbfcfffffffeb4590, 0x3fc999b324f10111, 0xbfc55575e506c89f];
/// log.zig `log_f64`'s `tab`: (invc, logc), as bits.
static TAB: [(u64, u64); 128] = [
    (0x3ff734f0c3e0de9f, 0xbfd7cc7f79e69000),
    (0x3ff713786a2ce91f, 0xbfd76feec20d0000),
    (0x3ff6f26008fab5a0, 0xbfd713e31351e000),
    (0x3ff6d1a61f138c7d, 0xbfd6b85b38287800),
    (0x3ff6b1490bc5b4d1, 0xbfd65d5590807800),
    (0x3ff69147332f0cba, 0xbfd602d076180000),
    (0x3ff6719f18224223, 0xbfd5a8ca86909000),
    (0x3ff6524f99a51ed9, 0xbfd54f4356035000),
    (0x3ff63356aa8f24c4, 0xbfd4f637c36b4000),
    (0x3ff614b36b9ddc14, 0xbfd49da7fda85000),
    (0x3ff5f66452c65c4c, 0xbfd445923989a800),
    (0x3ff5d867b5912c4f, 0xbfd3edf439b0b800),
    (0x3ff5babccb5b90de, 0xbfd396ce448f7000),
    (0x3ff59d61f2d91a78, 0xbfd3401e17bda000),
    (0x3ff5805612465687, 0xbfd2e9e2ef468000),
    (0x3ff56397cee76bd3, 0xbfd2941b3830e000),
    (0x3ff54725e2a77f93, 0xbfd23ec58cda8800),
    (0x3ff52aff42064583, 0xbfd1e9e129279000),
    (0x3ff50f22dbb2bddf, 0xbfd1956d2b48f800),
    (0x3ff4f38f4734ded7, 0xbfd141679ab9f800),
    (0x3ff4d843cfde2840, 0xbfd0edd094ef9800),
    (0x3ff4bd3ec078a3c8, 0xbfd09aa518db1000),
    (0x3ff4a27fc3e0258a, 0xbfd047e65263b800),
    (0x3ff4880524d48434, 0xbfcfeb224586f000),
    (0x3ff46dce1b192d0b, 0xbfcf474a7517b000),
    (0x3ff453d9d3391854, 0xbfcea4443d103000),
    (0x3ff43a2744b4845a, 0xbfce020d44e9b000),
    (0x3ff420b54115f8fb, 0xbfcd60a22977f000),
    (0x3ff40782da3ef4b1, 0xbfccc00104959000),
    (0x3ff3ee8f5d57fe8f, 0xbfcc202956891000),
    (0x3ff3d5d9a00b4ce9, 0xbfcb81178d811000),
    (0x3ff3bd60c010c12b, 0xbfcae2c9ccd3d000),
    (0x3ff3a5242b75dab8, 0xbfca45402e129000),
    (0x3ff38d22cd9fd002, 0xbfc9a877681df000),
    (0x3ff3755bc5847a1c, 0xbfc90c6d69483000),
    (0x3ff35dce49ad36e2, 0xbfc87120a645c000),
    (0x3ff34679984dd440, 0xbfc7d68fb4143000),
    (0x3ff32f5cceffcb24, 0xbfc73cb83c627000),
    (0x3ff3187775a10d49, 0xbfc6a39a9b376000),
    (0x3ff301c8373e3990, 0xbfc60b3154b7a000),
    (0x3ff2eb4ebb95f841, 0xbfc5737d76243000),
    (0x3ff2d50a0219a9d1, 0xbfc4dc7b8fc23000),
    (0x3ff2bef9a8b7fd2a, 0xbfc4462c51d20000),
    (0x3ff2a91c7a0c1bab, 0xbfc3b08abc830000),
    (0x3ff293726014b530, 0xbfc31b996b490000),
    (0x3ff27dfa5757a1f5, 0xbfc2875490a44000),
    (0x3ff268b39b1d3bbf, 0xbfc1f3b9f879a000),
    (0x3ff2539d838ff5bd, 0xbfc160c8252ca000),
    (0x3ff23eb7aac9083b, 0xbfc0ce7f57f72000),
    (0x3ff22a012ba940b6, 0xbfc03cdc49fea000),
    (0x3ff2157996cc4132, 0xbfbf57bdbc4b8000),
    (0x3ff201201dd2fc9b, 0xbfbe370896404000),
    (0x3ff1ecf4494d480b, 0xbfbd17983ef94000),
    (0x3ff1d8f5528f6569, 0xbfbbf9674ed8a000),
    (0x3ff1c52311577e7c, 0xbfbadc79202f6000),
    (0x3ff1b17c74cb26e9, 0xbfb9c0c3e7288000),
    (0x3ff19e010c2c1ab6, 0xbfb8a646b372c000),
    (0x3ff18ab07bb670bd, 0xbfb78d01b3ac0000),
    (0x3ff1778a25efbcb6, 0xbfb674f145380000),
    (0x3ff1648d354c31da, 0xbfb55e0e6d878000),
    (0x3ff151b990275fdd, 0xbfb4485cdea1e000),
    (0x3ff13f0ea432d24c, 0xbfb333d94d6aa000),
    (0x3ff12c8b7210f9da, 0xbfb22079f8c56000),
    (0x3ff11a3028ecb531, 0xbfb10e4698622000),
    (0x3ff107fbda8434af, 0xbfaffa6c6ad20000),
    (0x3ff0f5ee0f4e6bb3, 0xbfadda8d4a774000),
    (0x3ff0e4065d2a9fce, 0xbfabbcece4850000),
    (0x3ff0d244632ca521, 0xbfa9a1894012c000),
    (0x3ff0c0a77ce2981a, 0xbfa788583302c000),
    (0x3ff0af2f83c636d1, 0xbfa5715e67d68000),
    (0x3ff09ddb98a01339, 0xbfa35c8a49658000),
    (0x3ff08cabaf52e7df, 0xbfa149e364154000),
    (0x3ff07b9f2f4e28fb, 0xbf9e72c082eb8000),
    (0x3ff06ab58c358f19, 0xbf9a55f152528000),
    (0x3ff059eea5ecf92c, 0xbf963d62cf818000),
    (0x3ff04949cdd12c90, 0xbf9228fb8caa0000),
    (0x3ff038c6c6f0ada9, 0xbf8c317b20f90000),
    (0x3ff02865137932a9, 0xbf8419355daa0000),
    (0x3ff0182427ea7348, 0xbf781203c2ec0000),
    (0x3ff008040614b195, 0xbf60040979240000),
    (0x3fefe01ff726fa1a, 0x3f6feff384900000),
    (0x3fefa11cc261ea74, 0x3f87dc41353d0000),
    (0x3fef6310b081992e, 0x3f93cea3c4c28000),
    (0x3fef25f63ceeadcd, 0x3f9b9fc114890000),
    (0x3feee9c8039113e7, 0x3fa1b0d8ce110000),
    (0x3feeae8078cbb1ab, 0x3fa58a5bd001c000),
    (0x3fee741aa29d0c9b, 0x3fa95c8340d88000),
    (0x3fee3a91830a99b5, 0x3fad276aef578000),
    (0x3fee01e009609a56, 0x3fb07598e598c000),
    (0x3fedca01e577bb98, 0x3fb253f5e30d2000),
    (0x3fed92f20b7c9103, 0x3fb42edd8b380000),
    (0x3fed5cac66fb5cce, 0x3fb606598757c000),
    (0x3fed272caa5ede9d, 0x3fb7da76356a0000),
    (0x3fecf26e3e6b2ccd, 0x3fb9ab434e1c6000),
    (0x3fecbe6da2a77902, 0x3fbb78c7bb0d6000),
    (0x3fec8b266d37086d, 0x3fbd431332e72000),
    (0x3fec5894bd5d5804, 0x3fbf0a3171de6000),
    (0x3fec26b533bb9f8c, 0x3fc067152b914000),
    (0x3febf583eeece73f, 0x3fc147858292b000),
    (0x3febc4fd75db96c1, 0x3fc2266ecdca3000),
    (0x3feb951e0c864a28, 0x3fc303d7a6c55000),
    (0x3feb65e2c5ef3e2c, 0x3fc3dfc33c331000),
    (0x3feb374867c9888b, 0x3fc4ba366b7a8000),
    (0x3feb094b211d304a, 0x3fc5933928d1f000),
    (0x3feadbe885f2ef7e, 0x3fc66acd2418f000),
    (0x3feaaf1d31603da2, 0x3fc740f8ec669000),
    (0x3fea82e63fd358a7, 0x3fc815c0f51af000),
    (0x3fea5740ef09738b, 0x3fc8e92954f68000),
    (0x3fea2c2a90ab4b27, 0x3fc9bb3602f84000),
    (0x3fea01a01393f2d1, 0x3fca8bed1c2c0000),
    (0x3fe9d79f24db3c1b, 0x3fcb5b515c01d000),
    (0x3fe9ae2505c7b190, 0x3fcc2967ccbcc000),
    (0x3fe9852ef297ce2f, 0x3fccf635d5486000),
    (0x3fe95cbaeea44b75, 0x3fcdc1bd3446c000),
    (0x3fe934c69de74838, 0x3fce8c01b8cfe000),
    (0x3fe90d4f2f6752e6, 0x3fcf5509c0179000),
    (0x3fe8e6528effd79d, 0x3fd00e6c121fb800),
    (0x3fe8bfce9fcc007c, 0x3fd071b80e93d000),
    (0x3fe899c0dabec30e, 0x3fd0d46b9e867000),
    (0x3fe87427aa2317fb, 0x3fd13687334bd000),
    (0x3fe84f00acb39a08, 0x3fd1980d67234800),
    (0x3fe82a49e8653e55, 0x3fd1f8ffe0cc8000),
    (0x3fe8060195f40260, 0x3fd2595fd7636800),
    (0x3fe7e22563e0a329, 0x3fd2b9300914a800),
    (0x3fe7beb377dcb5ad, 0x3fd3187210436000),
    (0x3fe79baa679725c2, 0x3fd377266dec1800),
    (0x3fe77907f2170657, 0x3fd3d54ffbaf3000),
    (0x3fe756cadbd6130c, 0x3fd432eee32fe000),
];
/// log.zig `log_f64`'s `tab2`: (chi, clo), as bits.
static TAB2: [(u64, u64); 128] = [
    (0x3fe61000014fb66b, 0x3c7e026c91425b3c),
    (0x3fe63000034db495, 0x3c8dbfea48005d41),
    (0x3fe650000d94d478, 0x3c8e7fa786d6a5b7),
    (0x3fe67000074e6fad, 0x3c61fcea6b54254c),
    (0x3fe68ffffedf0fae, 0xbc7c7e274c590efd),
    (0x3fe6b0000763c5bc, 0xbc8ac16848dcda01),
    (0x3fe6d0001e5cc1f6, 0x3c833f1c9d499311),
    (0x3fe6efffeb05f63e, 0xbc7e80041ae22d53),
    (0x3fe710000e869780, 0x3c7bff6671097952),
    (0x3fe72ffffc67e912, 0x3c8c00e226bd8724),
    (0x3fe74fffdf81116a, 0xbc6e02916ef101d2),
    (0x3fe770000f679c90, 0xbc67fc71cd549c74),
    (0x3fe78ffffa7ec835, 0x3c81bec19ef50483),
    (0x3fe7affffe20c2e6, 0xbc707e1729cc6465),
    (0x3fe7cfffed3fc900, 0xbc808072087b8b1c),
    (0x3fe7efffe9261a76, 0x3c8dc0286d9df9ae),
    (0x3fe81000049ca3e8, 0x3c897fd251e54c33),
    (0x3fe8300017932c8f, 0xbc8afee9b630f381),
    (0x3fe850000633739c, 0x3c89bfbf6b6535bc),
    (0x3fe87000204289c6, 0xbc8bbf65f3117b75),
    (0x3fe88fffebf57904, 0xbc89006ea23dcb57),
    (0x3fe8b00022bc04df, 0xbc7d00df38e04b0a),
    (0x3fe8cfffe50c1b8a, 0xbc88007146ff9f05),
    (0x3fe8effffc918e43, 0x3c83817bd07a7038),
    (0x3fe910001efa5fc7, 0x3c893e9176dfb403),
    (0x3fe9300013467bb9, 0x3c7f804e4b980276),
    (0x3fe94fffe6ee076f, 0xbc8f7ef0d9ff622e),
    (0x3fe96fffde3c12d1, 0xbc7082aa962638ba),
    (0x3fe98ffff4458a0d, 0xbc87801b9164a8ef),
    (0x3fe9afffdd982e3e, 0xbc8740e08a5a9337),
    (0x3fe9cfffed49fb66, 0x3c3fce08c19be000),
    (0x3fe9f00020f19c51, 0xbc8a3faa27885b0a),
    (0x3fea10001145b006, 0x3c74ff489958da56),
    (0x3fea300007bbf6fa, 0x3c8cbeab8a2b6d18),
    (0x3fea500010971d79, 0x3c88fecadd787930),
    (0x3fea70001df52e48, 0xbc8f41763dd8abdb),
    (0x3fea90001c593352, 0xbc8ebf0284c27612),
    (0x3feab0002a4f3e4b, 0xbc69fd043cff3f5f),
    (0x3feacfffd7ae1ed1, 0xbc823ee7129070b4),
    (0x3feaefffee510478, 0x3c6a063ee00edea3),
    (0x3feb0fffdb650d5b, 0x3c5a06c8381f0ab9),
    (0x3feb2ffffeaaca57, 0xbc79011e74233c1d),
    (0x3feb4fffd995badc, 0xbc79ff1068862a9f),
    (0x3feb7000249e659c, 0x3c8aff45d0864f3e),
    (0x3feb8ffff9871640, 0x3c7cfe7796c2c3f9),
    (0x3febafffd204cb4f, 0xbc63ff27eef22bc4),
    (0x3febcfffd2415c45, 0xbc6cffb7ee3bea21),
    (0x3febeffff86309df, 0xbc814103972e0b5c),
    (0x3fec0fffe1b57653, 0x3c8bc16494b76a19),
    (0x3fec2ffff1fa57e3, 0xbc64feef8d30c6ed),
    (0x3fec4fffdcbfe424, 0xbc843f68bcec4775),
    (0x3fec6fffed54b9f7, 0x3c847ea3f053e0ec),
    (0x3fec8fffeb998fd5, 0x3c7383068df992f1),
    (0x3fecb0002125219a, 0xbc68fd8e64180e04),
    (0x3feccfffdd94469c, 0x3c8e7ebe1cc7ea72),
    (0x3fecefffeafdc476, 0x3c8ebe39ad9f88fe),
    (0x3fed1000169af82b, 0x3c757d91a8b95a71),
    (0x3fed30000d0ff71d, 0x3c89c1906970c7da),
    (0x3fed4fffea790fc4, 0xbc580e37c558fe0c),
    (0x3fed70002edc87e5, 0xbc7f80d64dc10f44),
    (0x3fed900021dc82aa, 0xbc747c8f94fd5c5c),
    (0x3fedafffd86b0283, 0x3c8c7f1dc521617e),
    (0x3fedd000296c4739, 0x3c88019eb2ffb153),
    (0x3fedefffe54490f5, 0x3c6e00d2c652cc89),
    (0x3fee0fffcdabf694, 0xbc7f8340202d69d2),
    (0x3fee2fffdb52c8dd, 0x3c7b00c1ca1b0864),
    (0x3fee4ffff24216ef, 0x3c72ffa8b094ab51),
    (0x3fee6fffe88a5e11, 0xbc57f673b1efbe59),
    (0x3fee9000119eff0d, 0xbc84808d5e0bc801),
    (0x3feeafffdfa51744, 0x3c780006d54320b5),
    (0x3feed0001a127fa1, 0xbc5002f860565c92),
    (0x3feef00007babcc4, 0xbc8540445d35e611),
    (0x3fef0ffff57a8d02, 0xbc4ffb3139ef9105),
    (0x3fef30001ee58ac7, 0x3c8a81acf2731155),
    (0x3fef4ffff5823494, 0x3c8a3f41d4d7c743),
    (0x3fef6ffffca94c6b, 0xbc6202f41c987875),
    (0x3fef8fffe1f9c441, 0x3c777dd1f477e74b),
    (0x3fefafffd2e0e37e, 0xbc6f01199a7ca331),
    (0x3fefd0001c77e49e, 0x3c7181ee4bceacb1),
    (0x3fefeffff7e0c331, 0xbc6e05370170875a),
    (0x3ff00ffff465606e, 0xbc8a7ead491c0ada),
    (0x3ff02ffff3867a58, 0xbc977f69c3fcb2e0),
    (0x3ff04ffffdfc0d17, 0x3c97bffe34cb945b),
    (0x3ff0700003cd4d82, 0x3c820083c0e456cb),
    (0x3ff08ffff9f2cbe8, 0xbc6dffdfbe37751a),
    (0x3ff0b000010cda65, 0xbc913f7faee626eb),
    (0x3ff0d00001a4d338, 0x3c807dfa79489ff7),
    (0x3ff0effffadafdfd, 0xbc77040570d66bc0),
    (0x3ff110000bbafd96, 0x3c8e80d4846d0b62),
    (0x3ff12ffffae5f45d, 0x3c9dbffa64fd36ef),
    (0x3ff150000dd59ad9, 0x3c9a0077701250ae),
    (0x3ff170000f21559a, 0x3c8dfdf9e2e3deee),
    (0x3ff18ffffc275426, 0x3c910030dc3b7273),
    (0x3ff1b000123d3c59, 0x3c997f7980030188),
    (0x3ff1cffff8299eb7, 0xbc65f932ab9f8c67),
    (0x3ff1effff48ad400, 0x3c937fbf9da75beb),
    (0x3ff210000c8b86a4, 0x3c9f806b91fd5b22),
    (0x3ff2300003854303, 0x3c93ffc2eb9fbf33),
    (0x3ff24fffffbcf684, 0x3c7601e77e2e2e72),
    (0x3ff26ffff52921d9, 0x3c7ffcbb767f0c61),
    (0x3ff2900014933a3c, 0xbc7202ca3c02412b),
    (0x3ff2b00014556313, 0xbc92808233f21f02),
    (0x3ff2cfffebfe523b, 0xbc88ff7e384fdcf2),
    (0x3ff2f0000bb8ad96, 0xbc85ff51503041c5),
    (0x3ff30ffffb7ae2af, 0xbc810071885e289d),
    (0x3ff32ffffeac5f7f, 0xbc91ff5d3fb7b715),
    (0x3ff350000ca66756, 0x3c957f82228b82bd),
    (0x3ff3700011fbf721, 0x3c8000bac40dd5cc),
    (0x3ff38ffff9592fb9, 0xbc943f9d2db2a751),
    (0x3ff3b00004ddd242, 0x3c857f6b707638e1),
    (0x3ff3cffff5b2c957, 0x3c7a023a10bf1231),
    (0x3ff3efffeab0b418, 0x3c987f6d66b152b0),
    (0x3ff410001532aff4, 0x3c67f8375f198524),
    (0x3ff4300017478b29, 0x3c8301e672dc5143),
    (0x3ff44fffe795b463, 0x3c89ff69b8b2895a),
    (0x3ff46fffe80475e0, 0xbc95c0b19bc2f254),
    (0x3ff48fffef6fc1e7, 0x3c9b4009f23a2a72),
    (0x3ff4afffe5bea704, 0xbc94ffb7bf0d7d45),
    (0x3ff4d000171027de, 0xbc99c06471dc6a3d),
    (0x3ff4f0000ff03ee2, 0x3c977f890b85531c),
    (0x3ff5100012dc4bd1, 0x3c6004657166a436),
    (0x3ff530001605277a, 0xbc96bfcece233209),
    (0x3ff54fffecdb704c, 0xbc8902720505a1d7),
    (0x3ff56fffef5f54a9, 0x3c9bbfe60ec96412),
    (0x3ff5900017e61012, 0x3c887ec581afef90),
    (0x3ff5b00003c93e92, 0xbc9f41080abf0cc0),
    (0x3ff5d0001d4919bc, 0xbc98812afb254729),
    (0x3ff5efffe7b87a89, 0xbc947eb780ed6904),
];
const LN2HI: u64 = 0x3fe62e42fefa3800;
const LN2LO: u64 = 0x3d2ef35793c76730;
