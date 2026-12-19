//! termios and the window's size, for the agent's TUI (mote's tui.zig took them from Zig's `std.c`).

use std::ffi::{c_int, c_ulong};

unsafe extern "C" {
    fn tcgetattr(fd: c_int, t: *mut Termios) -> c_int;
    fn tcsetattr(fd: c_int, when: c_int, t: *const Termios) -> c_int;
    // `ioctl` is variadic: declared once for the one list of arguments that is used.
    #[link_name = "ioctl"]
    fn ioctl_winsize(fd: c_int, request: c_ulong, size: *mut WinSize) -> c_int;
}

const TCSANOW: c_int = 0;
const TIOCGWINSZ: c_ulong = 0x5413;

/// `lflag` bits.
pub const ISIG: u32 = 0o1;
pub const ICANON: u32 = 0o2;
pub const ECHO: u32 = 0o10;
pub const IEXTEN: u32 = 0o100000;
/// `iflag` bits.
pub const ICRNL: u32 = 0o400;
pub const IXON: u32 = 0o2000;
/// Indices of `cc`.
pub const VTIME: usize = 5;
pub const VMIN: usize = 6;

/// glibc's `struct termios` on Linux (60 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Termios {
    pub iflag: u32,
    pub oflag: u32,
    pub cflag: u32,
    pub lflag: u32,
    pub line: u8,
    pub cc: [u8; 32],
    pub ispeed: u32,
    pub ospeed: u32,
}

impl Termios {
    /// The settings of the terminal at `fd`. `None` if it is none.
    pub fn get(fd: c_int) -> Option<Termios> {
        let mut t = Termios { iflag: 0, oflag: 0, cflag: 0, lflag: 0, line: 0, cc: [0; 32], ispeed: 0, ospeed: 0 };
        if unsafe { tcgetattr(fd, &mut t as *mut Termios) } != 0 {
            return None;
        }
        Some(t)
    }

    /// Makes these the settings of the terminal at `fd`, at once.
    pub fn set(&self, fd: c_int) {
        unsafe {
            tcsetattr(fd, TCSANOW, self as *const Termios);
        }
    }
}

/// `struct winsize`.
#[repr(C)]
struct WinSize {
    row: u16,
    col: u16,
    xpixel: u16,
    ypixel: u16,
}

/// The rows and columns of the terminal at `fd`. `None` if the `ioctl` fails.
pub fn window_size(fd: c_int) -> Option<(usize, usize)> {
    let mut ws = WinSize { row: 0, col: 0, xpixel: 0, ypixel: 0 };
    if unsafe { ioctl_winsize(fd, TIOCGWINSZ, &mut ws as *mut WinSize) } != 0 {
        return None;
    }
    Some((ws.row as usize, ws.col as usize))
}
