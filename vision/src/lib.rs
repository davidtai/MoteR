//! Images on a system without the macOS image decoder: the vision tower is not loaded, and a request with a picture
//! is told so. Ported from mote's src/vision_none.zig, which is what mote builds on Linux: its src/vision.zig decodes
//! with ImageIO and runs the tower on Metal kernels (kernels/vis_*.metal) that have no CUDA source. The names are
//! those of vision.zig, so the server calls one surface whichever it gets.
//!
//! What differs from mote:
//! - `load` takes the device by value and the kernels by `&mut` (mote's `*Kernels`), and gives the tower by value.
//! - `embed` takes no allocator: `Rows::rows` is an owned `Vec`.

use cuda::Device;
use kernels::Kernels;

/// What vision.zig's `embed` can fail with that the callers tell apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoVisionTower,
    OutOfMemory,
    GpuCommandFailed,
}

/// An image's rows for the trunk, `gh * gw` of them, row by row of the grid.
pub struct Rows {
    pub gh: u32,
    pub gw: u32,
    pub rows: Vec<f32>,
}

/// The vision tower. On this system there is none, so no value of it is ever made.
pub struct Tower {
    _none: (),
}

impl Tower {
    /// The tower of the mmproj at `path`, for a trunk `width` wide: on this system, always `NoVisionTower`.
    pub fn load(_dev: Device, _ker: &mut Kernels, _path: &str, _width: usize) -> Result<Tower, Error> {
        Err(Error::NoVisionTower)
    }

    /// The image in `bytes` as the trunk's rows: on this system, always `NoVisionTower`.
    pub fn embed(&self, _bytes: &[u8]) -> Result<Rows, Error> {
        Err(Error::NoVisionTower)
    }
}
