//! Launches as mote made them, for a kernel with no stated footprint: nothing checks what it touches. This module
//! is unproved (cuda/BUILD.bazel): its launch's import, `unstated_launch`, has no condition that a proof could meet,
//! since it would need the kernel's footprint. Only unproved crates call it (//model's forward); a launch of a
//! pipeline with a footprint goes to `dispatch_within`, which is proved. TRUST.md lists the kernels on each path.

use std::ffi::c_uint;

use crate::{dim, fail, Commands, Dptr, Launch};

unsafe extern "C" {
    #[link_name = "moter_cu_launch"]
    fn unstated_launch(
        function: usize,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        stream: usize,
        args: &[Dptr],
        need: &[u64; 16],
        room: &[u64; 16],
        grid: &[u64; 3],
        most: &[u64; 3],
        rows: u64,
    ) -> i32;
}

impl Commands {
    /// `groups` blocks of `group` threads each, per axis, at a control block whose row count is at most `rows`:
    /// `dispatch_within` if the pipeline has a footprint.
    pub fn dispatch(&mut self, groups: [usize; 3], group: [usize; 3], rows: u64) {
        if self.footprint.is_some() {
            self.dispatch_within(groups, group, rows);
            return;
        }
        self.start_timing();
        let (args, n) = self.args();
        let r = unsafe {
            unstated_launch(
                self.func.0,
                dim(groups[0]),
                dim(groups[1]),
                dim(groups[2]),
                dim(group[0]),
                dim(group[1]),
                dim(group[2]),
                self.stream.0,
                &args[..n],
                &[0; 16],
                &self.room,
                &[0; 3],
                &[0; 3],
                rows,
            )
        };
        if r != 0 {
            fail("launch", r);
            self.refused();
        }
    }

    /// `dispatch` of `l` with no control block.
    pub fn launch(&mut self, l: &Launch) {
        self.set_pipeline(l.pipeline);
        self.dispatch(l.groups, l.group, 0);
    }
}
