//! One copy of the network's big tables per host, shared by every engine
//! process using the same weights (the dev and base binaries of a test
//! included), held in 2 MB pages where the host has a hugepage pool.
//!
//! The copy lives in a memfd: hugetlb-backed when the pool can hold it,
//! ordinary shared memory otherwise. Processes find a live copy through a
//! registry file in /dev/shm named by a hash of the bytes, which lists the
//! holders' "pid fd" pairs; a newcomer opens /proc/<pid>/fd/<fd> of any
//! live holder and lists itself in turn. The memfd is freed by the kernel when its last holder
//! exits, so nothing outlives the engines but the tiny registry file.
//!
//! Without a pool, the shmem copy is mapped at a 2 MB-aligned address and
//! collapsed into transparent hugepages where the kernel allows it
//! (MADV_COLLAPSE, Linux 6.1+); otherwise it stays in 4 KB pages.
//!
//! INCIPIT_NETSHM=0 disables this, =4k skips hugepages (for measurement).

#[cfg(target_os = "linux")]
mod imp {
    use std::fs::{File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd};

    extern "C" {
        fn memfd_create(name: *const u8, flags: u32) -> i32;
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn munmap(addr: *mut u8, len: usize) -> i32;
        fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    }
    const MFD_HUGETLB: u32 = 4;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_SHARED: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MAP_FIXED: i32 = 0x10;
    const MAP_ANONYMOUS: i32 = 0x20;
    const PROT_NONE: i32 = 0;
    const MADV_HUGEPAGE: i32 = 14;
    const MADV_COLLAPSE: i32 = 25;
    const MAP_FAILED: *mut u8 = !0usize as *mut u8;
    const HUGE: usize = 2 << 20;

    /// 64-bit hash of the parts, word at a time (about 20 ms for 110 MB).
    fn hash(parts: &[&[u8]]) -> u64 {
        let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
        for p in parts {
            let mut c = p.chunks_exact(8);
            for w in &mut c {
                h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).rotate_left(23).wrapping_mul(0x2127_599b_f432_5c37);
            }
            for &b in c.remainder() {
                h = (h ^ b as u64).wrapping_mul(0x2127_599b_f432_5c37);
            }
            h ^= p.len() as u64;
        }
        h ^ (h >> 29)
    }

    /// Maps `len` bytes (a multiple of 2 MB) of `fd` at a 2 MB-aligned address,
    /// so the copy can be held in whole 2 MB pages.
    fn map(fd: i32, len: usize, write: bool) -> Option<*mut u8> {
        let prot = if write { PROT_READ | PROT_WRITE } else { PROT_READ };
        // SAFETY: reserves `len + HUGE` bytes of fresh address space (no access);
        // MAP_FAILED is checked.
        let r = unsafe { mmap(std::ptr::null_mut(), len + HUGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) };
        if r == MAP_FAILED {
            return None;
        }
        let a = (r as usize).div_ceil(HUGE) * HUGE;
        // SAFETY: [a, a + len) lies inside the reservation [r, r + len + HUGE),
        // so MAP_FIXED replaces only our own reservation; the unused head and
        // tail of it are released after, and on failure the whole of it.
        unsafe {
            let p = mmap(a as *mut u8, len, prot, MAP_SHARED | MAP_FIXED, fd, 0);
            if p == MAP_FAILED {
                munmap(r, len + HUGE);
                return None;
            }
            if a > r as usize {
                munmap(r, a - r as usize);
            }
            let tail = r as usize + len + HUGE - (a + len);
            if tail > 0 {
                munmap((a + len) as *mut u8, tail);
            }
            Some(p)
        }
    }

    /// Asks for the filled copy at `p` (`len` bytes, 2 MB-aligned) to be held
    /// in transparent hugepages. Best effort: hugetlb copies are already, and
    /// kernels without shmem THP or MADV_COLLAPSE refuse, leaving 4 KB pages.
    fn collapse(p: *mut u8, len: usize) {
        // SAFETY: advice only, on a mapping of ours; it doesn't change contents.
        unsafe {
            madvise(p, len, MADV_HUGEPAGE);
            madvise(p, len, MADV_COLLAPSE);
        }
    }

    /// Opens a live holder's copy named `name` of `len` bytes, if any.
    fn attach(holders: &str, name: &str, len: usize, thp: bool) -> Option<(File, *const u8)> {
        for l in holders.lines() {
            let path = match l.split_once(' ') {
                Some((pid, fd)) => format!("/proc/{}/fd/{}", pid, fd),
                None => continue,
            };
            // The link names the memfd, so a recycled pid or fd is rejected.
            match std::fs::read_link(&path) {
                Ok(t) if t.to_string_lossy().starts_with(&format!("/memfd:{} ", name)) => {}
                _ => continue,
            }
            let Ok(f) = File::open(&path) else { continue };
            if f.metadata().map(|m| m.len() as usize).ok() != Some(len) {
                continue;
            }
            if let Some(p) = map(f.as_raw_fd(), len, false) {
                // Already collapsed by its creator: this maps the 2 MB pages.
                if thp {
                    collapse(p, len);
                }
                return Some((f, p as *const u8));
            }
        }
        None
    }

    /// The shared copy of the parts, laid out back to back with each part
    /// starting on a 2 MB boundary; returns each part's start. None when
    /// disabled or on any failure (the caller keeps its own copy).
    pub fn share(parts: &[&[u8]]) -> Option<Vec<*const u8>> {
        let mode = std::env::var("INCIPIT_NETSHM").unwrap_or_default();
        if mode == "0" {
            return None;
        }
        let offs: Vec<usize> = parts
            .iter()
            .scan(0usize, |o, p| {
                let s = *o;
                *o += p.len().div_ceil(HUGE) * HUGE;
                Some(s)
            })
            .collect();
        let len = offs.last()? + parts.last()?.len().div_ceil(HUGE) * HUGE;
        let name = format!("incipit-net-{:016x}-{}", hash(parts), len);
        let mut reg = OpenOptions::new().read(true).write(true).create(true).open(format!("/dev/shm/{}", name)).ok()?;
        reg.lock().ok()?;
        let mut holders = String::new();
        reg.read_to_string(&mut holders).ok()?;
        let (f, base) = match attach(&holders, &name, len, mode != "4k") {
            Some(x) => x,
            None => {
                let cname = format!("{}\0", name);
                let make = |flags| {
                    // SAFETY: `cname` is NUL-terminated; a negative fd is checked below.
                    let fd = unsafe { memfd_create(cname.as_ptr(), flags) };
                    if fd < 0 {
                        return None;
                    }
                    // SAFETY: `fd` is a new, valid descriptor that nothing else owns.
                    let f = unsafe { File::from_raw_fd(fd) };
                    f.set_len(len as u64).ok()?;
                    // A hugetlb mapping reserves its pages here, or fails.
                    let p = map(f.as_raw_fd(), len, true)?;
                    Some((f, p))
                };
                let huge = if mode == "4k" { None } else { make(MFD_HUGETLB) };
                let pooled = huge.is_some();
                let (f, p) = huge.or_else(|| make(0))?;
                for (part, &o) in parts.iter().zip(&offs) {
                    // SAFETY: `p` maps `len` writable bytes and each part starts at
                    // its offset `o` with `o + part.len() <= len` (offsets round
                    // each part up to 2 MB; `len` covers the last); the source is
                    // a separate buffer, and the registry lock is held.
                    unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), p.add(o), part.len()) };
                }
                if !pooled && mode != "4k" {
                    collapse(p, len);
                }
                // Read-only from here on, as attachers map it: a stray write
                // must fault, not change the net of every engine on the host.
                // SAFETY: our own `len`-byte mapping, filled above.
                unsafe { mprotect(p, len, PROT_READ) };
                (f, p as *const u8)
            }
        };
        // Every holder keeps its fd open for life and lists itself, so the
        // copy stays findable while any holder runs; dead entries are pruned.
        let fd = f.as_raw_fd();
        let mut list: String = holders
            .lines()
            .filter(|l| {
                l.split_once(' ').is_some_and(|(pid, _)| std::path::Path::new(&format!("/proc/{}", pid)).exists())
            })
            .map(|l| format!("{}\n", l))
            .collect();
        list += &format!("{} {}\n", std::process::id(), fd);
        // Written over the old list, then cut to length: a failed write can't
        // leave the registry empty. On failure the copy is released (the fd
        // closes when `f` drops) and the caller keeps its own.
        let written = reg
            .seek(SeekFrom::Start(0))
            .and_then(|_| reg.write_all(list.as_bytes()))
            .and_then(|_| reg.set_len(list.len() as u64));
        if written.is_err() {
            // SAFETY: `base` is the `len`-byte mapping made above, and no pointer
            // into it has been handed out.
            unsafe { munmap(base as *mut u8, len) };
            return None;
        }
        let _ = f.into_raw_fd();
        // SAFETY: every offset is inside the `len`-byte mapping, which stays
        // mapped (and its fd open) for the life of the process.
        Some(offs.iter().map(|&o| unsafe { base.add(o) }).collect())
    }
}

#[cfg(target_os = "linux")]
pub use imp::share;

#[cfg(not(target_os = "linux"))]
pub fn share(_parts: &[&[u8]]) -> Option<Vec<*const u8>> {
    None
}
