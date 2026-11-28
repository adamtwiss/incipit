// Attack tables: leapers, table-indexed sliders, zobrist keys.
//
// Sliders share one table holding a block of 2^bits entries per square, where
// bits is the number of squares in the square's occupancy mask. Where PEXT is
// fast the block is indexed by PEXT of the occupancy; elsewhere (AMD Zen 1/2,
// where PEXT is microcoded, and arm64) by a magic multiply. The order within a
// block differs between the two, so the table is filled for the scheme chosen
// at start-up; the attack sets are the same.
#[cfg(target_feature = "bmi2")]
use std::arch::x86_64::_pext_u64;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

struct SlideTable(UnsafeCell<[u64; 107648]>);
// Safe: written once inside `init()` via `Once::call_once` before any lookup.
unsafe impl Sync for SlideTable {}

/// Slider tables indexed by PEXT (set once by init, before any lookup).
static USE_PEXT: AtomicBool = AtomicBool::new(false);
static SLIDE: SlideTable = SlideTable(UnsafeCell::new([0; 107648]));

struct SliderMeta {
    r_mask: [u64; 64],
    b_mask: [u64; 64],
    r_off: [usize; 64],
    b_off: [usize; 64],
    r_shift: [u8; 64],
    b_shift: [u8; 64],
}

struct Zobrist {
    piece: [[u64; 64]; 12],
    castle: [u64; 16],
    ep: [u64; 8],
    stm: u64,
    /// Chess960: which rook a castling right belongs to, by right (white king /
    /// queen side, black king / queen side) and rook square. Zero for the
    /// classical squares, so standard-chess hashes are unchanged.
    crook: [[u64; 64]; 4],
}

pub const FILE_A: u64 = 0x0101010101010101;
pub const FILE_H: u64 = FILE_A << 7;
pub const RANK_1: u64 = 0xff;
pub const RANK_3: u64 = 0xff << 16;
pub const RANK_6: u64 = 0xff << 40;
pub const RANK_8: u64 = 0xff << 56;

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

const fn slide(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let mut a = 0u64;
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut i = 0;
    while i < dirs.len() {
        let (dr, df) = dirs[i];
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while r >= 0 && r < 8 && f >= 0 && f < 8 {
            let s = (r * 8 + f) as usize;
            a |= 1u64 << s;
            if occ & (1u64 << s) != 0 {
                break;
            }
            r += dr;
            f += df;
        }
        i += 1;
    }
    a
}

const fn slide_mask(sq: usize, dirs: &[(i32, i32)]) -> u64 {
    let mut a = 0u64;
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut i = 0;
    while i < dirs.len() {
        let (dr, df) = dirs[i];
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while r + dr >= 0 && r + dr < 8 && f + df >= 0 && f + df < 8 {
            a |= 1u64 << (r * 8 + f);
            r += dr;
            f += df;
        }
        i += 1;
    }
    a
}

struct Rng(u64);
impl Rng {
    const fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

const fn make_knight() -> [u64; 64] {
    let mut t = [0u64; 64];
    let dirs = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)];
    let mut sq = 0;
    while sq < 64 {
        let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
        let mut n = 0u64;
        let mut i = 0;
        while i < dirs.len() {
            let (rr, ff) = (r + dirs[i].0, f + dirs[i].1);
            if rr >= 0 && rr < 8 && ff >= 0 && ff < 8 {
                n |= 1u64 << (rr * 8 + ff);
            }
            i += 1;
        }
        t[sq] = n;
        sq += 1;
    }
    t
}

const fn make_king() -> [u64; 64] {
    let mut t = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
        let mut k = 0u64;
        let mut dr = -1;
        while dr <= 1 {
            let mut df = -1;
            while df <= 1 {
                if dr != 0 || df != 0 {
                    let (rr, ff) = (r + dr, f + df);
                    if rr >= 0 && rr < 8 && ff >= 0 && ff < 8 {
                        k |= 1u64 << (rr * 8 + ff);
                    }
                }
                df += 1;
            }
            dr += 1;
        }
        t[sq] = k;
        sq += 1;
    }
    t
}

const fn make_pawn_att() -> [[u64; 64]; 2] {
    let mut t = [[0u64; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        t[0][sq] = ((b & !FILE_A) << 7) | ((b & !FILE_H) << 9);
        t[1][sq] = ((b & !FILE_A) >> 9) | ((b & !FILE_H) >> 7);
        sq += 1;
    }
    t
}

const fn make_between() -> [[u64; 64]; 64] {
    let mut t = [[0u64; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let mut b = 0;
        while b < 64 {
            if a != b {
                let ba = 1u64 << b;
                if slide(a, 0, &ROOK_DIRS) & ba != 0 {
                    t[a][b] = slide(a, ba, &ROOK_DIRS) & slide(b, 1u64 << a, &ROOK_DIRS);
                } else if slide(a, 0, &BISHOP_DIRS) & ba != 0 {
                    t[a][b] = slide(a, ba, &BISHOP_DIRS) & slide(b, 1u64 << a, &BISHOP_DIRS);
                }
            }
            b += 1;
        }
        a += 1;
    }
    t
}

const fn make_slider_meta() -> SliderMeta {
    let mut m = SliderMeta {
        r_mask: [0; 64],
        b_mask: [0; 64],
        r_off: [0; 64],
        b_off: [0; 64],
        r_shift: [0; 64],
        b_shift: [0; 64],
    };
    let mut off = 0usize;
    let mut sq = 0;
    while sq < 64 {
        let mask = slide_mask(sq, &ROOK_DIRS);
        m.r_off[sq] = off;
        m.r_mask[sq] = mask;
        m.r_shift[sq] = (64 - mask.count_ones()) as u8;
        off += 1 << mask.count_ones();
        sq += 1;
    }
    let mut sq = 0;
    while sq < 64 {
        let mask = slide_mask(sq, &BISHOP_DIRS);
        m.b_off[sq] = off;
        m.b_mask[sq] = mask;
        m.b_shift[sq] = (64 - mask.count_ones()) as u8;
        off += 1 << mask.count_ones();
        sq += 1;
    }
    assert!(off == 107648);
    m
}

const fn make_zobrist() -> Zobrist {
    let mut z = Zobrist { piece: [[0; 64]; 12], castle: [0; 16], ep: [0; 8], stm: 0, crook: [[0; 64]; 4] };
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut p = 0;
    while p < 12 {
        let mut s = 0;
        while s < 64 {
            z.piece[p][s] = rng.next();
            s += 1;
        }
        p += 1;
    }
    let ck = [rng.next(), rng.next(), rng.next(), rng.next()];
    let mut c = 0;
    while c < 16 {
        let mut i = 0;
        while i < 4 {
            if c & (1 << i) != 0 {
                z.castle[c] ^= ck[i];
            }
            i += 1;
        }
        c += 1;
    }
    let mut f = 0;
    while f < 8 {
        z.ep[f] = rng.next();
        f += 1;
    }
    z.stm = rng.next();
    let mut r = 0;
    while r < 4 {
        let mut sq = 0;
        while sq < 64 {
            z.crook[r][sq] = rng.next();
            sq += 1;
        }
        r += 1;
    }
    z.crook[0][7] = 0;
    z.crook[1][0] = 0;
    z.crook[2][63] = 0;
    z.crook[3][56] = 0;
    z
}

static KNIGHT: [u64; 64] = make_knight();
static KING: [u64; 64] = make_king();
static PAWN_ATT: [[u64; 64]; 2] = make_pawn_att();
static BETWEEN: [[u64; 64]; 64] = make_between();
static SM: SliderMeta = make_slider_meta();
static ZOB: Zobrist = make_zobrist();

// Magic multipliers for the non-BMI2 index, one per square, found by the
// `find_magics` test below (Incipit's own random search); baked in so that
// startup doesn't repeat the search. Unused with BMI2.
const R_MAGIC: [u64; 64] = [
    0x0280041040008021,
    0x0440042000401000,
    0x0080086002d00080,
    0x4080041002080080,
    0x2700080004100700,
    0x510001003400a802,
    0x0080088042002500,
    0x0200020484002443,
    0x0208800040008420,
    0x3048401005200040,
    0x0400801004802000,
    0x8002004200082010,
    0x1002000812000420,
    0x0244800200040080,
    0x000100a10042000c,
    0x2843000880510002,
    0x0280208000400080,
    0x1004484001a01002,
    0x2002410010200100,
    0x0401010008100060,
    0x0201808004022800,
    0x040081800a002400,
    0x8200040010030208,
    0x000012000048a104,
    0xc011843080044000,
    0x2200400080806000,
    0x000a150100412000,
    0x0001890100100024,
    0x2820050100080010,
    0x00000200802c0080,
    0x004b490400082210,
    0x002000820000d104,
    0x0104400080800030,
    0x2410016002404000,
    0x04a0021000802180,
    0x0088080280801000,
    0x4108080080800c00,
    0x0290020080800400,
    0x0802000c02000148,
    0x4300628042000104,
    0x0000450080030020,
    0x480060095000c001,
    0x08200100c1310020,
    0x0120700008008080,
    0x0201004800050030,
    0x1242009810020004,
    0x1063020108540090,
    0x0000024311a20004,
    0x0004400080042080,
    0x0000200840100240,
    0x0900e00100124100,
    0x0100080080100080,
    0x0989080080140080,
    0x0208120080040080,
    0x2204820830010400,
    0x2012040105804600,
    0x8240130123820042,
    0x0408400104802011,
    0x4044200211000941,
    0x0800100049000421,
    0x1122012030940802,
    0x201100081400d201,
    0x0040501208408504,
    0x000112270084004a,
];
const B_MAGIC: [u64; 64] = [
    0x1020182080888e00,
    0x0402088a04004082,
    0x000c190202010400,
    0x8094040184008000,
    0x0084042001050040,
    0x0082411040040820,
    0x0245028220200028,
    0x0002004402051101,
    0x404020041058810c,
    0x80000a0408020840,
    0x0040100100650a20,
    0x2220881610402210,
    0x82041c0422200060,
    0x008080900c200400,
    0x004000c602202004,
    0x0020004208030801,
    0x002002124c411800,
    0x3010002024888080,
    0x00080010002025a0,
    0x0008000404123101,
    0x8124000206110010,
    0x01041022010c0104,
    0x5006020402020200,
    0x0080200a03110808,
    0x905040c0240d0402,
    0x0881200004089212,
    0x080048000c042400,
    0x29a1080184004010,
    0x0224840100802000,
    0x0010006001008809,
    0x4004010004210500,
    0x0000808803240401,
    0x1012200500101000,
    0x1068481868422600,
    0x0004084800040821,
    0x2000420084080080,
    0x20a0450040040040,
    0x0004110200040888,
    0x01410a0182040c25,
    0x4008940100414130,
    0x000210108800c451,
    0x200888015000880a,
    0x0018501090040800,
    0x0008430c24000800,
    0x0800510122000c00,
    0x005020480c200040,
    0x04a0240114480600,
    0x0010188109010040,
    0x4183008220200080,
    0x80c1444208200020,
    0x0002390088040442,
    0x0500000142020108,
    0x0980204008221411,
    0x0001600202620000,
    0x22a00204010c0070,
    0x200808080640c007,
    0x0003008550080400,
    0x0000006608040410,
    0x08288002aa111010,
    0x1200000004842400,
    0x0000080070211880,
    0x09401804100e0600,
    0x1200092230222602,
    0x07d4491003010104,
];

/// Index of occupancy `occ` within a square's block of the slider table.
#[inline(always)]
fn index(occ: u64, mask: u64, magic: u64, shift: u8) -> usize {
    #[cfg(target_feature = "bmi2")]
    if USE_PEXT.load(Ordering::Relaxed) {
        return unsafe { _pext_u64(occ, mask) as usize };
    }
    ((occ & mask).wrapping_mul(magic) >> shift) as usize
}

/// Whether to index the slider tables with PEXT: BMI2 is there and PEXT is
/// fast, i.e. not an AMD Zen 1/2 (family 17h), where it is microcoded and
/// slower than a magic multiply. INCIPIT_PEXT=0 or 1 overrides the choice
/// (for testing both paths on one machine).
pub fn pext_wanted() -> bool {
    #[cfg(target_feature = "bmi2")]
    {
        if let Ok(v) = std::env::var("INCIPIT_PEXT") {
            return v != "0";
        }
        use std::arch::x86_64::__cpuid;
        #[allow(unused_unsafe)]
        let v = unsafe { __cpuid(0) };
        let amd = (v.ebx, v.edx, v.ecx) == (0x6874_7541, 0x6974_6e65, 0x444d_4163);
        #[allow(unused_unsafe)]
        let f = unsafe { __cpuid(1) }.eax;
        let family = ((f >> 8) & 0xf) + if (f >> 8) & 0xf == 0xf { (f >> 20) & 0xff } else { 0 };
        !(amd && family < 0x19)
    }
    #[cfg(not(target_feature = "bmi2"))]
    false
}

/// The slider indexing in use: "pext" or "magic".
pub fn slider_indexing() -> &'static str {
    if USE_PEXT.load(Ordering::Relaxed) {
        "pext"
    } else {
        "magic"
    }
}

/// Fills square sq's block of SLIDE at `off` with the attacks for every
/// subset of its mask. Attack sets are never empty, so a non-zero slot holding
/// different attacks means the index collides (a bad magic).
unsafe fn init_slider(sq: usize, dirs: &[(i32, i32)], off: usize, mask: u64, shift: u8, magic: u64) {
    let block = SLIDE.0.get().cast::<u64>().add(off);
    let mut occ = 0u64;
    loop {
        let a = slide(sq, occ, dirs);
        let slot = block.add(index(occ, mask, magic, shift));
        assert!(*slot == 0 || *slot == a, "slider magic for square {} collides", sq);
        *slot = a;
        occ = occ.wrapping_sub(mask) & mask;
        if occ == 0 {
            return;
        }
    }
}

/// Builds the slider attack tables once; later calls (e.g. from tests running in
/// parallel) wait for the first to finish and then do nothing, so the tables
/// are never written while another thread reads them.
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(init_tables);
}

fn init_tables() {
    USE_PEXT.store(pext_wanted(), Ordering::Relaxed);
    unsafe {
        for sq in 0..64usize {
            init_slider(sq, &ROOK_DIRS, SM.r_off[sq], SM.r_mask[sq], SM.r_shift[sq], R_MAGIC[sq]);
            init_slider(sq, &BISHOP_DIRS, SM.b_off[sq], SM.b_mask[sq], SM.b_shift[sq], B_MAGIC[sq]);
        }
    }
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    unsafe { *SLIDE.0.get().cast::<u64>().add(SM.r_off[sq] + index(occ, SM.r_mask[sq], R_MAGIC[sq], SM.r_shift[sq])) }
}
#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    unsafe { *SLIDE.0.get().cast::<u64>().add(SM.b_off[sq] + index(occ, SM.b_mask[sq], B_MAGIC[sq], SM.b_shift[sq])) }
}
#[inline(always)]
pub fn knight_attacks(sq: usize) -> u64 {
    KNIGHT[sq]
}
#[inline(always)]
pub fn king_attacks(sq: usize) -> u64 {
    KING[sq]
}
#[inline(always)]
pub fn pawn_attacks(c: usize, sq: usize) -> u64 {
    PAWN_ATT[c][sq]
}
#[inline(always)]
pub fn between(a: usize, b: usize) -> u64 {
    BETWEEN[a][b]
}
#[inline(always)]
pub fn zob_piece(pc: usize, sq: usize) -> u64 {
    ZOB.piece[pc][sq]
}
#[inline(always)]
pub fn zob_castle(c: u8) -> u64 {
    ZOB.castle[c as usize]
}
#[inline(always)]
pub fn zob_crook(right: usize, sq: usize) -> u64 {
    ZOB.crook[right][sq]
}
#[inline(always)]
pub fn zob_ep(f: usize) -> u64 {
    ZOB.ep[f]
}
#[inline(always)]
pub fn zob_stm() -> u64 {
    ZOB.stm
}

#[inline(always)]
pub fn lsb(b: u64) -> usize {
    b.trailing_zeros() as usize
}

pub struct Bits(pub u64);
impl Iterator for Bits {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            None
        } else {
            let s = self.0.trailing_zeros() as usize;
            self.0 &= self.0 - 1;
            Some(s)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random search for a magic that fits square sq's occupancy subsets into
    /// 2^bits slots: sparse random candidates are tried until every subset
    /// lands in its own slot or one already holding the same attacks.
    fn find_magic(sq: usize, dirs: &[(i32, i32)], rng: &mut Rng) -> u64 {
        let mask = slide_mask(sq, dirs);
        let bits = mask.count_ones();
        let shift = (64 - bits) as u8;
        let mut table = vec![0u64; 1 << bits];
        'next: loop {
            let magic = rng.next() & rng.next() & rng.next();
            table.fill(0);
            let mut occ = 0u64;
            loop {
                let a = slide(sq, occ, dirs);
                let slot = &mut table[((occ & mask).wrapping_mul(magic) >> shift) as usize];
                if *slot != 0 && *slot != a {
                    continue 'next;
                }
                *slot = a;
                occ = occ.wrapping_sub(mask) & mask;
                if occ == 0 {
                    return magic;
                }
            }
        }
    }

    /// Prints R_MAGIC and B_MAGIC. Regenerate them (e.g. after changing the
    /// masks) with `cargo test --release find_magics -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn find_magics() {
        let mut rng = Rng(0xD1B54A32D192ED03);
        for (name, dirs) in [("R_MAGIC", &ROOK_DIRS), ("B_MAGIC", &BISHOP_DIRS)] {
            println!("const {}: [u64; 64] = [", name);
            for sq in 0..64 {
                println!("    0x{:016x},", find_magic(sq, dirs, &mut rng));
            }
            println!("];");
        }
    }

    /// Table lookups agree with a direct ray walk for random occupancies
    /// (checks the PEXT or magic indexing, whichever the build uses).
    #[test]
    fn slider_tables() {
        init();
        let mut rng = Rng(0x2545F4914F6CDD1D);
        for sq in 0..64 {
            for _ in 0..500 {
                let occ = rng.next() & rng.next();
                assert_eq!(rook_attacks(sq, occ), slide(sq, occ, &ROOK_DIRS), "rook sq {} occ {:x}", sq, occ);
                assert_eq!(bishop_attacks(sq, occ), slide(sq, occ, &BISHOP_DIRS), "bishop sq {} occ {:x}", sq, occ);
            }
        }
    }
}
