// NNUE inference. The architecture is read from the network's header (see
// docs/net-format.md): (768 x king buckets -> H) x 2 perspectives, with
// optional horizontal mirroring, a SCReLU, CReLU or pairwise activation,
// and a material-count output-bucketed output layer, or before it one
// hidden layer of 8 or 16 neurons (int8) and optionally a second one
// (f32), with the dual, linear-skip and pre-activation readout variants
// described there.
use crate::attacks::Bits;

// Every x86-64 kernel below is written with AVX2 intrinsics (the x86-64-v3
// baseline that .cargo/config.toml and the Makefile set); without the
// feature they would still compile but run as function calls, or not run.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
compile_error!("Incipit needs AVX2 on x86-64: build with make, or RUSTFLAGS=\"-C target-cpu=x86-64-v3\"");
use crate::position::*;

/// Largest hidden size the accumulators can hold.
pub const MAX_H: usize = 2048;

/// An accumulator is the bias plus at most 32 piece rows (every piece on
/// the board) and, in nets with pawn pairs, at most MAX_ACTIVE pair rows
/// (rows from `pair_start` on, clamped to i8 at load), summed in i16 with
/// wrapping adds; reject a net where some neuron could wrap, since both the
/// incremental and the refresh path would do so identically and no check
/// would notice.
fn check_ft_range(ftw: &[i16], ftb: &[i16], pair_start: usize) -> Result<(), String> {
    let h = ftb.len();
    let mut piece = vec![0i32; h];
    let mut pair = vec![0i32; h];
    for (i, &w) in ftw.iter().enumerate() {
        let (m, w) = if i < pair_start {
            (&mut piece[i % h], (w as i32).abs())
        } else {
            (&mut pair[i % h], (w as i32).abs().min(127))
        };
        *m = (*m).max(w);
    }
    let pairs = crate::pawnpairs::MAX_ACTIVE as i32;
    for j in 0..h {
        let worst = 32 * piece[j] + pairs * pair[j] + (ftb[j] as i32).abs();
        if worst > i16::MAX as i32 {
            return Err(format!(
                "feature transformer neuron {}: piece weights up to {}, pawn-pair weights up to {} and bias {} can overflow i16",
                j, piece[j], pair[j], ftb[j]
            ));
        }
    }
    Ok(())
}

/// Threat rows add up to threats::MAX_ACTIVE more rows. Games reach about 65
/// active threats (datatools threatstats: max 65 in 39M training positions),
/// so check the sum against a cap of 96 on top of the piece rows: the bound
/// covers every position play produces, not contrived ones.
const THREAT_CAP: i32 = 96;

fn check_thr_range(ftw: &[i16], ftb: &[i16], thr: &[i8]) -> Result<(), String> {
    if thr.is_empty() {
        return Ok(());
    }
    let max16 = |v: &[i16]| v.iter().map(|&x| (x as i32).abs()).max().unwrap_or(0);
    let t = thr.iter().map(|&x| (x as i32).abs()).max().unwrap_or(0);
    let bound = 32 * max16(ftw) + max16(ftb) + THREAT_CAP * t;
    if bound > i16::MAX as i32 {
        return Err(format!("feature transformer with threat rows up to {} can overflow i16 (bound {})", t, bound));
    }
    Ok(())
}

const MAGIC: &[u8; 8] = b"INCPTNET";
const TAG_INPUTS: u16 = 0x0001;
const TAG_KING_BUCKETS: u16 = 0x0002;
const TAG_FT: u16 = 0x0003;
const TAG_OUTPUT_BUCKETS: u16 = 0x0004;
const TAG_LAYER: u16 = 0x0005;
const TAG_QUANT: u16 = 0x0006;
const TAG_LAYER_QUANT: u16 = 0x0007;
/// Queen buckets: a second set of king-bucketed piece rows, used while any
/// queen is on the board (payload: 2).
const TAG_QUEEN_BUCKETS: u16 = 0x0008;
const OPTIONAL: u16 = 0x8000;
const INPUT_PSQ768: u16 = 1;
/// Pawn-pair inputs (src/pawnpairs.rs): shared by every king bucket, so their
/// rows come once, after all the king buckets' rows. Kinds 2, 3 and 4 are
/// pair windows 0, 1 and 2.
const INPUT_PAWN_PAIRS: u16 = 2;
/// Threat inputs (src/threats.rs): kinds 5, 6, 7 are variants 0, 1, 2.
const INPUT_THREATS: u16 = 5;
const ACT_NONE: u8 = 0;
const ACT_CRELU: u8 = 2;
const ACT_SCRELU: u8 = 3;
/// Pairwise CReLU: clamp to [0, QA], then each perspective's first half times
/// its second half (h/2 values per perspective; same QA^2 scale as SCReLU).
const ACT_PAIRWISE: u8 = 4;
const TYPE_I8: u8 = 1;
const TYPE_I16: u8 = 2;
const TYPE_I32: u8 = 3;
const TYPE_F32: u8 = 4;

/// Widest first hidden layer the engine supports (8, 16 or 32 neurons; arrays
/// of this size hold any of them, the kernels use only the first L).
pub const L1_SIZE: usize = 32;
/// Most neurons in the optional second hidden layer.
pub const L2_MAX: usize = 32;
/// The second hidden layer runs in integers: its inputs (SCReLU and CReLU
/// outputs, 0..1) become i16 at this scale, its weights i16 scaled per bucket
/// so the largest is `l2_qw(inputs)`: inputs x L2_QA x that stays below 2^31,
/// so the i32 sums can't overflow and are exact on every ISA.
const L2_QA: f32 = 4096.0;
const L2_QW: f32 = 16383.0;

/// The second layer's weight scale for `inputs` inputs: L2_QW (14 bits) up to
/// 32 inputs, less beyond (8191 for 64, the dual 32-neuron layer), so
/// inputs x L2_QA x weight is at most i32::MAX.
fn l2_qw(inputs: usize) -> f32 {
    L2_QW.min((i32::MAX as i64 / (inputs as i64 * L2_QA as i64)) as f32)
}
const OUTPUT_MATERIAL: u8 = 1;

// Path chosen by build.rs (EVALFILE, or the net named in net.txt).
const NET_LEN: usize = include_bytes!(env!("INCIPIT_NET")).len();

/// The embedded net on a 64-byte boundary: the FT block and the threat rows
/// start at 64-byte file offsets, so used in place their rows start on
/// cache lines.
#[repr(C, align(64))]
struct Embedded([u8; NET_LEN]);

static EMBEDDED: Embedded = Embedded(*include_bytes!(env!("INCIPIT_NET")));
static NET_BYTES: &[u8] = &EMBEDDED.0;

pub struct Network {
    h: usize,
    nkb: usize, // sets of piece rows: king buckets times queen buckets
    /// Feature offset of the queen buckets' rows (king buckets x 768), or 0
    /// for a net without queen buckets.
    qoff: usize,
    mirror: bool,
    refresh_on_king_move: bool,
    king_bucket: [u8; 64],
    screlu: bool,
    bucket_of: [u8; 33], // output bucket by piece count
    qa: i32,
    qb: i32,
    scale: i32,
    ftw: Aligned, // [king bucket][feature][h], then the pawn-pair rows [pair feature][h] when pp
    /// Pawn-pair inputs on: pair feature f is FT row pp_base + f.
    pp: bool,
    /// The pawn-pair window (src/pawnpairs.rs) when pp.
    ppw: usize,
    pp_base: usize,
    /// The pawn-pair rows as i8, [pair feature][h]: a pawn move reads half the
    /// bytes. The i16 copies in ftw are clamped to the same values at load.
    ppw8: Vec<i8>,
    /// Threat inputs (src/threats.rs) of this variant, or None.
    thr: Option<usize>,
    /// The threat rows, i8 [threat feature][h], at the FT's scale. Not in ftw.
    thrw8: AlignedI8,
    ftb: Aligned, // [h]
    ow: Aligned,  // [output bucket][2h], side to move first
    ob: Vec<i32>, // [output bucket]
    l1: Option<Hidden>,
    eval: EvalFn, // chosen by pick_eval at load
    rows: RowsFn, // chosen by pick_rows at load
}

/// One hidden layer between the feature transformer and the output: the FT
/// outputs become u8 inputs (clamp(a, 0, QA)^2 >> shift, rounded), times int8 weights,
/// then a float SCReLU and a float output layer, all per output bucket.
struct Hidden {
    n: usize, // neurons: 8, 16 or 32 (b1 and w2 rows padded to L1_SIZE with zeros)
    shift: u32,
    in_scale: f32,           // QA^2 / 2^shift: one input unit in real terms
    w_scale: f32,            // int8 weight quantisation
    w1: AlignedI8,           // [bucket][input / 4][n][4], the kernels' layout
    b1: Vec<[f32; L1_SIZE]>, // [bucket]
    shared: bool,            // one hidden layer for all buckets (w1, b1 have one entry)
    pw: bool,                // pairwise FT: the hidden layer has h inputs, not 2h
    w2: Vec<[f32; L1_SIZE]>, // output layer [bucket] (no second hidden layer)
    b2: Vec<f32>,            // output bias [bucket]
    // 1 when the last neuron is a linear skip (no activation, added to the
    // output; the next layer doesn't see it), else 0: branch-free.
    skip_k: f32,
    // Pre-activation readout [bucket][neuron]: each neuron's pre-activation
    // times this is added to the output (zeros when the net has none).
    lin: Vec<[f32; L1_SIZE]>,
    // Optional second hidden layer (SCReLU, per bucket): n2 neurons (0 =
    // none). wq is [bucket][input pair p][2 * neuron + t], the weight from
    // input 2p + t as i16 (L2_QA, L2_QW), pair-interleaved so one i16
    // multiply-add covers two inputs for every neuron; kq [bucket] turns the
    // i32 sums back into real terms, then bm [bucket][n2] is added. The output
    // layer is wo [bucket][n2] with bias b2.
    n2: usize,
    wq: Vec<[[i16; 2 * L2_MAX]; L1_SIZE]>, // [bucket][pair][2 * l2 + t]; 2L inputs when dual
    kq: Vec<f32>,
    dual: bool, // the second hidden layer sees SCReLU and CReLU of the first (2L inputs)
    bm: Vec<[f32; L2_MAX]>,
    wo: Vec<[f32; L2_MAX]>,
}

/// Layout for a weight buffer of `bytes` bytes: 64-byte aligned, or for
/// buffers of 2 MB and more, whole 2 MB pages so they can be hugepages.
fn weight_layout(bytes: usize) -> std::alloc::Layout {
    const HUGE: usize = 2 << 20;
    if bytes >= HUGE {
        std::alloc::Layout::from_size_align(bytes.div_ceil(HUGE) * HUGE, HUGE).unwrap()
    } else {
        std::alloc::Layout::from_size_align(bytes.max(1), 64).unwrap()
    }
}

/// Allocates a weight buffer (see weight_layout). Large ones are marked for
/// transparent hugepages before first touch, so rows spread over a big
/// table cost few TLB entries (Linux; elsewhere, and on failure, normal pages).
fn alloc_weights(bytes: usize, zeroed: bool) -> *mut u8 {
    let l = weight_layout(bytes);
    let ptr = unsafe {
        if zeroed {
            std::alloc::alloc_zeroed(l)
        } else {
            std::alloc::alloc(l)
        }
    };
    assert!(!ptr.is_null(), "out of memory loading the network");
    #[cfg(target_os = "linux")]
    if l.align() > 64 {
        extern "C" {
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        unsafe { madvise(ptr, l.size(), MADV_HUGEPAGE) };
    }
    ptr
}

/// A 64-byte-aligned i8 buffer, or a view of the embedded net's bytes.
struct AlignedI8 {
    ptr: *mut i8,
    len: usize,
    owned: bool,
}

impl AlignedI8 {
    fn zeroed(len: usize) -> AlignedI8 {
        AlignedI8 { ptr: alloc_weights(len, true) as *mut i8, len, owned: true }
    }
    /// A view of static bytes (the embedded net): every process running the
    /// same binary shares these pages, so concurrent engines share caches.
    fn view(bytes: &'static [u8]) -> AlignedI8 {
        AlignedI8 { ptr: bytes.as_ptr() as *mut i8, len: bytes.len(), owned: false }
    }
    fn from(bytes: &[u8]) -> AlignedI8 {
        let ptr = alloc_weights(bytes.len(), false);
        // Safe: the buffer holds bytes.len() bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        AlignedI8 { ptr: ptr as *mut i8, len: bytes.len(), owned: true }
    }
}

impl std::ops::Deref for AlignedI8 {
    type Target = [i8];
    fn deref(&self) -> &[i8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl std::ops::DerefMut for AlignedI8 {
    fn deref_mut(&mut self) -> &mut [i8] {
        // A view is read-only memory (embedded bytes, or a shared mapping):
        // writing through it would fault or corrupt every process's copy.
        assert!(self.owned, "write through a view of shared read-only weights");
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedI8 {
    fn drop(&mut self) {
        if self.owned {
            unsafe { std::alloc::dealloc(self.ptr as *mut u8, weight_layout(self.len)) }
        }
    }
}

/// Both perspectives' accumulators, packed: white's at [0, h), black's at
/// [h, 2h), so the part in use is contiguous whatever the network's size.
/// An i16 buffer aligned to 64 bytes, so a row of weights (h, a multiple of
/// 32) never straddles cache lines in the SIMD loops.
struct Aligned {
    ptr: *mut i16,
    len: usize,
    owned: bool,
}

impl Aligned {
    fn from(values: impl ExactSizeIterator<Item = i16>) -> Aligned {
        let len = values.len();
        let ptr = alloc_weights(len * 2, false) as *mut i16;
        for (i, v) in values.enumerate() {
            unsafe { ptr.add(i).write(v) };
        }
        Aligned { ptr, len, owned: true }
    }

    /// A view of static i16s (the embedded net), shared like AlignedI8::view.
    fn view(values: &'static [i16]) -> Aligned {
        Aligned { ptr: values.as_ptr() as *mut i16, len: values.len(), owned: false }
    }
}

impl std::ops::Deref for Aligned {
    type Target = [i16];
    fn deref(&self) -> &[i16] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        if self.owned {
            unsafe { std::alloc::dealloc(self.ptr as *mut u8, weight_layout(self.len * 2)) }
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Acc {
    pub v: [i16; 2 * MAX_H],
}

static mut NET: *const Network = std::ptr::null();

/// Loads the embedded network once (repeat calls, e.g. from parallel tests,
/// do nothing).
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(init_net);
}

fn init_net() {
    match load(NET_BYTES) {
        Ok(mut net) => {
            share_weights(&mut net);
            unsafe { NET = Box::into_raw(Box::new(net)) }
        }
        Err(e) => {
            eprintln!("error: embedded network: {}", e);
            std::process::exit(1);
        }
    }
}

/// Points the FT weights and threat rows of the embedded net at the
/// embedded bytes where the loaded copy is identical to them (little-endian
/// hosts; pawn-pair rows already within i8), so every process running this
/// binary shares those pages and their cache lines: with many engines per
/// host this matters more than any kernel. The FT block starts at the
/// header size, the threat rows end the file.
fn share_weights(net: &mut Network) {
    // First choice: one hugepage copy per host for every binary with these
    // weights (see netshm).
    let ft = unsafe { std::slice::from_raw_parts(net.ftw.as_ptr() as *const u8, 2 * net.ftw.len()) };
    let thr = unsafe { std::slice::from_raw_parts(net.thrw8.as_ptr() as *const u8, net.thrw8.len()) };
    if let Some(p) = crate::netshm::share(&[ft, thr]) {
        // Safe: the shared copy is mapped for the life of the process.
        unsafe {
            net.ftw = Aligned::view(std::slice::from_raw_parts(p[0] as *const i16, net.ftw.len()));
            net.thrw8 = AlignedI8::view(std::slice::from_raw_parts(p[1], net.thrw8.len()));
        }
        return;
    }
    let header = u32::from_le_bytes(NET_BYTES[12..16].try_into().unwrap()) as usize;
    let ft = &NET_BYTES[header..header + 2 * net.ftw.len()];
    // Safe: the header size is a multiple of 64 (converter) or at least even
    // (checked here), and the embedded bytes are 64-byte aligned.
    if header.is_multiple_of(2) && ft == unsafe { std::slice::from_raw_parts(net.ftw.as_ptr() as *const u8, ft.len()) }
    {
        net.ftw = Aligned::view(unsafe { std::slice::from_raw_parts(ft.as_ptr() as *const i16, net.ftw.len()) });
    }
    let t = net.thrw8.len();
    if t > 0 {
        net.thrw8 = AlignedI8::view(&NET_BYTES[NET_BYTES.len() - t..]);
    }
}

/// Parses and validates a network file.
pub fn load(d: &[u8]) -> Result<Network, String> {
    let mut n = load_layers(d)?;
    // Pawn-pair weights are small (about 0.1-0.2% of a trained net's exceed
    // i8): clamp them to i8 and keep an i8 copy for the incremental updates.
    if n.pp {
        let start = n.pp_base * n.h;
        n.ftw = Aligned::from(n.ftw.iter().enumerate().map(|(i, &w)| if i >= start { w.clamp(-127, 127) } else { w }));
        n.ppw8 = n.ftw[start..].iter().map(|&w| w as i8).collect();
    }
    // The sizes with_h! and pick_eval specialise; any other runs the generic path.
    if !matches!(n.h, 128 | 256 | 512 | 768 | 1024 | 1280 | 1536 | 2048) {
        eprintln!("warning: network hidden size {} has no specialised path (slower evaluation)", n.h);
    }
    n.eval = pick_eval(&n);
    n.rows = pick_rows();
    Ok(n)
}

fn load_layers(d: &[u8]) -> Result<Network, String> {
    let u16_at = |o: usize| u16::from_le_bytes([d[o], d[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
    if d.len() < 16 || &d[0..8] != MAGIC {
        return Err(
            "not an Incipit network (bad magic); old headerless nets must be converted with `datatools net raw`".into(),
        );
    }
    if u16_at(8) != 1 {
        return Err(format!("unsupported format version {}", u16_at(8)));
    }
    let header = u32_at(12) as usize;
    if header > d.len() {
        return Err("header size is beyond the end of the file".into());
    }

    let mut inputs = None;
    let mut kb = None;
    let mut qbk = 1;
    let mut ft = None;
    let mut outb = None;
    let mut layers = Vec::new();
    let mut quant = None;
    let mut layer_quant: Vec<(u32, i32)> = Vec::new();
    let mut o = 16;
    while o + 8 <= header {
        let (tag, len) = (u16_at(o), u32_at(o + 4) as usize);
        if tag == 0 {
            break;
        }
        if o + 8 + len > header {
            return Err(format!("field 0x{:04x} overruns the header", tag));
        }
        let p = &d[o + 8..o + 8 + len];
        let need = |n: usize| if len < n { Err(format!("field 0x{:04x} is too short", tag)) } else { Ok(()) };
        let p32 = |i: usize| u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
        match tag {
            TAG_INPUTS => {
                need(2)?;
                let n = u16::from_le_bytes([p[0], p[1]]) as usize;
                need(2 + 8 * n)?;
                inputs = Some(
                    (0..n)
                        .map(|i| (u16::from_le_bytes([p[2 + 8 * i], p[3 + 8 * i]]), p32(6 + 8 * i)))
                        .collect::<Vec<_>>(),
                );
            }
            TAG_KING_BUCKETS => {
                need(68)?;
                kb = Some((p[0] as usize, p[1] != 0, <[u8; 64]>::try_from(&p[4..68]).unwrap()));
            }
            TAG_QUEEN_BUCKETS => {
                need(1)?;
                qbk = p[0] as usize;
            }
            TAG_FT => {
                need(8)?;
                ft = Some((p32(0) as usize, p[4], p[5], p[6]));
            }
            TAG_OUTPUT_BUCKETS => {
                need(2)?;
                outb = Some((p[0], p[1] as usize));
            }
            TAG_LAYER => {
                need(12)?;
                layers.push((p32(0) as usize, p32(4) as usize, p[8], p[9], p[10], p[11]));
            }
            TAG_QUANT => {
                need(12)?;
                quant = Some((p32(0) as i32, p32(4) as i32, p32(8) as i32));
            }
            TAG_LAYER_QUANT => {
                layer_quant = (0..len / 8).map(|i| (p32(8 * i), p32(8 * i + 4) as i32)).collect();
            }
            t if t & OPTIONAL != 0 => {}
            t => return Err(format!("unknown required field 0x{:04x}", t)),
        }
        o += 8 + len;
    }

    let missing = |name: &str| format!("missing {} field", name);
    let inputs = inputs.ok_or_else(|| missing("INPUTS"))?;
    // Piece-square, then optionally pawn pairs, then optionally threats.
    let bad_inputs = || {
        format!(
            "unsupported inputs {:?} (768 piece-square, optionally pawn pairs: kind 2, 3 or 4 with {:?} features, then optionally threats: kind 5, 6 or 7 with {:?} features)",
            inputs,
            crate::pawnpairs::WINDOW_PAIRS.map(|p| p * 4),
            crate::threats::VARIANT_FEATURES
        )
    };
    let mut rest = match inputs.as_slice() {
        [(INPUT_PSQ768, 768), rest @ ..] => rest,
        _ => return Err(bad_inputs()),
    };
    let (mut pp, mut ppw, mut thr) = (false, 0, None);
    if let [(k, f), r @ ..] = rest {
        if (INPUT_PAWN_PAIRS..INPUT_PAWN_PAIRS + crate::pawnpairs::WINDOWS as u16).contains(k)
            && *f as usize == crate::pawnpairs::features((k - INPUT_PAWN_PAIRS) as usize)
        {
            (pp, ppw, rest) = (true, (k - INPUT_PAWN_PAIRS) as usize, r);
        }
    }
    if let [(k, f), r @ ..] = rest {
        if (INPUT_THREATS..INPUT_THREATS + crate::threats::VARIANTS as u16).contains(k)
            && *f as usize == crate::threats::features((k - INPUT_THREATS) as usize)
        {
            (thr, rest) = (Some((k - INPUT_THREATS) as usize), r);
        }
    }
    if !rest.is_empty() {
        return Err(bad_inputs());
    }
    let (nkb, mirror, king_bucket) = kb.ok_or_else(|| missing("KING_BUCKETS"))?;
    if nkb == 0 || king_bucket.iter().any(|&b| b as usize >= nkb) {
        return Err(format!("king bucket table doesn't match {} bucket(s)", nkb));
    }
    if qbk != 1 && qbk != 2 {
        return Err(format!("unsupported queen buckets {}", qbk));
    }
    let (h, act, wt, bt) = ft.ok_or_else(|| missing("FEATURE_TRANSFORMER"))?;
    if h == 0 || h > MAX_H || h % 32 != 0 {
        return Err(format!("hidden size {} unsupported (must be a multiple of 32, at most {})", h, MAX_H));
    }
    // Pairwise is only supported with a hidden layer (load_hidden checks).
    if act != ACT_SCRELU && act != ACT_CRELU && act != ACT_PAIRWISE {
        return Err(format!("unsupported feature transformer activation {}", act));
    }
    if wt != TYPE_I16 || bt != TYPE_I16 {
        return Err("feature transformer weights and biases must be i16".into());
    }
    let (scheme, buckets) = outb.ok_or_else(|| missing("OUTPUT_BUCKETS"))?;
    if scheme != OUTPUT_MATERIAL || buckets == 0 || buckets > 32 {
        return Err(format!("unsupported output buckets (scheme {}, {} buckets)", scheme, buckets));
    }
    let (qa, qb, scale) = quant.ok_or_else(|| missing("QUANTISATION"))?;
    // The kernels clamp to qa as an i16, and the output divides by qa and qb.
    if !(1..=i16::MAX as i32).contains(&qa) || !(1..=i16::MAX as i32).contains(&qb) || scale <= 0 {
        return Err(format!("unsupported quantisation (QA {}, QB {}, scale {})", qa, qb, scale));
    }
    if act == ACT_PAIRWISE && !(layers.len() == 2 || layers.len() == 3) {
        return Err("a pairwise feature transformer needs a hidden layer".into());
    }
    if layers.len() == 2 || layers.len() == 3 {
        let qoff = if qbk == 2 { nkb * 768 } else { 0 };
        return load_hidden(
            d,
            header,
            h,
            nkb * qbk,
            mirror,
            king_bucket,
            act,
            buckets,
            qa,
            qb,
            scale,
            &layers,
            &layer_quant,
            pp,
            ppw,
            thr,
        )
        .map(|n| Network { qoff, refresh_on_king_move: nkb > 1 || mirror, ..n });
    }
    if pp || thr.is_some() || qbk > 1 {
        return Err("pawn-pair, threat and queen-bucket inputs need a hidden layer".into());
    }
    let &[(lin, lout, lact, lwt, lbt, lflags)] = layers.as_slice() else {
        return Err(format!("{} layers after the feature transformer; one to three are supported", layers.len()));
    };
    if lin != 2 * h
        || lout != 1
        || lact != ACT_NONE
        || lwt != TYPE_I16
        || !(lbt == TYPE_I16 || lbt == TYPE_I32)
        || lflags & 1 == 0
    {
        return Err("unsupported output layer (need 2H -> 1, no activation, i16 weights, per output bucket)".into());
    }

    let bias_size = if lbt == TYPE_I32 { 4 } else { 2 };
    let expect = 2 * (nkb * 768 * h + h + buckets * 2 * h) + bias_size * buckets;
    if d.len() - header != expect {
        return Err(format!("weights are {} bytes, but the header describes {}", d.len() - header, expect));
    }
    let mut o = header;
    let mut i16s = |n: usize| {
        let v = Aligned::from(d[o..o + 2 * n].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
        o += 2 * n;
        v
    };
    let ftw = i16s(nkb * 768 * h);
    let ftb = i16s(h);
    check_ft_range(&ftw, &ftb, ftw.len())?;
    let ow = i16s(buckets * 2 * h);
    // The output kernels multiply clamp(a) * w in i16 before widening.
    let max_ow = ow.iter().map(|&w| (w as i32).abs()).max().unwrap_or(0);
    if max_ow * qa > i16::MAX as i32 {
        return Err(format!("output weights up to {} overflow i16 against QA {}", max_ow, qa));
    }
    let ob = if bias_size == 2 {
        i16s(buckets).iter().map(|&b| i32::from(b)).collect()
    } else {
        d[o..].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    Ok(Network {
        h,
        mirror,
        refresh_on_king_move: nkb > 1 || mirror,
        king_bucket,
        screlu: act == ACT_SCRELU,
        nkb,
        qoff: 0,
        bucket_of: std::array::from_fn(|pieces| {
            (pieces.saturating_sub(2) / 32usize.div_ceil(buckets)).min(buckets - 1) as u8
        }),
        qa,
        qb,
        scale,
        ftw,
        pp: false,
        ppw: 0,
        pp_base: 0,
        ppw8: Vec::new(),
        thr: None,
        thrw8: AlignedI8::zeroed(0),
        ftb,
        ow,
        ob,
        l1: None,
        eval: eval_n_entry::<0>, // replaced by load()
        rows: rows_base,
    })
}

/// One bucket's second-layer weights m [input][neuron] as Hidden::wq's i16
/// pairs, scaled so the largest magnitude is L2_QW, and the factor that turns
/// the integer sums (inputs at L2_QA) back into real terms. `inputs` is the
/// layer's input count (rows of m past it are zero).
fn quantise_l2(m: &[[f32; L2_MAX]; 2 * L1_SIZE], inputs: usize) -> ([[i16; 2 * L2_MAX]; L1_SIZE], f32) {
    let max = m.iter().flatten().fold(0f32, |a, &w| a.max(w.abs()));
    let sw = if max > 0.0 { l2_qw(inputs) / max } else { 1.0 };
    let mut q = [[0i16; 2 * L2_MAX]; L1_SIZE];
    for (p, row) in q.iter_mut().enumerate() {
        for j in 0..L2_MAX {
            for t in 0..2 {
                row[2 * j + t] = (m[2 * p + t][j] * sw).round() as i16;
            }
        }
    }
    (q, 1.0 / (L2_QA * sw))
}

/// Loads a network with one hidden layer: FT -> L1_SIZE (SCReLU, i8 weights,
/// f32 biases) -> 1 (f32), both per output bucket.
#[allow(clippy::too_many_arguments)]
fn load_hidden(
    d: &[u8],
    header: usize,
    h: usize,
    nkb: usize,
    mirror: bool,
    king_bucket: [u8; 64],
    act: u8,
    buckets: usize,
    qa: i32,
    qb: i32,
    scale: i32,
    layers: &[(usize, usize, u8, u8, u8, u8)],
    layer_quant: &[(u32, i32)],
    pp: bool,
    ppw: usize,
    thr: Option<usize>,
) -> Result<Network, String> {
    let (l1, l2) = (layers[0], layers[layers.len() - 1]);
    // A middle layer: the second hidden layer.
    let mid = (layers.len() == 3).then(|| layers[1]);
    if act != ACT_SCRELU && act != ACT_PAIRWISE {
        return Err("a hidden layer needs a SCReLU or pairwise feature transformer".into());
    }
    let pw = act == ACT_PAIRWISE;
    if pw && h % 128 != 0 {
        return Err(format!("pairwise needs a hidden size that is a multiple of 128, got {}", h));
    }
    // Hidden-layer inputs: both perspectives, h each (SCReLU) or h/2 each (pairwise).
    let inl = if pw { h } else { 2 * h };
    let shared = l1.5 & 1 == 0;
    // Flag bit 1: the last neuron is a linear skip to the output.
    let skip = l1.5 & 2 != 0;
    // Flag bit 2: a pre-activation readout block ends the file.
    let lin = l1.5 & 4 != 0;
    let ln = l1.1;
    if (l1.0, l1.2, l1.3, l1.4) != (inl, ACT_SCRELU, TYPE_I8, TYPE_F32) || (ln != 8 && ln != 16 && ln != 32) {
        return Err(format!(
            "unsupported hidden layer {:?} (need {} -> 8, 16 or 32 SCReLU, i8 weights, f32 biases)",
            l1, inl
        ));
    }
    let nb1 = if shared { 1 } else { buckets };
    let n2 = mid.map_or(0, |m| m.1);
    if let Some(m) = mid {
        if (m.0 != ln && m.0 != 2 * ln && !(skip && m.0 == ln - 1))
            || (m.1, m.2, m.3, m.4, m.5) != (n2, ACT_SCRELU, TYPE_F32, TYPE_F32, 1)
            || n2 == 0
            || n2 > L2_MAX
        {
            return Err(format!(
                "unsupported second hidden layer {:?} (need {} -> 1..{} SCReLU, f32, per bucket)",
                m, ln, L2_MAX
            ));
        }
    }
    if skip && (n2 == 0 || mid.is_some_and(|m| m.0 != ln - 1)) {
        return Err("a linear-skip hidden layer needs a second hidden layer of its other neurons".into());
    }
    if pw && ln == 8 {
        return Err("pairwise hidden nets need a 16- or 32-neuron first hidden layer, got 8".into());
    }
    // The two-hidden-layer kernels exist for 16 -> 16 and 16 -> 32, and with
    // 32 neurons only for the pairwise dual 32 -> 32 net (pick_eval
    // dispatches on these).
    if n2 > 0 && (ln == 8 || (n2 != 16 && n2 != 32)) {
        return Err(format!("a second hidden layer needs 16 -> 16 or 16 -> 32 neurons, got {} -> {}", ln, n2));
    }
    if ln == 32 && !(pw && n2 == 32 && mid.is_some_and(|m| m.0 == 2 * ln)) {
        return Err("a 32-neuron hidden layer is supported only pairwise, dual, with a 32-neuron second layer".into());
    }
    // Dual activation: the second hidden layer takes SCReLU then CReLU of the
    // first layer's outputs (2L inputs).
    let dual = mid.is_some_and(|m| m.0 == 2 * ln);
    let in2 = if dual {
        2 * ln
    } else if skip {
        ln - 1
    } else {
        ln
    };
    let last_in = if n2 > 0 { n2 } else { ln };
    if l2 != (last_in, 1, ACT_NONE, TYPE_F32, TYPE_F32, 1) {
        return Err(format!("unsupported final layer {:?} (need {} -> 1, f32, per bucket)", l2, last_in));
    }
    let &[(shift, w_scale), ..] = layer_quant else {
        return Err("a hidden layer needs a LAYER_QUANT field".into());
    };
    if shift > 30 || w_scale <= 0 || ((qa as i64 * qa as i64 + ((1i64 << shift) >> 1)) >> shift) > 127 {
        return Err(format!(
            "hidden layer quantisation (shift {}, weight scale {}) doesn't fit u8 0..127 inputs",
            shift, w_scale
        ));
    }
    // The pawn-pair rows follow the king buckets' rows in the same block.
    let n_ftw = (nkb * 768 + if pp { crate::pawnpairs::features(ppw) } else { 0 }) * h;
    // Threat rows (i8) come last, after every layer, from a 64-byte file
    // offset (zero padding before them; older files have none).
    let n_thr = thr.map_or(0, crate::threats::features) * h;
    let layers = 2 * (n_ftw + h)
        + nb1 * ln * inl
        + 4 * (nb1 * ln + buckets * n2 * (in2 + 1) + buckets * (last_in + 1) + if lin { buckets * ln } else { 0 });
    let padded = (header + layers).next_multiple_of(64) - header;
    let expect = if n_thr > 0 && d.len() - header == padded + n_thr { padded + n_thr } else { layers + n_thr };
    if d.len() - header != expect {
        return Err(format!("weights are {} bytes, but the header describes {}", d.len() - header, expect));
    }
    let mut o = header;
    let mut i16s = |n: usize| {
        let v = Aligned::from(d[o..o + 2 * n].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
        o += 2 * n;
        v
    };
    let ftw = i16s(n_ftw);
    let ftb = i16s(h);
    check_ft_range(&ftw, &ftb, nkb * 768 * h)?;
    // File: [bucket][out][in]. Kernels want each group of 4 inputs for all
    // outputs together: [bucket][in / 4][out][in % 4].
    let mut w1 = AlignedI8::zeroed(nb1 * ln * inl);
    for b in 0..nb1 {
        for n in 0..ln {
            for i in 0..inl {
                let v = d[o + (b * ln + n) * inl + i] as i8;
                w1[b * ln * inl + (i / 4) * ln * 4 + n * 4 + i % 4] = v;
            }
        }
    }
    o += nb1 * ln * inl;
    // Everything from here to the threat rows is f32: a NaN or infinity (a
    // corrupt file or a diverged training run) would load and silently
    // produce nonsense evals.
    if let Some(k) =
        d[o..d.len() - n_thr].chunks_exact(4).position(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite())
    {
        return Err(format!("non-finite float weight at byte {}", o + 4 * k));
    }
    let mut f32s = |n: usize| {
        let v: Vec<f32> =
            d[o..o + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        o += 4 * n;
        v
    };
    let rows = |v: Vec<f32>| {
        v.chunks_exact(ln)
            .map(|c| {
                let mut r = [0f32; L1_SIZE];
                r[..ln].copy_from_slice(c);
                r
            })
            .collect::<Vec<_>>()
    };
    let b1 = rows(f32s(nb1 * ln));
    let (mut wq, mut kq, mut bm, mut wo) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let w2 = if n2 > 0 {
        let wmf = f32s(buckets * n2 * in2);
        let bmf = f32s(buckets * n2);
        let wof = f32s(buckets * n2);
        for b in 0..buckets {
            let mut m = [[0f32; L2_MAX]; 2 * L1_SIZE];
            let (mut mb, mut ow) = ([0f32; L2_MAX], [0f32; L2_MAX]);
            for j in 0..n2 {
                for i in 0..in2 {
                    m[i][j] = wmf[(b * n2 + j) * in2 + i];
                }
                mb[j] = bmf[b * n2 + j];
                ow[j] = wof[b * n2 + j];
            }
            let (q, k) = quantise_l2(&m, in2);
            wq.push(q);
            kq.push(k);
            bm.push(mb);
            wo.push(ow);
        }
        vec![[0f32; L1_SIZE]; buckets]
    } else {
        rows(f32s(buckets * ln))
    };
    let b2 = f32s(buckets);
    let lin = if lin { rows(f32s(buckets * ln)) } else { vec![[0f32; L1_SIZE]; buckets] };
    let thrw8 = AlignedI8::from(&d[d.len() - n_thr..]);
    check_thr_range(&ftw, &ftb, &thrw8)?;
    Ok(Network {
        h,
        mirror,
        refresh_on_king_move: nkb > 1 || mirror,
        king_bucket,
        screlu: true,
        nkb,
        qoff: 0,
        bucket_of: std::array::from_fn(|pieces| {
            (pieces.saturating_sub(2) / 32usize.div_ceil(buckets)).min(buckets - 1) as u8
        }),
        qa,
        qb,
        scale,
        ftw,
        pp,
        ppw,
        pp_base: nkb * 768,
        ppw8: Vec::new(),
        thr,
        thrw8,
        ftb,
        ow: Aligned::from(std::iter::empty()),
        ob: Vec::new(),
        l1: Some(Hidden {
            n: ln,
            shift,
            in_scale: (qa as f32 * qa as f32) / (1u64 << shift) as f32,
            w_scale: w_scale as f32,
            w1,
            b1,
            shared,
            pw,
            w2,
            b2,
            skip_k: skip as u8 as f32,
            lin,
            n2,
            wq,
            kq,
            dual,
            bm,
            wo,
        }),
        eval: eval_n_entry::<0>, // replaced by load()
        rows: rows_base,
    })
}

#[inline(always)]
fn net() -> &'static Network {
    unsafe { &*NET }
}

/// Whether pos uses the queen buckets' rows: the net has them and a queen is
/// on the board.
#[inline(always)]
fn qon(n: &Network, pos: &Position) -> bool {
    n.qoff != 0 && (pos.pcs(WHITE, QUEEN) | pos.pcs(BLACK, QUEEN)) != 0
}

/// (feature offset of the king (and queen) bucket, square xor) for
/// perspective p in pos.
#[inline(always)]
fn kinfo(n: &Network, p: usize, pos: &Position) -> (usize, usize) {
    let ksq = pos.king_sq(p);
    let ks = if p == WHITE { ksq } else { ksq ^ 56 };
    let x = if n.mirror && (ks & 7) >= 4 { 7 } else { 0 };
    (n.king_bucket[ks] as usize * 768 + if qon(n, pos) { n.qoff } else { 0 }, x)
}

/// Whether perspective p's accumulator for child (pos after a move of
/// `mover`) is rebuilt through the refresh cache: the side to move's king
/// moved to another bucket or mirror state, or the queen bucket changed (a
/// last queen captured or a first one promoted), which changes every row of
/// both perspectives.
#[inline(always)]
fn rebuilds(n: &Network, p: usize, pos: &Position, child: &Position, mover: u8) -> bool {
    (n.refresh_on_king_move && p == pos.stm && pc_type(mover) == KING && kinfo(n, p, child) != kinfo(n, p, pos))
        || (n.qoff != 0 && qon(n, pos) != qon(n, child))
}

#[inline(always)]
fn feat(persp: usize, ki: (usize, usize), pc: u8, sq: usize) -> usize {
    let c = pc_color(pc);
    let pt = pc_type(pc);
    if persp == WHITE {
        ki.0 + c * 384 + pt * 64 + (sq ^ ki.1)
    } else {
        ki.0 + (c ^ 1) * 384 + pt * 64 + (sq ^ 56 ^ ki.1)
    }
}

/// Calls `$f::<H>($args)` with H the loaded network's hidden size as a
/// constant for common sizes (0 = read it at runtime). Everything sized by H
/// (row and accumulator offsets, loop lengths) then compiles to constants and
/// fully unrolled loops; the size is matched once per call.
macro_rules! with_h {
    ($h:expr, $f:ident($($arg:expr),*)) => {
        match $h {
            128 => $f::<128>($($arg),*),
            256 => $f::<256>($($arg),*),
            512 => $f::<512>($($arg),*),
            768 => $f::<768>($($arg),*),
            1024 => $f::<1024>($($arg),*),
            1280 => $f::<1280>($($arg),*),
            1536 => $f::<1536>($($arg),*),
            2048 => $f::<2048>($($arg),*),
            _ => $f::<0>($($arg),*),
        }
    };
}

#[inline(always)]
fn hidden<const H: usize>(n: &Network) -> usize {
    if H > 0 {
        H
    } else {
        n.h
    }
}

/// Feature-transformer row `f` (length h).
#[inline(always)]
fn row(n: &Network, f: usize, h: usize) -> &[i16] {
    // Safe: load() checks ftw holds king buckets * 768 rows of h, and feat()
    // stays below that.
    unsafe { n.ftw.get_unchecked(f * h..(f + 1) * h) }
}

impl Acc {
    pub fn new() -> Self {
        Acc { v: [0; 2 * MAX_H] }
    }

    // Safe: p < 2 and load() checks h <= MAX_H.
    #[inline(always)]
    fn side(&self, p: usize, h: usize) -> &[i16] {
        unsafe { self.v.get_unchecked(p * h..(p + 1) * h) }
    }

    #[inline(always)]
    fn side_mut(&mut self, p: usize, h: usize) -> &mut [i16] {
        unsafe { self.v.get_unchecked_mut(p * h..(p + 1) * h) }
    }

    /// Copies only the part of `other` the loaded network uses.
    #[inline(always)]
    pub fn copy_from(&mut self, other: &Acc) {
        let h2 = 2 * net().h;
        self.v[..h2].copy_from_slice(&other.v[..h2]);
    }

    pub fn refresh(&mut self, pos: &Position) {
        let n = net();
        for p in 0..2 {
            with_h!(n.h, refresh_persp(self, n, p, pos));
        }
    }

    /// Compute accumulator of `child` after move m made in parent position `pos`.
    /// A king move that changes the king's bucket or mirror state rebuilds
    /// that perspective via `cache`.
    #[inline]
    pub fn update_from(&mut self, parent: &Acc, pos: &Position, child: &Position, m: Move, cache: &mut RefreshCache) {
        let n = net();
        with_h!(n.h, update(self, n, parent, pos, child, m, cache));
    }
}

/// Accumulator refresh cache: for each (perspective, king bucket, mirror
/// state), an accumulator and the piece bitboards it currently represents.
/// Rebuilding a perspective after its king changes bucket then only adds and
/// subtracts the pieces that differ from that entry, instead of every piece.
pub struct RefreshCache {
    entries: Vec<CacheEntry>,
}

#[repr(C, align(64))]
struct CacheEntry {
    acc: [i16; MAX_H],
    bb: [u64; 12], // by piece code
}

impl RefreshCache {
    /// A cache for the loaded network: every entry is the bias with no pieces.
    pub fn new() -> Self {
        Self::with_net(net())
    }

    /// A cache for network `n` (tests use networks other than the loaded one).
    fn with_net(n: &Network) -> Self {
        let entries = (0..2 * n.nkb * 2)
            .map(|_| {
                let mut e = CacheEntry { acc: [0; MAX_H], bb: [0; 12] };
                e.acc[..n.h].copy_from_slice(&n.ftb);
                e
            })
            .collect();
        RefreshCache { entries }
    }
}

/// Pair feature f's i8 row.
#[inline(always)]
fn row8(n: &Network, f: usize, h: usize) -> &[i8] {
    &n.ppw8[f * h..(f + 1) * h]
}

/// v += r or v -= r for an i8 row, 32 values at a time.
#[inline(always)]
fn add_row8(v: &mut [i16], r: &[i8], add: bool) {
    for (y, w) in v.chunks_exact_mut(32).zip(r.chunks_exact(32)) {
        let mut a: [i16; 32] = (*y).try_into().unwrap();
        let w: [i8; 32] = (*w).try_into().unwrap();
        if add {
            for k in 0..32 {
                a[k] = a[k].wrapping_add(w[k] as i16);
            }
        } else {
            for k in 0..32 {
                a[k] = a[k].wrapping_sub(w[k] as i16);
            }
        }
        y.copy_from_slice(&a);
    }
}

/// dst = src + Σ adds − Σ subs (i16 rows) + Σ adds8 − Σ subs8 (i8 pawn-pair
/// rows), in one pass: 32 values at a time held while every row is applied
/// (the move's own rows plus the pawn pairs that change).
#[inline(always)]
fn add_sub_rows8(dst: &mut [i16], src: &[i16], adds: &[&[i16]], subs: &[&[i16]], adds8: &[&[i8]], subs8: &[&[i8]]) {
    const C: usize = 32;
    let h = dst.len();
    assert!(src.len() >= h && h.is_multiple_of(C));
    for r in adds.iter().chain(subs) {
        assert!(r.len() >= h);
    }
    for r in adds8.iter().chain(subs8) {
        assert!(r.len() >= h);
    }
    let mut o = 0;
    // Safe: every row and src hold at least h values (checked above), and o + C <= h.
    unsafe {
        while o < h {
            let mut x: [i16; C] = *(src.as_ptr().add(o) as *const [i16; C]);
            for a in adds {
                let w = &*(a.as_ptr().add(o) as *const [i16; C]);
                for k in 0..C {
                    x[k] = x[k].wrapping_add(w[k]);
                }
            }
            for s in subs {
                let w = &*(s.as_ptr().add(o) as *const [i16; C]);
                for k in 0..C {
                    x[k] = x[k].wrapping_sub(w[k]);
                }
            }
            for a in adds8 {
                let w = &*(a.as_ptr().add(o) as *const [i8; C]);
                for k in 0..C {
                    x[k] = x[k].wrapping_add(w[k] as i16);
                }
            }
            for s in subs8 {
                let w = &*(s.as_ptr().add(o) as *const [i8; C]);
                for k in 0..C {
                    x[k] = x[k].wrapping_sub(w[k] as i16);
                }
            }
            *(dst.as_mut_ptr().add(o) as *mut [i16; C]) = x;
            o += C;
        }
    }
}

#[inline(never)]
fn refresh_persp<const H: usize>(acc: &mut Acc, n: &Network, p: usize, pos: &Position) {
    let h = hidden::<H>(n);
    let ki = kinfo(n, p, pos);
    let v = acc.side_mut(p, h);
    v.copy_from_slice(&n.ftb[..h]);
    for sq in Bits(pos.occ()) {
        let r = row(n, feat(p, ki, pos.board[sq], sq), h);
        for (x, &w) in v.iter_mut().zip(r) {
            *x = x.wrapping_add(w);
        }
    }
    if n.pp {
        let mut pairs = [0u16; crate::pawnpairs::MAX_ACTIVE];
        let k = crate::pawnpairs::active_bb(n.ppw, pos.pcs(WHITE, PAWN), pos.pcs(BLACK, PAWN), p, ki.1, &mut pairs);
        for &f in &pairs[..k] {
            for (x, &w) in v.iter_mut().zip(row(n, n.pp_base + f as usize, h)) {
                *x = x.wrapping_add(w);
            }
        }
    }
    add_threats(v, n, h, p, pos, ki.1);
}

/// Threat feature f's i8 row.
#[inline(always)]
fn thr_row(n: &Network, f: u32, h: usize) -> &[i8] {
    let f = f as usize;
    &n.thrw8[f * h..(f + 1) * h]
}

/// v += every active threat row of `pos` for perspective p (mirror xor).
#[inline]
fn add_threats(v: &mut [i16], n: &Network, h: usize, p: usize, pos: &Position, xor: usize) {
    let Some(var) = n.thr else { return };
    let mut t = [0u32; crate::threats::MAX_ACTIVE];
    let k = crate::threats::active_into(var, pos, p, xor, &mut t);
    for &f in &t[..k] {
        add_row8(v, thr_row(n, f, h), true);
    }
}

/// Whether `update` rebuilds perspective p through the refresh cache (see
/// `rebuilds`).
#[inline(always)]
fn refreshes(n: &Network, p: usize, pos: &Position, child: &Position, m: Move) -> bool {
    rebuilds(n, p, pos, child, pos.board[mfrom(m)])
}

/// Rebuilds perspective p of `acc` for `pos` through the cache entry for p's
/// king bucket and mirror state: the entry's rows plus the pieces added and
/// minus those removed since it was last used, written back to the entry and
/// to acc.
#[inline(never)]
fn refresh_cached<const H: usize>(acc: &mut Acc, n: &Network, p: usize, pos: &Position, cache: &mut RefreshCache) {
    let h = hidden::<H>(n);
    let ki = kinfo(n, p, pos);
    let idx = (p * n.nkb + ki.0 / 768) * 2 + (ki.1 != 0) as usize;
    let e = &mut cache.entries[idx];
    // The pawn pairs that changed since the entry was last used (pair rows
    // don't depend on the king bucket, so this entry's are still right for its
    // pawns).
    if n.pp {
        let old = (e.bb[make_pc(PAWN, WHITE) as usize], e.bb[make_pc(PAWN, BLACK) as usize]);
        let new = (pos.pcs(WHITE, PAWN), pos.pcs(BLACK, PAWN));
        if old != new {
            let v = &mut e.acc[..h];
            crate::pawnpairs::delta(n.ppw, old, new, p, ki.1, |f, add| add_row8(v, row8(n, f, h), add));
        }
    }
    // Feature rows to add and subtract (at most 32 pieces each way).
    let mut adds = [0usize; 32];
    let mut subs = [0usize; 32];
    let (mut na, mut ns) = (0, 0);
    for c in 0..2 {
        for pt in 0..6 {
            let pc = make_pc(pt, c);
            let cur = pos.pieces[pt] & pos.colors[c];
            let old = e.bb[pc as usize];
            for sq in Bits(cur & !old) {
                adds[na] = feat(p, ki, pc, sq);
                na += 1;
            }
            for sq in Bits(old & !cur) {
                subs[ns] = feat(p, ki, pc, sq);
                ns += 1;
            }
            e.bb[pc as usize] = cur;
        }
    }
    // Two one-pass kernel calls: the entry += its piece deltas (in place),
    // then acc = entry + the threat rows (entries hold piece and pair rows
    // only), so each accumulator value is loaded and stored once per call
    // rather than once per row.
    let mut a16 = [std::ptr::null::<i16>(); 32];
    let mut s16 = [std::ptr::null::<i16>(); 32];
    for (d, &f) in a16.iter_mut().zip(&adds[..na]) {
        *d = row(n, f, h).as_ptr();
    }
    for (d, &f) in s16.iter_mut().zip(&subs[..ns]) {
        *d = row(n, f, h).as_ptr();
    }
    // Safe: in place (each block is loaded before it is stored); every row
    // holds h values.
    unsafe { (n.rows)(e.acc.as_mut_ptr(), e.acc.as_ptr(), h, &a16[..na], &s16[..ns], &[], &[]) };
    let mut a8 = [std::ptr::null::<i8>(); crate::threats::MAX_ACTIVE];
    let mut k = 0;
    if let Some(var) = n.thr {
        let mut t = [0u32; crate::threats::MAX_ACTIVE];
        k = crate::threats::active_into(var, pos, p, ki.1, &mut t);
        for (d, &f) in a8.iter_mut().zip(&t[..k]) {
            *d = thr_row(n, f, h).as_ptr();
        }
    }
    // Safe: acc and the entry are distinct buffers of h values; every row
    // holds h values.
    unsafe { (n.rows)(acc.side_mut(p, h).as_mut_ptr(), e.acc.as_ptr(), h, &[], &[], &a8[..k], &[]) };
}

#[inline(never)]
fn update<const H: usize>(
    acc: &mut Acc,
    n: &Network,
    parent: &Acc,
    pos: &Position,
    child: &Position,
    m: Move,
    cache: &mut RefreshCache,
) {
    if n.thr.is_some() {
        update_thr::<H>(acc, n, parent, pos, child, m, cache);
    } else {
        update_pieces::<H>(acc, n, parent, pos, child, m, cache);
    }
}

/// `update` for a net with threat inputs: per perspective, the move's piece
/// rows, the pawn pairs that change and the threats that change, all applied
/// in one pass from the parent's accumulator by the load-time row kernel.
/// A perspective whose king changes bucket or mirror state, or (rarely) with
/// more than CAP rows of one sign, is rebuilt through the refresh cache.
#[inline(never)]
fn update_thr<const H: usize>(
    acc: &mut Acc,
    n: &Network,
    parent: &Acc,
    pos: &Position,
    child: &Position,
    m: Move,
    cache: &mut RefreshCache,
) {
    use std::mem::MaybeUninit;
    const CAP: usize = 64;
    let h = hidden::<H>(n);
    let var = n.thr.unwrap_or(0);
    let from = mfrom(m);
    let to = mto(m);
    let flag = mflag(m);
    let pc = pos.board[from];
    let us = pos.stm;
    let newpc = if flag & 8 != 0 { make_pc(promo_pt(m), us) } else { pc };
    let mut adds: [(u8, usize); 2] = [(newpc, to), (0, 64)];
    let mut subs: [(u8, usize); 2] = [(pc, from), (0, 64)];
    let mut na = 1;
    let mut ns = 1;
    if is_castle(m) {
        let q = flag == F_QCASTLE;
        subs[1] = (make_pc(ROOK, us), pos.rook_sq[castle_right(us, q)] as usize);
        adds[1] = (make_pc(ROOK, us), if q { to + 1 } else { to - 1 });
        ns = 2;
        na = 2;
    } else if flag == F_EP {
        subs[1] = (make_pc(PAWN, us ^ 1), to ^ 8);
        ns = 2;
    } else if pos.board[to] != NONE_PC {
        subs[1] = (pos.board[to], to);
        ns = 2;
    }
    let ki = [kinfo(n, 0, pos), kinfo(n, 1, pos)];
    // A king changing bucket keeps its threats when its mirror state stays:
    // that perspective is built from the cache entries instead (below).
    let bucket = [refreshes(n, 0, pos, child, m), refreshes(n, 1, pos, child, m)];
    let mut full = [false; 2];
    for p in 0..2 {
        full[p] = bucket[p] && kinfo(n, p, child).1 != ki[p].1;
    }
    // [perspective][add?][row]: only the first cnt entries are written and read.
    let mut r8 = [[[MaybeUninit::<*const i8>::uninit(); CAP]; 2]; 2];
    let mut cnt = [[0usize; 2]; 2];
    let mut push = |p: usize, add: bool, r: *const i8| {
        let c = &mut cnt[p][add as usize];
        if *c < CAP {
            r8[p][add as usize][*c] = MaybeUninit::new(r);
            *c += 1;
        } else {
            full[p] = true;
        }
    };
    if n.pp && (pc_type(pc) == PAWN || (ns == 2 && !is_castle(m) && pc_type(subs[1].0) == PAWN)) {
        let old = (pos.pcs(WHITE, PAWN), pos.pcs(BLACK, PAWN));
        let new = (child.pcs(WHITE, PAWN), child.pcs(BLACK, PAWN));
        for p in 0..2 {
            if !bucket[p] {
                crate::pawnpairs::delta(n.ppw, old, new, p, ki[p].1, |f, add| push(p, add, row8(n, f, h).as_ptr()));
            }
        }
    }
    // Unchanged king mirror for every perspective built here, so the
    // parent's xor is the child's. Every target's row pointer is written and
    // the count advances by its valid bit (no branch on excluded threats).
    let slots = crate::threats::slots(var);
    let base = n.thrw8.as_ptr();
    let fx = [ki[0].1, ki[1].1 ^ 56];
    crate::threats::delta_masks(pos, child, |x, rem, add| {
        for (side, ts, b) in [(0, rem, pos), (1, add, child)] {
            if ts == 0 {
                continue;
            }
            let pc = b.board[x];
            for p in 0..2 {
                let a = crate::threats::attacker_slot(pc, x, p, fx[p]);
                let mut c = cnt[p][side];
                if c + (ts.count_ones() as usize) > CAP {
                    full[p] = true;
                    continue;
                }
                let mut t = ts;
                while t != 0 {
                    let sq = t.trailing_zeros() as usize;
                    t &= t - 1;
                    // Safe: attacker and victim slots stay within the table.
                    let sl = unsafe { slots.get_unchecked(a + crate::threats::victim_slot(b.board[sq], p)) };
                    let ft = sq ^ fx[p];
                    let f = sl.offset + (sl.valid & ((1u64 << ft) - 1)).count_ones();
                    // In bounds or one row past the end when not valid (then
                    // never read: the count doesn't advance over it).
                    let r = base.wrapping_add(f as usize * h);
                    prefetch_row(r, h);
                    r8[p][side][c] = MaybeUninit::new(r);
                    c += (sl.valid >> ft & 1) as usize;
                }
                cnt[p][side] = c;
            }
        }
    });
    for p in 0..2 {
        if full[p] {
            refresh_cached::<H>(acc, n, p, child, cache);
            continue;
        }
        if bucket[p] {
            // child = its pieces and pairs (the new bucket's entry) + the
            // parent's threats (parent - the old bucket's entry, synced to
            // the parent) + the threats that change.
            // The two entries are distinct (different buckets): borrow them
            // disjointly so both pointers stay valid together.
            let (io, inew) = (entry_index(n, p, pos), entry_index(n, p, child));
            debug_assert_ne!(io, inew);
            let (lo, hi) = cache.entries.split_at_mut(io.max(inew));
            let (eo, en) = if io < inew { (&mut lo[io], &mut hi[0]) } else { (&mut hi[0], &mut lo[inew]) };
            let old = sync_entry(n, h, p, pos, eo);
            let new = sync_entry(n, h, p, child, en);
            // Safe: as below.
            unsafe {
                let init =
                    |r: &[MaybeUninit<*const i8>]| &*(r as *const [MaybeUninit<*const i8>] as *const [*const i8]);
                (n.rows)(
                    acc.side_mut(p, h).as_mut_ptr(),
                    new,
                    h,
                    &[parent.side(p, h).as_ptr()],
                    &[old],
                    init(&r8[p][1][..cnt[p][1]]),
                    init(&r8[p][0][..cnt[p][0]]),
                );
            }
            continue;
        }
        let k = ki[p];
        let a16 = [
            row(n, feat(p, k, adds[0].0, adds[0].1), h).as_ptr(),
            row(n, feat(p, k, adds[1].0, adds[1].1.min(63)), h).as_ptr(),
        ];
        let s16 = [
            row(n, feat(p, k, subs[0].0, subs[0].1), h).as_ptr(),
            row(n, feat(p, k, subs[1].0, subs[1].1.min(63)), h).as_ptr(),
        ];
        // Safe: the first cnt entries were written; every pointer starts an
        // h-long row of the net, and both sides of the accumulators hold h.
        unsafe {
            let init = |r: &[MaybeUninit<*const i8>]| &*(r as *const [MaybeUninit<*const i8>] as *const [*const i8]);
            (n.rows)(
                acc.side_mut(p, h).as_mut_ptr(),
                parent.side(p, h).as_ptr(),
                h,
                &a16[..na],
                &s16[..ns],
                init(&r8[p][1][..cnt[p][1]]),
                init(&r8[p][0][..cnt[p][0]]),
            );
        }
    }
}

/// The index of perspective p's refresh-cache entry for pos's king bucket and
/// mirror state.
#[inline(always)]
fn entry_index(n: &Network, p: usize, pos: &Position) -> usize {
    let ki = kinfo(n, p, pos);
    (p * n.nkb + ki.0 / 768) * 2 + (ki.1 != 0) as usize
}

/// Brings that entry (`e`) up to pos's pieces and pawn pairs, in place, and
/// returns its values.
#[inline(always)]
fn sync_entry(n: &Network, h: usize, p: usize, pos: &Position, e: &mut CacheEntry) -> *const i16 {
    let ki = kinfo(n, p, pos);
    if n.pp {
        let old = (e.bb[make_pc(PAWN, WHITE) as usize], e.bb[make_pc(PAWN, BLACK) as usize]);
        let new = (pos.pcs(WHITE, PAWN), pos.pcs(BLACK, PAWN));
        if old != new {
            let v = &mut e.acc[..h];
            crate::pawnpairs::delta(n.ppw, old, new, p, ki.1, |f, add| add_row8(v, row8(n, f, h), add));
        }
    }
    let mut adds = [std::ptr::null::<i16>(); 32];
    let mut subs = [std::ptr::null::<i16>(); 32];
    let (mut na, mut ns) = (0, 0);
    for c in 0..2 {
        for pt in 0..6 {
            let pc = make_pc(pt, c);
            let cur = pos.pieces[pt] & pos.colors[c];
            let old = e.bb[pc as usize];
            for sq in Bits(cur & !old) {
                adds[na] = row(n, feat(p, ki, pc, sq), h).as_ptr();
                na += 1;
            }
            for sq in Bits(old & !cur) {
                subs[ns] = row(n, feat(p, ki, pc, sq), h).as_ptr();
                ns += 1;
            }
            e.bb[pc as usize] = cur;
        }
    }
    // Safe: in place (each block is loaded before it is stored); every row
    // holds h values.
    unsafe { (n.rows)(e.acc.as_mut_ptr(), e.acc.as_ptr(), h, &adds[..na], &subs[..ns], &[], &[]) };
    e.acc.as_ptr()
}

/// dst = src + Σ a16 − Σ s16 + Σ a8 − Σ s8 over i16 and i8 rows given by
/// pointer, in one pass: a block of the accumulator stays in registers while
/// every row is applied, so each value is loaded and stored once per move.
/// Chosen at load (pick_rows).
///
/// # Safety
/// dst, src and every row hold h values; h is a multiple of 32.
type RowsFn = unsafe fn(*mut i16, *const i16, usize, &[*const i16], &[*const i16], &[*const i8], &[*const i8]);

fn pick_rows() -> RowsFn {
    #[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
    if wide() {
        return rows_x512;
    }
    rows_base
}

/// RowsFn with AVX2: 128 values (8 registers) per block.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
unsafe fn rows_base(
    dst: *mut i16,
    src: *const i16,
    h: usize,
    a16: &[*const i16],
    s16: &[*const i16],
    a8: &[*const i8],
    s8: &[*const i8],
) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn block<const K: usize>(
        dst: *mut i16,
        src: *const i16,
        o: usize,
        a16: &[*const i16],
        s16: &[*const i16],
        a8: &[*const i8],
        s8: &[*const i8],
    ) {
        let mut x = [_mm256_setzero_si256(); K];
        for k in 0..K {
            x[k] = _mm256_loadu_si256(src.add(o + 16 * k) as *const __m256i);
        }
        for &r in a16 {
            for k in 0..K {
                x[k] = _mm256_add_epi16(x[k], _mm256_loadu_si256(r.add(o + 16 * k) as *const __m256i));
            }
        }
        for &r in s16 {
            for k in 0..K {
                x[k] = _mm256_sub_epi16(x[k], _mm256_loadu_si256(r.add(o + 16 * k) as *const __m256i));
            }
        }
        for &r in a8 {
            for k in 0..K {
                x[k] =
                    _mm256_add_epi16(x[k], _mm256_cvtepi8_epi16(_mm_loadu_si128(r.add(o + 16 * k) as *const __m128i)));
            }
        }
        for &r in s8 {
            for k in 0..K {
                x[k] =
                    _mm256_sub_epi16(x[k], _mm256_cvtepi8_epi16(_mm_loadu_si128(r.add(o + 16 * k) as *const __m128i)));
            }
        }
        for k in 0..K {
            _mm256_storeu_si256(dst.add(o + 16 * k) as *mut __m256i, x[k]);
        }
    }
    let mut o = 0;
    while o + 128 <= h {
        block::<8>(dst, src, o, a16, s16, a8, s8);
        o += 128;
    }
    while o < h {
        block::<1>(dst, src, o, a16, s16, a8, s8);
        o += 16;
    }
}

/// RowsFn with NEON: 128 values (16 registers) per block, as apply_rows
/// does for the piece rows. An i8 threat row is widened to i16 as it is
/// loaded (eight values per half-register load).
#[cfg(target_arch = "aarch64")]
unsafe fn rows_base(
    dst: *mut i16,
    src: *const i16,
    h: usize,
    a16: &[*const i16],
    s16: &[*const i16],
    a8: &[*const i8],
    s8: &[*const i8],
) {
    use std::arch::aarch64::*;
    #[inline(always)]
    unsafe fn block<const K: usize>(
        dst: *mut i16,
        src: *const i16,
        o: usize,
        a16: &[*const i16],
        s16: &[*const i16],
        a8: &[*const i8],
        s8: &[*const i8],
    ) {
        let mut x = [vdupq_n_s16(0); K];
        for k in 0..K {
            x[k] = vld1q_s16(src.add(o + 8 * k));
        }
        for &r in a16 {
            for k in 0..K {
                x[k] = vaddq_s16(x[k], vld1q_s16(r.add(o + 8 * k)));
            }
        }
        for &r in s16 {
            for k in 0..K {
                x[k] = vsubq_s16(x[k], vld1q_s16(r.add(o + 8 * k)));
            }
        }
        for &r in a8 {
            for k in 0..K {
                x[k] = vaddw_s8(x[k], vld1_s8(r.add(o + 8 * k)));
            }
        }
        for &r in s8 {
            for k in 0..K {
                x[k] = vsubw_s8(x[k], vld1_s8(r.add(o + 8 * k)));
            }
        }
        for k in 0..K {
            vst1q_s16(dst.add(o + 8 * k), x[k]);
        }
    }
    let mut o = 0;
    while o + 128 <= h {
        block::<16>(dst, src, o, a16, s16, a8, s8);
        o += 128;
    }
    while o < h {
        block::<4>(dst, src, o, a16, s16, a8, s8);
        o += 32;
    }
}

/// RowsFn in portable Rust, 32 values per step (other targets).
#[cfg(not(any(all(target_arch = "x86_64", target_feature = "avx2"), target_arch = "aarch64")))]
unsafe fn rows_base(
    dst: *mut i16,
    src: *const i16,
    h: usize,
    a16: &[*const i16],
    s16: &[*const i16],
    a8: &[*const i8],
    s8: &[*const i8],
) {
    const C: usize = 32;
    let mut o = 0;
    while o < h {
        let mut x: [i16; C] = *(src.add(o) as *const [i16; C]);
        for &r in a16 {
            let w = &*(r.add(o) as *const [i16; C]);
            for k in 0..C {
                x[k] = x[k].wrapping_add(w[k]);
            }
        }
        for &r in s16 {
            let w = &*(r.add(o) as *const [i16; C]);
            for k in 0..C {
                x[k] = x[k].wrapping_sub(w[k]);
            }
        }
        for &r in a8 {
            let w = &*(r.add(o) as *const [i8; C]);
            for k in 0..C {
                x[k] = x[k].wrapping_add(w[k] as i16);
            }
        }
        for &r in s8 {
            let w = &*(r.add(o) as *const [i8; C]);
            for k in 0..C {
                x[k] = x[k].wrapping_sub(w[k] as i16);
            }
        }
        *(dst.add(o) as *mut [i16; C]) = x;
        o += C;
    }
}

/// RowsFn with AVX-512: 512 values (16 registers) per block.
#[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn rows_x512(
    dst: *mut i16,
    src: *const i16,
    h: usize,
    a16: &[*const i16],
    s16: &[*const i16],
    a8: &[*const i8],
    s8: &[*const i8],
) {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    unsafe fn block<const K: usize>(
        dst: *mut i16,
        src: *const i16,
        o: usize,
        a16: &[*const i16],
        s16: &[*const i16],
        a8: &[*const i8],
        s8: &[*const i8],
    ) {
        let mut x = [_mm512_setzero_si512(); K];
        for k in 0..K {
            x[k] = _mm512_loadu_si512(src.add(o + 32 * k) as *const __m512i);
        }
        for &r in a16 {
            for k in 0..K {
                x[k] = _mm512_add_epi16(x[k], _mm512_loadu_si512(r.add(o + 32 * k) as *const __m512i));
            }
        }
        for &r in s16 {
            for k in 0..K {
                x[k] = _mm512_sub_epi16(x[k], _mm512_loadu_si512(r.add(o + 32 * k) as *const __m512i));
            }
        }
        for &r in a8 {
            for k in 0..K {
                x[k] = _mm512_add_epi16(
                    x[k],
                    _mm512_cvtepi8_epi16(_mm256_loadu_si256(r.add(o + 32 * k) as *const __m256i)),
                );
            }
        }
        for &r in s8 {
            for k in 0..K {
                x[k] = _mm512_sub_epi16(
                    x[k],
                    _mm512_cvtepi8_epi16(_mm256_loadu_si256(r.add(o + 32 * k) as *const __m256i)),
                );
            }
        }
        for k in 0..K {
            _mm512_storeu_si512(dst.add(o + 32 * k) as *mut __m512i, x[k]);
        }
    }
    let mut o = 0;
    while o + 512 <= h {
        block::<16>(dst, src, o, a16, s16, a8, s8);
        o += 512;
    }
    // Widths of 256 mod 512 (768, 1280): one half block, not eight single ones.
    if o + 256 <= h {
        block::<8>(dst, src, o, a16, s16, a8, s8);
        o += 256;
    }
    while o < h {
        block::<1>(dst, src, o, a16, s16, a8, s8);
        o += 32;
    }
}

/// Starts loading an i8 row of h values into cache.
#[inline(always)]
fn prefetch_row(r: *const i8, h: usize) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (r, h);
    #[cfg(target_arch = "x86_64")]
    for o in (0..h).step_by(64) {
        // Safe: a prefetch never faults. `r` can be one row past the table
        // (an invalid threat slot), so the address is formed with wrapping
        // arithmetic, which needs no in-bounds guarantee.
        unsafe { std::arch::x86_64::_mm_prefetch(r.wrapping_add(o), std::arch::x86_64::_MM_HINT_T0) };
    }
}

/// `update` for the piece and pawn-pair rows.
#[inline(always)]
fn update_pieces<const H: usize>(
    acc: &mut Acc,
    n: &Network,
    parent: &Acc,
    pos: &Position,
    child: &Position,
    m: Move,
    cache: &mut RefreshCache,
) {
    let h = hidden::<H>(n);
    let from = mfrom(m);
    let to = mto(m);
    let flag = mflag(m);
    let pc = pos.board[from];
    let us = pos.stm;
    let newpc = if flag & 8 != 0 { make_pc(promo_pt(m), us) } else { pc };
    let mut adds: [(u8, usize); 2] = [(newpc, to), (0, 64)];
    let mut subs: [(u8, usize); 2] = [(pc, from), (0, 64)];
    let mut na = 1;
    let mut ns = 1;
    if is_castle(m) {
        // Checked first: in Chess960 the king's destination may hold the rook.
        let q = flag == F_QCASTLE;
        subs[1] = (make_pc(ROOK, us), pos.rook_sq[castle_right(us, q)] as usize);
        adds[1] = (make_pc(ROOK, us), if q { to + 1 } else { to - 1 });
        ns = 2;
        na = 2;
    } else if flag == F_EP {
        subs[1] = (make_pc(PAWN, us ^ 1), to ^ 8);
        ns = 2;
    } else if pos.board[to] != NONE_PC {
        subs[1] = (pos.board[to], to);
        ns = 2;
    }
    // Pawn pairs change when a pawn moves (promotions included) or a pawn is
    // captured (en passant included); castling never touches pawns. That case
    // has its own function, so this loop stays as tight as without pairs.
    if n.pp && (pc_type(pc) == PAWN || (ns == 2 && !is_castle(m) && pc_type(subs[1].0) == PAWN)) {
        update_pawns::<H>(acc, n, parent, pos, child, adds[0], subs, ns, cache);
        return;
    }
    for p in 0..2 {
        let ki = kinfo(n, p, pos);
        if rebuilds(n, p, pos, child, pc) {
            refresh_cached::<H>(acc, n, p, child, cache);
            continue;
        }
        let a0 = row(n, feat(p, ki, adds[0].0, adds[0].1), h);
        let s0 = row(n, feat(p, ki, subs[0].0, subs[0].1), h);
        let src = parent.side(p, h);
        let dst = acc.side_mut(p, h);
        if ns == 1 {
            add_sub(dst, src, [a0], [s0]);
        } else if na == 1 {
            let s1 = row(n, feat(p, ki, subs[1].0, subs[1].1), h);
            add_sub(dst, src, [a0], [s0, s1]);
        } else {
            let s1 = row(n, feat(p, ki, subs[1].0, subs[1].1), h);
            let a1 = row(n, feat(p, ki, adds[1].0, adds[1].1), h);
            add_sub(dst, src, [a0, a1], [s0, s1]);
        }
    }
}

/// `update` for a move that changes pawns, with pawn pairs: the move's own
/// rows plus only the pairs of the pawns that left or arrived, in one pass.
/// (A pawn move is never a castle: one row added, one or two removed.)
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn update_pawns<const H: usize>(
    acc: &mut Acc,
    n: &Network,
    parent: &Acc,
    pos: &Position,
    child: &Position,
    add: (u8, usize),
    subs: [(u8, usize); 2],
    ns: usize,
    cache: &mut RefreshCache,
) {
    let h = hidden::<H>(n);
    let old = (pos.pcs(WHITE, PAWN), pos.pcs(BLACK, PAWN));
    let new = (child.pcs(WHITE, PAWN), child.pcs(BLACK, PAWN));
    for p in 0..2 {
        let ki = kinfo(n, p, pos);
        // A king capturing a pawn may change its bucket or mirror state; a
        // pawn promoting to the first queen changes the queen bucket.
        if rebuilds(n, p, pos, child, subs[0].0) {
            refresh_cached::<H>(acc, n, p, child, cache);
            continue;
        }
        // At most two pawns leave (the mover and a captured pawn), each with
        // at most 17 partners, and one arrives.
        const M: usize = 34;
        let (mut a8, mut s8): ([&[i8]; M], [&[i8]; M]) = ([&[]; M], [&[]; M]);
        let (mut ka, mut ks) = (0, 0);
        crate::pawnpairs::delta(n.ppw, old, new, p, ki.1, |f, add| {
            if add {
                a8[ka] = row8(n, f, h);
                ka += 1;
            } else {
                s8[ks] = row8(n, f, h);
                ks += 1;
            }
        });
        let a0 = row(n, feat(p, ki, add.0, add.1), h);
        let s0 = row(n, feat(p, ki, subs[0].0, subs[0].1), h);
        let (src, dst) = (parent.side(p, h), acc.side_mut(p, h));
        if ns == 1 {
            add_sub_rows8(dst, src, &[a0], &[s0], &a8[..ka], &s8[..ks]);
        } else {
            let s1 = row(n, feat(p, ki, subs[1].0, subs[1].1), h);
            add_sub_rows8(dst, src, &[a0], &[s0, s1], &a8[..ka], &s8[..ks]);
        }
    }
}

/// dst = src + Σ adds − Σ subs. Plain Rust over equal-length slices, so the
/// compiler vectorises at the widest width the build target allows
/// (AVX-512 where available) and fully unrolls when the length is constant.
#[inline(always)]
fn add_sub<const NA: usize, const NS: usize>(dst: &mut [i16], src: &[i16], adds: [&[i16]; NA], subs: [&[i16]; NS]) {
    let h = dst.len();
    let src = &src[..h];
    let adds = adds.map(|a| &a[..h]);
    let subs = subs.map(|s| &s[..h]);
    for i in 0..h {
        let mut x = src[i];
        for a in &adds {
            x = x.wrapping_add(a[i]);
        }
        for s in &subs {
            x = x.wrapping_sub(s[i]);
        }
        dst[i] = x;
    }
}

/// Working memory for the hidden-layer evals, owned by the caller and reused:
/// zeroing it per eval showed up in profiles, and leaving it uninitialised
/// isn't sound.
#[repr(C, align(64))]
pub struct Scratch {
    /// Hidden-layer inputs; to_u8 writes the 2h bytes used.
    x: Inputs,
    /// Indices of the 4-input groups with any non-zero input (+ 8 of slack).
    nz: [u16; 2 * MAX_H / 4 + 8],
}

#[repr(C, align(64))]
struct Inputs([u8; 2 * MAX_H]);

impl Scratch {
    pub fn new() -> Box<Scratch> {
        Box::new(Scratch { x: Inputs([0; 2 * MAX_H]), nz: [0; 2 * MAX_H / 4 + 8] })
    }
}

#[inline]
pub fn evaluate(acc: &Acc, pos: &Position, s: &mut Scratch) -> i32 {
    let n = net();
    // Safe: pick_eval chose a function for this network's shape (and only a
    // wide one on a CPU that has the features).
    unsafe { (n.eval)(n, acc, pos, s) }
}

/// Network with one hidden layer: u8 inputs from both perspectives (side to
/// move first), an int8 matrix product per output bucket, then float SCReLU
/// and the float output layer. One entry point per layer shape and hidden
/// size, each in a baseline version and, where the target has a second
/// kernel set (AVX-512 on x86-64, dotprod on aarch64), a wide one;
/// `pick_eval` chooses one at net load.
type EvalFn = unsafe fn(&Network, &Acc, &Position, &mut Scratch) -> i32;

macro_rules! eval_entries {
    ($($name:ident, $wide:ident: $l:expr, $l2:expr, $pw:expr, $dual:expr;)*) => {$(
        #[inline(never)]
        unsafe fn $name<const H: usize>(n: &Network, acc: &Acc, pos: &Position, s: &mut Scratch) -> i32 {
            eval_hidden::<H, $l, $l2, $pw, $dual, false>(n, n.l1.as_ref().unwrap_unchecked(), acc, pos, s)
        }
        #[cfg(wide_kernels)]
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx512f,avx512bw,avx512vnni"))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
        #[inline(never)]
        unsafe fn $wide<const H: usize>(n: &Network, acc: &Acc, pos: &Position, s: &mut Scratch) -> i32 {
            eval_hidden::<H, $l, $l2, $pw, $dual, true>(n, n.l1.as_ref().unwrap_unchecked(), acc, pos, s)
        }
    )*};
}

eval_entries! {
    eval_hidden16, eval_hidden16_x512: 16, 0, false, false;
    eval_hidden8, eval_hidden8_x512: 8, 0, false, false;
    eval_hidden16x16d, eval_hidden16x16d_x512: 16, 16, false, true;
    eval_hidden16x32d, eval_hidden16x32d_x512: 16, 32, false, true;
    eval_hidden_pw16, eval_hidden_pw16_x512: 16, 0, true, false;
    eval_hidden_pw16x16, eval_hidden_pw16x16_x512: 16, 16, true, false;
    eval_hidden_pw16x32, eval_hidden_pw16x32_x512: 16, 32, true, false;
    eval_hidden_pw16x16d, eval_hidden_pw16x16d_x512: 16, 16, true, true;
    eval_hidden_pw16x32d, eval_hidden_pw16x32d_x512: 16, 32, true, true;
    eval_hidden_pw32x32d, eval_hidden_pw32x32d_x512: 32, 32, true, true;
    eval_hidden16x16, eval_hidden16x16_x512: 16, 16, false, false;
    eval_hidden16x32, eval_hidden16x32_x512: 16, 32, false, false;
}

unsafe fn eval_n_entry<const H: usize>(n: &Network, acc: &Acc, pos: &Position, _s: &mut Scratch) -> i32 {
    eval_n::<H>(n, acc, pos)
}

/// The evaluation function for the loaded network: its layer shape, hidden
/// size (a constant for the common sizes) and the CPU's kernel width. Chosen
/// once here, so an evaluation is one indirect call.
fn pick_eval(n: &Network) -> EvalFn {
    macro_rules! sized {
        ($f:ident) => {
            match n.h {
                128 => $f::<128> as EvalFn,
                256 => $f::<256> as EvalFn,
                512 => $f::<512> as EvalFn,
                768 => $f::<768> as EvalFn,
                1024 => $f::<1024> as EvalFn,
                1280 => $f::<1280> as EvalFn,
                1536 => $f::<1536> as EvalFn,
                2048 => $f::<2048> as EvalFn,
                _ => $f::<0> as EvalFn,
            }
        };
    }
    #[cfg(wide_kernels)]
    let w = wide();
    macro_rules! pick {
        ($f:ident, $g:ident) => {{
            #[cfg(wide_kernels)]
            if w {
                return sized!($g);
            }
            sized!($f)
        }};
    }
    match &n.l1 {
        None => sized!(eval_n_entry),
        // The loader allows 32 neurons only in this shape.
        Some(l1) if l1.n == 32 => pick!(eval_hidden_pw32x32d, eval_hidden_pw32x32d_x512),
        Some(l1) if l1.pw && l1.dual && l1.n2 == 32 => pick!(eval_hidden_pw16x32d, eval_hidden_pw16x32d_x512),
        Some(l1) if l1.pw && l1.dual => pick!(eval_hidden_pw16x16d, eval_hidden_pw16x16d_x512),
        Some(l1) if l1.pw && l1.n2 == 32 => pick!(eval_hidden_pw16x32, eval_hidden_pw16x32_x512),
        Some(l1) if l1.pw && l1.n2 == 16 => pick!(eval_hidden_pw16x16, eval_hidden_pw16x16_x512),
        Some(l1) if l1.pw => pick!(eval_hidden_pw16, eval_hidden_pw16_x512),
        Some(l1) if l1.dual && l1.n2 == 32 => pick!(eval_hidden16x32d, eval_hidden16x32d_x512),
        Some(l1) if l1.dual => pick!(eval_hidden16x16d, eval_hidden16x16d_x512),
        Some(l1) if l1.n2 == 32 => pick!(eval_hidden16x32, eval_hidden16x32_x512),
        Some(l1) if l1.n2 == 16 => pick!(eval_hidden16x16, eval_hidden16x16_x512),
        Some(l1) if l1.n == 8 => pick!(eval_hidden8, eval_hidden8_x512),
        Some(_) => pick!(eval_hidden16, eval_hidden16_x512),
    }
}

#[inline(always)]
fn eval_hidden<const H: usize, const L: usize, const L2: usize, const PW: bool, const DUAL: bool, const W: bool>(
    n: &Network,
    l1: &Hidden,
    acc: &Acc,
    pos: &Position,
    s: &mut Scratch,
) -> i32 {
    let h = hidden::<H>(n);
    // Hidden-layer inputs: h per perspective (SCReLU) or h/2 (pairwise).
    let inl = if PW { h } else { 2 * h };
    let bucket = n.bucket_of[pos.occ().count_ones() as usize] as usize;
    let Scratch { x, nz } = s;
    let nz = &mut nz[..];
    let count = if PW {
        let (us, them) = (acc.side(pos.stm, h), acc.side(pos.stm ^ 1, h));
        if n.qa == 255 && l1.shift == 9 {
            unsafe { to_u8_pw_nz_w::<W>(us, them, &mut x.0[..h], nz) }
        } else {
            to_u8_pw_scalar(us, &mut x.0[..h / 2], n.qa, l1.shift);
            to_u8_pw_scalar(them, &mut x.0[h / 2..h], n.qa, l1.shift);
            unsafe { scan_nz_w::<W>(&x.0[..h], nz) }
        }
    } else if n.qa == 255 && l1.shift == 9 {
        // Converts and lists the non-zero groups in one pass.
        unsafe { to_u8_nz_w::<W>(acc.side(pos.stm, h), acc.side(pos.stm ^ 1, h), &mut x.0[..2 * h], nz) }
    } else {
        to_u8_scalar(acc.side(pos.stm, h), &mut x.0[..h], n.qa, l1.shift);
        to_u8_scalar(acc.side(pos.stm ^ 1, h), &mut x.0[h..2 * h], n.qa, l1.shift);
        unsafe { scan_nz_w::<W>(&x.0[..2 * h], nz) }
    };
    // A shared hidden layer has one block for all buckets (branch-free).
    let b1i = bucket & !(l1.shared as usize).wrapping_neg();
    let w = &l1.w1[b1i * L * inl..(b1i + 1) * L * inl];
    let z = unsafe { l1_product::<L, W>(&x.0[..inl], &nz[..count + 8], count, w) };
    let k = 1.0 / (l1.in_scale * l1.w_scale);
    // The float layers, 8 lanes at a time with AVX2 (every build has it; the
    // x86-64-v3 baseline). Separate multiply and add (no FMA) and a fixed
    // reduction order: every ISA gives the same result.
    let out = unsafe { hidden_float::<L, L2, DUAL>(l1, &z, k, b1i, bucket) };
    // Linear skip: the last neuron's pre-activation (its second-layer
    // weights are zero, so its SCReLU above adds nothing).
    let out = out + l1.skip_k * (z[L - 1] as f32 * k + l1.b1[b1i][L - 1]);
    (out * n.scale as f32) as i32
}

/// After the int8 product z: SCReLU of the first hidden layer (L neurons),
/// then either the output layer, or the second hidden layer (L2 neurons,
/// SCReLU) and the output layer. Returns the output before scaling.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hidden_float<const L: usize, const L2: usize, const DUAL: bool>(
    l1: &Hidden,
    z: &[i32; L1_SIZE],
    k: f32,
    b1i: usize,
    bucket: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let (zero, one, kv) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0), _mm256_set1_ps(k));
    let screlu = |v: __m256| {
        let c = _mm256_min_ps(_mm256_max_ps(v, zero), one);
        _mm256_mul_ps(c, c)
    };
    // First hidden layer activations, 8 at a time.
    let b1 = &l1.b1[b1i];
    let lin = &l1.lin[bucket];
    let mut v1 = [zero; L1_SIZE / 8];
    let mut c1 = [zero; L1_SIZE / 8]; // CReLU of the same pre-activations (dual)
                                      // Pre-activation readout (zero weights for nets without one).
    let mut acc = zero;
    for c in 0..L / 8 {
        let zi = _mm256_loadu_si256(z.as_ptr().add(8 * c) as *const __m256i);
        let pre = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(zi), kv), _mm256_loadu_ps(b1.as_ptr().add(8 * c)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(pre, _mm256_loadu_ps(lin.as_ptr().add(8 * c))));
        v1[c] = screlu(pre);
        if DUAL {
            c1[c] = _mm256_min_ps(_mm256_max_ps(pre, zero), one);
        }
    }
    if L2 == 0 {
        let w2 = &l1.w2[bucket];
        for c in 0..L / 8 {
            acc = _mm256_add_ps(acc, _mm256_mul_ps(v1[c], _mm256_loadu_ps(w2.as_ptr().add(8 * c))));
        }
    } else {
        debug_assert!(L >= 16); // the loader allows a second layer only after 16 or 32 neurons
        let (wq, bm, wo) = (&l1.wq[bucket], &l1.bm[bucket], &l1.wo[bucket]);
        // Second-layer inputs as i16 at L2_QA (cvtps rounds to nearest even):
        // SCReLU (L), then CReLU (L) when dual. packs_epi32 interleaves the two
        // halves per 128-bit lane; the permute restores input order.
        let qa = _mm256_set1_ps(L2_QA);
        let pack = |a: __m256, b: __m256| {
            let x =
                _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a, qa)), _mm256_cvtps_epi32(_mm256_mul_ps(b, qa)));
            _mm256_permute4x64_epi64::<0b11_01_10_00>(x)
        };
        let mut q = [0i16; 2 * L1_SIZE];
        for c in 0..L / 16 {
            _mm256_storeu_si256(q.as_mut_ptr().add(16 * c) as *mut __m256i, pack(v1[2 * c], v1[2 * c + 1]));
            if DUAL {
                _mm256_storeu_si256(q.as_mut_ptr().add(L + 16 * c) as *mut __m256i, pack(c1[2 * c], c1[2 * c + 1]));
            }
        }
        // Two inputs per step: the pair broadcast to every i32 lane, times the
        // pair-interleaved weights, both products summed into each neuron.
        let qp = q.as_ptr() as *const i32;
        let mut u = [_mm256_setzero_si256(); L2_MAX / 8];
        for p in 0..if DUAL { L } else { L / 2 } {
            let x = _mm256_set1_epi32(qp.add(p).read_unaligned());
            for c in 0..L2 / 8 {
                let w = _mm256_loadu_si256(wq[p].as_ptr().add(16 * c) as *const __m256i);
                u[c] = _mm256_add_epi32(u[c], _mm256_madd_epi16(x, w));
            }
        }
        let kq = _mm256_set1_ps(l1.kq[bucket]);
        for c in 0..L2 / 8 {
            let uf =
                _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(u[c]), kq), _mm256_loadu_ps(bm.as_ptr().add(8 * c)));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(screlu(uf), _mm256_loadu_ps(wo.as_ptr().add(8 * c))));
        }
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    l1.b2[bucket] + ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5])) + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]))
}

/// NEON version of hidden_float: the AVX2 version's 8 lanes as two 4-lane
/// halves, with the same operations in the same order per lane (separate
/// multiply and add, never fused) and the same final reduction. Vectors of 4
/// outputs alternate between the two accumulator halves, so each lane sums
/// the same outputs in the same order as in the 8-lane version. maxnm/minnm
/// clamp as max/min do (finite inputs; -0 and +0 both clamp to +0).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn hidden_float<const L: usize, const L2: usize, const DUAL: bool>(
    l1: &Hidden,
    z: &[i32; L1_SIZE],
    k: f32,
    b1i: usize,
    bucket: usize,
) -> f32 {
    use std::arch::aarch64::*;
    let (zero, one, kv) = (vdupq_n_f32(0.0), vdupq_n_f32(1.0), vdupq_n_f32(k));
    let clamp = |v: float32x4_t| vminnmq_f32(vmaxnmq_f32(v, zero), one);
    let screlu = |v: float32x4_t| {
        let c = clamp(v);
        vmulq_f32(c, c)
    };
    // First hidden layer activations, 4 at a time.
    let b1 = &l1.b1[b1i];
    let lin = &l1.lin[bucket];
    let mut v1 = [zero; L1_SIZE / 4];
    let mut c1 = [zero; L1_SIZE / 4]; // CReLU of the same pre-activations (dual)
                                      // acc[0] is the 8-lane accumulator's lanes 0-3, acc[1] lanes 4-7. It
                                      // starts with the pre-activation readout (zero weights for nets without one).
    let mut acc = [zero; 2];
    for c in 0..L / 4 {
        let zi = vld1q_s32(z.as_ptr().add(4 * c));
        let pre = vaddq_f32(vmulq_f32(vcvtq_f32_s32(zi), kv), vld1q_f32(b1.as_ptr().add(4 * c)));
        acc[c % 2] = vaddq_f32(acc[c % 2], vmulq_f32(pre, vld1q_f32(lin.as_ptr().add(4 * c))));
        v1[c] = screlu(pre);
        if DUAL {
            c1[c] = clamp(pre);
        }
    }
    if L2 == 0 {
        let w2 = &l1.w2[bucket];
        for c in 0..L / 4 {
            acc[c % 2] = vaddq_f32(acc[c % 2], vmulq_f32(v1[c], vld1q_f32(w2.as_ptr().add(4 * c))));
        }
    } else {
        let (wq, bm, wo) = (&l1.wq[bucket], &l1.bm[bucket], &l1.wo[bucket]);
        // Second-layer inputs as i16 at L2_QA (vcvtn rounds to nearest even,
        // as the x86 version): SCReLU (L), then CReLU (L) when dual.
        let qa = vdupq_n_f32(L2_QA);
        let mut q = [0i16; 2 * L1_SIZE];
        for c in 0..L / 4 {
            vst1_s16(q.as_mut_ptr().add(4 * c), vmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1[c], qa))));
            if DUAL {
                vst1_s16(q.as_mut_ptr().add(L + 4 * c), vmovn_s32(vcvtnq_s32_f32(vmulq_f32(c1[c], qa))));
            }
        }
        // Two inputs per step against the pair-interleaved weights: lo holds
        // neurons 4c, 4c+1 and hi 4c+2, 4c+3, each as (input 2p, input 2p+1)
        // partial sums, added pairwise at the end. Integer sums are exact, so
        // this matches the x86 version.
        let qp = q.as_ptr() as *const i32;
        let (mut lo, mut hi) = ([vdupq_n_s32(0); L2_MAX / 4], [vdupq_n_s32(0); L2_MAX / 4]);
        for p in 0..if DUAL { L } else { L / 2 } {
            let x = vreinterpretq_s16_s32(vdupq_n_s32(qp.add(p).read_unaligned()));
            for c in 0..L2 / 4 {
                let w = vld1q_s16(wq[p].as_ptr().add(8 * c));
                lo[c] = vmlal_s16(lo[c], vget_low_s16(x), vget_low_s16(w));
                hi[c] = vmlal_high_s16(hi[c], x, w);
            }
        }
        let kq = vdupq_n_f32(l1.kq[bucket]);
        for c in 0..L2 / 4 {
            let s = vcvtq_f32_s32(vpaddq_s32(lo[c], hi[c]));
            let uf = vaddq_f32(vmulq_f32(s, kq), vld1q_f32(bm.as_ptr().add(4 * c)));
            acc[c % 2] = vaddq_f32(acc[c % 2], vmulq_f32(screlu(uf), vld1q_f32(wo.as_ptr().add(4 * c))));
        }
    }
    // (l0 + l4, l1 + l5, l2 + l6, l3 + l7), then the same sums as the x86 version.
    let s = vaddq_f32(acc[0], acc[1]);
    let p = vpaddq_f32(s, s);
    l1.b2[bucket] + vgetq_lane_f32(p, 0) + vgetq_lane_f32(p, 1)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn hidden_float<const L: usize, const L2: usize, const DUAL: bool>(
    l1: &Hidden,
    z: &[i32; L1_SIZE],
    k: f32,
    b1i: usize,
    bucket: usize,
) -> f32 {
    hidden_float_portable::<L, L2, DUAL>(l1, z, k, b1i, bucket)
}

/// Portable version of hidden_float with the same operations in the same
/// order per lane (8 lanes; separate multiply and add; the same final
/// reduction), so it gives the same result as the SIMD versions (l1check
/// compares them).
#[inline(always)]
fn hidden_float_portable<const L: usize, const L2: usize, const DUAL: bool>(
    l1: &Hidden,
    z: &[i32; L1_SIZE],
    k: f32,
    b1i: usize,
    bucket: usize,
) -> f32 {
    let screlu = |v: f32| {
        let c = v.max(0.0).min(1.0);
        c * c
    };
    let b1 = &l1.b1[b1i];
    let lin = &l1.lin[bucket];
    // Second-layer inputs: SCReLU (L), then CReLU (L) when dual.
    let mut v1 = [0f32; 2 * L1_SIZE];
    // Pre-activation readout, in the AVX2 version's lane order.
    let mut acc = [0f32; 8];
    for i in 0..L {
        let pre = z[i] as f32 * k + b1[i];
        acc[i % 8] = acc[i % 8] + pre * lin[i];
        v1[i] = screlu(pre);
        if DUAL {
            v1[L + i] = pre.max(0.0).min(1.0);
        }
    }
    if L2 == 0 {
        let w2 = &l1.w2[bucket];
        for i in 0..L {
            acc[i % 8] = acc[i % 8] + v1[i] * w2[i];
        }
    } else {
        let (wq, bm, wo) = (&l1.wq[bucket], &l1.bm[bucket], &l1.wo[bucket]);
        let mut u = [0i32; L2_MAX];
        for p in 0..if DUAL { L } else { L / 2 } {
            let (x0, x1) =
                ((v1[2 * p] * L2_QA).round_ties_even() as i32, (v1[2 * p + 1] * L2_QA).round_ties_even() as i32);
            for j in 0..L2 {
                u[j] += x0 * wq[p][2 * j] as i32 + x1 * wq[p][2 * j + 1] as i32;
            }
        }
        for j in 0..L2 {
            let uf = u[j] as f32 * l1.kq[bucket] + bm[j];
            acc[j % 8] = acc[j % 8] + screlu(uf) * wo[j];
        }
    }
    l1.b2[bucket] + ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// Portable kernels (targets without SIMD versions): the same results as the
/// SIMD ones.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn to_u8_255_9(a: &[i16], x: &mut [u8]) {
    to_u8_scalar(a, x, 255, 9)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn to_u8_pw_nz_255_9(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    let half = a0.len() / 2;
    to_u8_pw_scalar(a0, &mut x[..half], 255, 9);
    to_u8_pw_scalar(a1, &mut x[half..2 * half], 255, 9);
    scan_nz(&x[..2 * half], nz)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn to_u8_nz_255_9(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    let h = a0.len();
    to_u8_scalar(a0, &mut x[..h], 255, 9);
    to_u8_scalar(a1, &mut x[h..2 * h], 255, 9);
    scan_nz(&x[..2 * h], nz)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn scan_nz(x: &[u8], nz: &mut [u16]) -> usize {
    scan_nz_scalar(x, nz)
}

/// Portable scan_nz (the reference l1check compares the SIMD scans against).
fn scan_nz_scalar(x: &[u8], nz: &mut [u16]) -> usize {
    let mut count = 0;
    for (g, c) in x.chunks_exact(4).enumerate() {
        nz[count] = g as u16;
        count += (c != [0, 0, 0, 0]) as usize;
    }
    count
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn l1_product_portable(x: &[u8], nz: &[u16], count: usize, w: &[i8], l: usize) -> [i32; L1_SIZE] {
    let mut z = [0i32; L1_SIZE];
    for &g in &nz[..count] {
        let g = g as usize;
        let wg = &w[g * l * 4..(g + 1) * l * 4];
        for n in 0..l {
            for j in 0..4 {
                z[n] += x[4 * g + j] as i32 * wg[n * 4 + j] as i32;
            }
        }
    }
    z
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn l1_product16<const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    l1_product_portable(x, nz, count, w, 16)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn l1_product8<const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    l1_product_portable(x, nz, count, w, 8)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn l1_product32<const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    l1_product_portable(x, nz, count, w, 32)
}

/// clamp(a, 0, qa)^2 >> shift, rounded to nearest, as u8 (load() checks it
/// fits 0..127). Rounding rather than flooring halves the quantisation error
/// of the hidden layer's inputs and removes its downward bias. The usual
/// QA 255 / shift 9 has SIMD versions; a.len() is a multiple of 32.
fn to_u8_scalar(a: &[i16], x: &mut [u8], qa: i32, shift: u32) {
    for (o, &v) in x.iter_mut().zip(a) {
        let c = (v as i32).clamp(0, qa);
        *o = round_shift(c * c, shift) as u8;
    }
}

/// Pairwise: x[i] = (clamp(a[i]) * clamp(a[i + h/2])) >> shift, rounded,
/// h/2 outputs.
fn to_u8_pw_scalar(a: &[i16], x: &mut [u8], qa: i32, shift: u32) {
    let half = a.len() / 2;
    for i in 0..half {
        let (c1, c2) = ((a[i] as i32).clamp(0, qa), (a[half + i] as i32).clamp(0, qa));
        x[i] = round_shift(c1 * c2, shift) as u8;
    }
}

/// v >> shift, rounded to nearest (half up).
#[inline(always)]
fn round_shift(v: i32, shift: u32) -> i32 {
    (v + ((1 << shift) >> 1)) >> shift
}

/// QA 255, shift 9: (c * c + 256) >> 9 = mulhrs_i16(c << 6, c), the rounding
/// high product (64 * c * c + 2^14) >> 15; c << 6 fits i16 and the result is
/// at most 127.
#[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn to_u8_255_9_x512(a: &[i16], x: &mut [u8]) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let qa = _mm512_set1_epi16(255);
    // packus works within 128-bit lanes; this puts the 64-bit pieces back in order.
    let order = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
    for i in (0..a.len()).step_by(64) {
        let sq = |o: usize| {
            let c =
                _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(a.as_ptr().add(o) as *const __m512i), zero), qa);
            _mm512_mulhrs_epi16(_mm512_slli_epi16(c, 6), c)
        };
        let (lo, hi) = (sq(i), if i + 32 < a.len() { sq(i + 32) } else { zero });
        let p = _mm512_permutexvar_epi64(order, _mm512_packus_epi16(lo, hi));
        if i + 64 <= a.len() {
            _mm512_storeu_si512(x.as_mut_ptr().add(i) as *mut __m512i, p);
        } else {
            _mm256_storeu_si256(x.as_mut_ptr().add(i) as *mut __m256i, _mm512_castsi512_si256(p));
        }
    }
}

/// to_u8 (QA 255, shift 9) of both perspectives into x (a0 then a1), listing
/// the non-zero 4-input groups in nz as each 64-byte block is produced (no
/// second pass over x). Returns the number of groups listed.
#[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn to_u8_nz_255_9_x512(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let qa = _mm512_set1_epi16(255);
    let order = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
    let mut count = 0;
    for (half, a) in [a0, a1].into_iter().enumerate() {
        let base = half * a0.len();
        for i in (0..a.len()).step_by(64) {
            let sq = |o: usize| {
                let c = _mm512_min_epi16(
                    _mm512_max_epi16(_mm512_loadu_si512(a.as_ptr().add(o) as *const __m512i), zero),
                    qa,
                );
                _mm512_mulhrs_epi16(_mm512_slli_epi16(c, 6), c)
            };
            let (lo, hi) = (sq(i), if i + 32 < a.len() { sq(i + 32) } else { zero });
            let p = _mm512_permutexvar_epi64(order, _mm512_packus_epi16(lo, hi));
            let o = base + i;
            if i + 64 <= a.len() {
                _mm512_storeu_si512(x.as_mut_ptr().add(o) as *mut __m512i, p);
            } else {
                _mm256_storeu_si256(x.as_mut_ptr().add(o) as *mut __m256i, _mm512_castsi512_si256(p));
            }
            // The upper half of p is zero past the end of a.
            let m = _mm512_test_epi32_mask(p, p) as u32;
            count = push_nz(nz, count, m & 0xff, (o / 4) as u16);
            count = push_nz(nz, count, m >> 8, (o / 4) as u16 + 8);
        }
    }
    count
}

/// Pairwise version of to_u8_nz_255_9: per perspective, the first half times
/// the second half, (c1 * c2 + 256) >> 9 = mulhrs_i16(c1 << 6, c2); h/2 outputs each
/// (h/2 is a multiple of 64).
#[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn to_u8_pw_nz_255_9_x512(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let qa = _mm512_set1_epi16(255);
    let order = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
    let half = a0.len() / 2;
    let mut count = 0;
    for (p, a) in [a0, a1].into_iter().enumerate() {
        let base = p * half;
        let clamp = |o: usize| {
            _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(a.as_ptr().add(o) as *const __m512i), zero), qa)
        };
        for i in (0..half).step_by(64) {
            let prod = |o: usize| _mm512_mulhrs_epi16(_mm512_slli_epi16(clamp(o), 6), clamp(half + o));
            let q = _mm512_permutexvar_epi64(order, _mm512_packus_epi16(prod(i), prod(i + 32)));
            let o = base + i;
            _mm512_storeu_si512(x.as_mut_ptr().add(o) as *mut __m512i, q);
            let m = _mm512_test_epi32_mask(q, q) as u32;
            count = push_nz(nz, count, m & 0xff, (o / 4) as u16);
            count = push_nz(nz, count, m >> 8, (o / 4) as u16 + 8);
        }
    }
    count
}

/// AVX2 version of to_u8_pw_nz_255_9.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn to_u8_pw_nz_255_9(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(255);
    let half = a0.len() / 2;
    let mut count = 0;
    for (p, a) in [a0, a1].into_iter().enumerate() {
        let base = p * half;
        let clamp = |o: usize| {
            _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(a.as_ptr().add(o) as *const __m256i), zero), qa)
        };
        for i in (0..half).step_by(32) {
            let prod = |o: usize| _mm256_mulhrs_epi16(_mm256_slli_epi16(clamp(o), 6), clamp(half + o));
            let q = _mm256_permute4x64_epi64(_mm256_packus_epi16(prod(i), prod(i + 16)), 0b11_01_10_00);
            let o = base + i;
            _mm256_storeu_si256(x.as_mut_ptr().add(o) as *mut __m256i, q);
            let m = !(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(q, zero))) as u32) & 0xff;
            count = push_nz(nz, count, m, (o / 4) as u16);
        }
    }
    count
}

/// AVX2 version of to_u8_nz_255_9.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn to_u8_nz_255_9(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(255);
    let mut count = 0;
    for (half, a) in [a0, a1].into_iter().enumerate() {
        let base = half * a0.len();
        for i in (0..a.len()).step_by(32) {
            let sq = |o: usize| {
                let c = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(a.as_ptr().add(o) as *const __m256i), zero),
                    qa,
                );
                _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 6), c)
            };
            let p = _mm256_permute4x64_epi64(_mm256_packus_epi16(sq(i), sq(i + 16)), 0b11_01_10_00);
            let o = base + i;
            _mm256_storeu_si256(x.as_mut_ptr().add(o) as *mut __m256i, p);
            let m = !(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(p, zero))) as u32) & 0xff;
            count = push_nz(nz, count, m, (o / 4) as u16);
        }
    }
    count
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn to_u8_255_9(a: &[i16], x: &mut [u8]) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(255);
    for i in (0..a.len()).step_by(32) {
        let sq = |o: usize| {
            let c =
                _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(a.as_ptr().add(o) as *const __m256i), zero), qa);
            _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 6), c)
        };
        // packus interleaves the 128-bit lanes; permute4x64 restores the order.
        let p = _mm256_permute4x64_epi64(_mm256_packus_epi16(sq(i), sq(i + 16)), 0b11_01_10_00);
        _mm256_storeu_si256(x.as_mut_ptr().add(i) as *mut __m256i, p);
    }
}

/// For each 8-bit mask, the positions of its set bits (unused slots 0): lets
/// the kernels list non-zero input groups without a branch per group.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static NZ_TABLE: [[u16; 8]; 256] = {
    let mut t = [[0u16; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut k, mut b) = (0, 0);
        while b < 8 {
            if m & (1 << b) != 0 {
                t[m][k] = b as u16;
                k += 1;
            }
            b += 1;
        }
        m += 1;
    }
    t
};

/// Appends the indices (base + bit) of the set bits of the 8-bit mask m to
/// nz at count, with one 16-byte store; returns the new count. nz needs 8
/// slots of slack past the last real entry.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn push_nz(nz: &mut [u16], count: usize, m: u32, base: u16) -> usize {
    use std::arch::x86_64::*;
    let idx = _mm_add_epi16(
        _mm_loadu_si128(NZ_TABLE.get_unchecked(m as usize).as_ptr() as *const __m128i),
        _mm_set1_epi16(base as i16),
    );
    _mm_storeu_si128(nz.as_mut_ptr().add(count) as *mut __m128i, idx);
    count + m.count_ones() as usize
}

/// z[n] = sum_i x[i] * w[n][i] for the L1_SIZE outputs, with w in the
/// [in / 4][out][in % 4] layout. x.len() is a multiple of 64. (Scan, then
/// product; eval_hidden fuses the scan into the u8 conversion instead.)
#[inline(always)]
fn l1_matmul<const L: usize, const W: bool>(x: &[u8], w: &[i8]) -> [i32; L1_SIZE] {
    let mut nz = [0u16; 2 * MAX_H / 4 + 8];
    unsafe {
        let count = scan_nz_w::<W>(x, &mut nz);
        l1_product::<L, W>(x, &nz[..count + 8], count, w)
    }
}

/// Lists the 4-input groups of x with any non-zero input; returns the count.
#[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn scan_nz_x512(x: &[u8], nz: &mut [u16]) -> usize {
    use std::arch::x86_64::*;
    let mut count = 0;
    for c in (0..x.len()).step_by(64) {
        let v = _mm512_loadu_si512(x.as_ptr().add(c) as *const __m512i);
        let m = _mm512_test_epi32_mask(v, v) as u32;
        count = push_nz(nz, count, m & 0xff, (c / 4) as u16);
        count = push_nz(nz, count, m >> 8, (c / 4) as u16 + 8);
    }
    count
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn scan_nz(x: &[u8], nz: &mut [u16]) -> usize {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let mut count = 0;
    for c in (0..x.len()).step_by(32) {
        let v = _mm256_loadu_si256(x.as_ptr().add(c) as *const __m256i);
        let m = !(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) as u32) & 0xff;
        count = push_nz(nz, count, m, (c / 4) as u16);
    }
    count
}

/// AVX-512: one register holds all 16 outputs; each group of 4 inputs is a
/// broadcast and one VNNI dpbusd (the AVX-512 kernels need VNNI; without it
/// the AVX2 ones run). Inputs are
/// at most 127 and weights within +-127, so maddubs's i16 sums can't overflow.
#[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn l1_product16_x512(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    use std::arch::x86_64::*;
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    let mut s0 = _mm512_setzero_si512();
    let mut s1 = _mm512_setzero_si512();
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[inline]
    unsafe fn step(s: __m512i, xg: i32, wg: *const i8) -> __m512i {
        let xb = _mm512_set1_epi32(xg);
        let wv = _mm512_load_si512(wg as *const __m512i);
        _mm512_dpbusd_epi32(s, xb, wv)
    }
    // SCReLU leaves most inputs at zero: only the listed groups of 4 with any
    // non-zero input are used (the others' weights aren't even loaded).
    // Four accumulators so consecutive dpbusds don't wait on each other.
    let mut s2 = _mm512_setzero_si512();
    let mut s3 = _mm512_setzero_si512();
    let g = |i: usize| *nz.get_unchecked(i) as usize;
    let mut i = 0;
    while i + 3 < count {
        let (g0, g1, g2, g3) = (g(i), g(i + 1), g(i + 2), g(i + 3));
        s0 = step(s0, xp.add(g0).read_unaligned(), wp.add(g0 * 64));
        s1 = step(s1, xp.add(g1).read_unaligned(), wp.add(g1 * 64));
        s2 = step(s2, xp.add(g2).read_unaligned(), wp.add(g2 * 64));
        s3 = step(s3, xp.add(g3).read_unaligned(), wp.add(g3 * 64));
        i += 4;
    }
    while i < count {
        let g0 = g(i);
        s0 = step(s0, xp.add(g0).read_unaligned(), wp.add(g0 * 64));
        i += 1;
    }
    let mut z = [0i32; L1_SIZE];
    _mm512_storeu_si512(
        z.as_mut_ptr() as *mut __m512i,
        _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3)),
    );
    z
}

/// AVX2: two registers of 8 outputs; per group of 4 inputs, maddubs + madd.
/// acc + Σ (u8 x) · (i8 w) over each 4-byte group, per 32-bit lane: one
/// vpdpbusd with AVX-VNNI (VEX, e.g. Alder Lake and later without AVX-512),
/// else maddubs + madd + add. Same result either way: x <= 127 and |w| <= 127
/// keep maddubs's i16 pair sums (at most 32258) from saturating.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dpbusd256(
    acc: std::arch::x86_64::__m256i,
    x: std::arch::x86_64::__m256i,
    w: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    #[cfg(target_feature = "avxvnni")]
    {
        _mm256_dpbusd_avx_epi32(acc, x, w)
    }
    #[cfg(not(target_feature = "avxvnni"))]
    {
        _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), _mm256_set1_epi16(1)))
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn l1_product16<const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    use std::arch::x86_64::*;
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    let mut a = [_mm256_setzero_si256(); 4];
    // Only the listed non-zero groups (see the AVX-512 version).
    let mut step = |k: usize, g: usize| {
        let xb = _mm256_set1_epi32(xp.add(g).read_unaligned());
        let w0 = _mm256_load_si256(wp.add(g * 64) as *const __m256i);
        let w1 = _mm256_load_si256(wp.add(g * 64 + 32) as *const __m256i);
        a[2 * k] = dpbusd256(a[2 * k], xb, w0);
        a[2 * k + 1] = dpbusd256(a[2 * k + 1], xb, w1);
    };
    let mut i = 0;
    while i + 1 < count {
        step(0, *nz.get_unchecked(i) as usize);
        step(1, *nz.get_unchecked(i + 1) as usize);
        i += 2;
    }
    if i < count {
        step(0, *nz.get_unchecked(i) as usize);
    }
    let mut z = [0i32; L1_SIZE];
    _mm256_storeu_si256(z.as_mut_ptr() as *mut __m256i, _mm256_add_epi32(a[0], a[2]));
    _mm256_storeu_si256(z.as_mut_ptr().add(8) as *mut __m256i, _mm256_add_epi32(a[1], a[3]));
    z
}

/// AVX-512, 32 outputs: a group's 128-byte weight row is two registers; per
/// listed group, one broadcast and two VNNI dpbusds. Two groups per step into
/// separate accumulators (four chains).
#[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn l1_product32_x512(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    use std::arch::x86_64::*;
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    let mut a = [_mm512_setzero_si512(); 4];
    let mut step = |k: usize, g: usize| {
        let xb = _mm512_set1_epi32(xp.add(g).read_unaligned());
        let w0 = _mm512_load_si512(wp.add(g * 128) as *const __m512i);
        let w1 = _mm512_load_si512(wp.add(g * 128 + 64) as *const __m512i);
        a[2 * k] = _mm512_dpbusd_epi32(a[2 * k], xb, w0);
        a[2 * k + 1] = _mm512_dpbusd_epi32(a[2 * k + 1], xb, w1);
    };
    let mut i = 0;
    while i + 1 < count {
        step(0, *nz.get_unchecked(i) as usize);
        step(1, *nz.get_unchecked(i + 1) as usize);
        i += 2;
    }
    if i < count {
        step(0, *nz.get_unchecked(i) as usize);
    }
    let mut z = [0i32; L1_SIZE];
    _mm512_storeu_si512(z.as_mut_ptr() as *mut __m512i, _mm512_add_epi32(a[0], a[2]));
    _mm512_storeu_si512(z.as_mut_ptr().add(16) as *mut __m512i, _mm512_add_epi32(a[1], a[3]));
    z
}

/// AVX2, 32 outputs: four registers of 8 outputs per group.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn l1_product32<const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    use std::arch::x86_64::*;
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    let mut a = [_mm256_setzero_si256(); 8];
    let mut step = |k: usize, g: usize| {
        let xb = _mm256_set1_epi32(xp.add(g).read_unaligned());
        for j in 0..4 {
            let wv = _mm256_load_si256(wp.add(g * 128 + 32 * j) as *const __m256i);
            a[4 * k + j] = dpbusd256(a[4 * k + j], xb, wv);
        }
    };
    let mut i = 0;
    while i + 1 < count {
        step(0, *nz.get_unchecked(i) as usize);
        step(1, *nz.get_unchecked(i + 1) as usize);
        i += 2;
    }
    if i < count {
        step(0, *nz.get_unchecked(i) as usize);
    }
    let mut z = [0i32; L1_SIZE];
    for j in 0..4 {
        _mm256_storeu_si256(z.as_mut_ptr().add(8 * j) as *mut __m256i, _mm256_add_epi32(a[j], a[4 + j]));
    }
    z
}

/// The hidden-layer product for L (8, 16 or 32) outputs; outputs past L are 0.
/// W picks the wide kernels (see `wide`): separate functions on x86-64, the
/// sdot form of the NEON ones on aarch64 (elsewhere W is unused).
#[inline(always)]
unsafe fn l1_product<const L: usize, const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    #[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
    if W {
        return match L {
            8 => l1_product8_x512(x, nz, count, w),
            32 => l1_product32_x512(x, nz, count, w),
            _ => l1_product16_x512(x, nz, count, w),
        };
    }
    match L {
        8 => l1_product8::<W>(x, nz, count, w),
        32 => l1_product32::<W>(x, nz, count, w),
        _ => l1_product16::<W>(x, nz, count, w),
    }
}

// Kernel width: W = true picks the wide kernels (AVX-512 with VNNI on
// x86-64, sdot on aarch64). It is a constant in each instantiation, so the
// choice compiles away; the W = true code only runs in the wide eval entry
// points, chosen at net load on CPUs that have the features (`wide`), whose
// target features let these kernels inline.

#[inline(always)]
unsafe fn to_u8_nz_w<const W: bool>(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    #[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
    if W {
        return to_u8_nz_255_9_x512(a0, a1, x, nz);
    }
    to_u8_nz_255_9(a0, a1, x, nz)
}

#[inline(always)]
unsafe fn to_u8_pw_nz_w<const W: bool>(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    #[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
    if W {
        return to_u8_pw_nz_255_9_x512(a0, a1, x, nz);
    }
    to_u8_pw_nz_255_9(a0, a1, x, nz)
}

#[inline(always)]
unsafe fn scan_nz_w<const W: bool>(x: &[u8], nz: &mut [u16]) -> usize {
    #[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
    if W {
        return scan_nz_x512(x, nz);
    }
    scan_nz(x, nz)
}

#[inline(always)]
unsafe fn to_u8_255_9_w<const W: bool>(a: &[i16], x: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
    if W {
        return to_u8_255_9_x512(a, x);
    }
    to_u8_255_9(a, x)
}

/// Whether this CPU runs the wide kernels. On x86-64 those are the AVX-512
/// ones, which need AVX-512 F, BW and VNNI (they use VNNI's dpbusd; CPUs
/// with AVX-512 but no VNNI run the AVX2 ones); on aarch64 the NEON kernels
/// with sdot, which needs the dot-product extension (every Apple core and
/// most Arm cores since ARMv8.2; the Cortex-A53/A72 of a Raspberry Pi 3/4
/// lack it; so does a build with a compiler older than Rust 1.98, which
/// has no stable sdot intrinsic). INCIPIT_ISA=avx2 or neon forces the
/// baseline kernels (for testing both on one machine).
pub fn wide() -> bool {
    #[cfg(wide_kernels)]
    if std::env::var("INCIPIT_ISA").is_ok_and(|v| v == "avx2" || v == "neon") {
        return false;
    }
    #[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(all(target_arch = "aarch64", wide_kernels))]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(wide_kernels))]
    false
}

/// The NNUE kernels in use, for bench and diagnostics.
pub fn kernel_isa() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        if wide() {
            "neon-dotprod"
        } else {
            "neon"
        }
    } else if !cfg!(target_arch = "x86_64") {
        "portable"
    } else if wide() {
        "avx512"
    } else {
        "avx2"
    }
}

/// AVX-512, 8 outputs: a group's weight row is 32 bytes, so two listed groups
/// share one register (one in each half) and one VNNI dpbusd.
#[cfg(all(target_arch = "x86_64", avx512_intrinsics))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn l1_product8_x512(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    use std::arch::x86_64::*;
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[inline]
    unsafe fn step(s: __m512i, xa: i32, xb: i32, wa: *const i8, wb: *const i8) -> __m512i {
        let xv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(xa)), _mm256_set1_epi32(xb), 1);
        let wv = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_load_si256(wa as *const __m256i)),
            _mm256_load_si256(wb as *const __m256i),
            1,
        );
        _mm512_dpbusd_epi32(s, xv, wv)
    }
    let g = |i: usize| *nz.get_unchecked(i) as usize;
    let mut s0 = _mm512_setzero_si512();
    let mut s1 = _mm512_setzero_si512();
    let mut i = 0;
    while i + 3 < count {
        let (g0, g1, g2, g3) = (g(i), g(i + 1), g(i + 2), g(i + 3));
        s0 = step(s0, xp.add(g0).read_unaligned(), xp.add(g1).read_unaligned(), wp.add(g0 * 32), wp.add(g1 * 32));
        s1 = step(s1, xp.add(g2).read_unaligned(), xp.add(g3).read_unaligned(), wp.add(g2 * 32), wp.add(g3 * 32));
        i += 4;
    }
    while i < count {
        // A lone group: the other half multiplies zero inputs.
        let g0 = g(i);
        s0 = step(s0, xp.add(g0).read_unaligned(), 0, wp.add(g0 * 32), wp.add(g0 * 32));
        i += 1;
    }
    let s = _mm512_add_epi32(s0, s1);
    let r = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
    let mut z = [0i32; L1_SIZE];
    _mm256_storeu_si256(z.as_mut_ptr() as *mut __m256i, r);
    z
}

/// AVX2, 8 outputs: one register per group; maddubs + madd.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn l1_product8<const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    use std::arch::x86_64::*;
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    let mut a = [_mm256_setzero_si256(); 4];
    let mut step = |k: usize, g: usize| {
        let xb = _mm256_set1_epi32(xp.add(g).read_unaligned());
        let wv = _mm256_load_si256(wp.add(g * 32) as *const __m256i);
        a[k] = dpbusd256(a[k], xb, wv);
    };
    let mut i = 0;
    while i + 3 < count {
        for k in 0..4 {
            step(k, *nz.get_unchecked(i + k) as usize);
        }
        i += 4;
    }
    while i < count {
        step(0, *nz.get_unchecked(i) as usize);
        i += 1;
    }
    let r = _mm256_add_epi32(_mm256_add_epi32(a[0], a[1]), _mm256_add_epi32(a[2], a[3]));
    let mut z = [0i32; L1_SIZE];
    _mm256_storeu_si256(z.as_mut_ptr() as *mut __m256i, r);
    z
}

/// Scalar reference for the hidden-layer product with `l` outputs (used by
/// `l1check` and the diagnostics).
pub fn l1_matmul_scalar(x: &[u8], w: &[i8], l: usize) -> [i32; L1_SIZE] {
    let mut z = [0i32; L1_SIZE];
    for (g, xs) in x.chunks_exact(4).enumerate() {
        let wg = &w[g * l * 4..(g + 1) * l * 4];
        for n in 0..l {
            for j in 0..4 {
                z[n] += xs[j] as i32 * wg[n * 4 + j] as i32;
            }
        }
    }
    z
}

#[inline(never)]
fn eval_n<const H: usize>(n: &Network, acc: &Acc, pos: &Position) -> i32 {
    let h = hidden::<H>(n);
    let bucket = n.bucket_of[pos.occ().count_ones() as usize] as usize;
    let us = acc.side(pos.stm, h);
    let them = acc.side(pos.stm ^ 1, h);
    let w = &n.ow[bucket * 2 * h..(bucket + 1) * 2 * h];
    // The common quantisation gets constant divisors (cheap multiplies instead
    // of hardware divides); the results are identical.
    let (qa, qb) = if n.qa == 255 && n.qb == 64 { (255, 64) } else { (n.qa, n.qb) };
    if n.screlu {
        let sum = unsafe { dot::<true>(us, &w[..h], qa) + dot::<true>(them, &w[h..], qa) };
        if qa == 255 && qb == 64 {
            (sum / 255 + n.ob[bucket]) * n.scale / (255 * 64)
        } else {
            (sum / qa + n.ob[bucket]) * n.scale / (qa * qb)
        }
    } else {
        let sum = unsafe { dot::<false>(us, &w[..h], qa) + dot::<false>(them, &w[h..], qa) };
        (sum + n.ob[bucket]) * n.scale / (qa * qb)
    }
}

/// Reference implementation of `dot` (below), also the fallback on targets
/// without a SIMD version.
#[cfg_attr(not(test), allow(dead_code))]
fn dot_scalar<const SCRELU: bool>(a: &[i16], w: &[i16], qa: i32) -> i32 {
    let mut s = 0i32;
    for (&x, &w) in a.iter().zip(w) {
        let c = x.clamp(0, qa as i16);
        let m = if SCRELU { c.wrapping_mul(w) } else { w };
        s = s.wrapping_add(c as i32 * m as i32);
    }
    s
}

/// SCReLU: Σ clamp(a, 0, qa)² · w; CReLU: Σ clamp(a, 0, qa) · w, over
/// a.len() values (a multiple of 32). `a` is 64-byte aligned.
///
/// The arithmetic is wrapping throughout: for SCReLU, clamp(a) · w is
/// truncated to i16 before the second multiply, and the i32 sums wrap, so
/// every implementation gives the same result bit for bit (see the test).
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn dot<const SCRELU: bool>(a: &[i16], w: &[i16], qa: i32) -> i32 {
    dot_scalar::<SCRELU>(a, w, qa)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum(s: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(s);
    let hi = _mm256_extracti128_si256(s, 1);
    let x = _mm_add_epi32(lo, hi);
    let x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0b01_00_11_10));
    let x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0b10_11_00_01));
    _mm_cvtsi128_si32(x)
}

/// AVX2 version: two 16-lane accumulators per 32-wide step.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dot<const SCRELU: bool>(a: &[i16], w: &[i16], qa: i32) -> i32 {
    use std::arch::x86_64::*;
    let h = a.len();
    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(qa as i16);
    let mut s0 = _mm256_setzero_si256();
    let mut s1 = _mm256_setzero_si256();
    let mut i = 0;
    while i < h {
        let x0 = _mm256_load_si256(a.as_ptr().add(i) as *const __m256i);
        let x1 = _mm256_load_si256(a.as_ptr().add(i + 16) as *const __m256i);
        let c0 = _mm256_min_epi16(_mm256_max_epi16(x0, zero), qa);
        let c1 = _mm256_min_epi16(_mm256_max_epi16(x1, zero), qa);
        let w0 = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
        let w1 = _mm256_loadu_si256(w.as_ptr().add(i + 16) as *const __m256i);
        if SCRELU {
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_mullo_epi16(c0, w0), c0));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_mullo_epi16(c1, w1), c1));
        } else {
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(c0, w0));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(c1, w1));
        }
        i += 32;
    }
    hsum(_mm256_add_epi32(s0, s1))
}

/// Checks the SIMD hidden-layer kernels against the scalar versions on random
/// accumulators and weights. Returns the number of mismatches.
/// The SIMD kernels of one width (W: the wide set) against the scalar versions,
/// for accumulators `a` (2h values), their scalar u8 conversion x2, int8
/// weights w and sparse inputs xs. Returns the number of mismatches.
fn check_kernels<const W: bool>(a: &[i16], h: usize, x2: &[u8], w: &[i8], xs: &[u8]) -> usize {
    let mut bad = 0;
    let mut x1 = vec![0u8; 2 * h];
    unsafe { to_u8_255_9_w::<W>(a, &mut x1) };
    if x1 != x2 {
        return 1;
    }
    // Fused conversion + scan (two halves) vs conversion then scan.
    let mut x3 = vec![0u8; 2 * h];
    let mut nz1 = vec![0u16; 2 * h / 4 + 8];
    let mut nz2 = vec![0u16; 2 * h / 4 + 8];
    let c1 = unsafe { to_u8_nz_w::<W>(&a[..h], &a[h..], &mut x3, &mut nz1) };
    let c2 = scan_nz_scalar(x2, &mut nz2);
    if x3 != x2 || c1 != c2 || nz1[..c1] != nz2[..c2] {
        return 1;
    }
    let c3 = unsafe { scan_nz_w::<W>(x2, &mut nz1) };
    if c3 != c2 || nz1[..c3] != nz2[..c2] {
        return 1;
    }
    // Pairwise conversion + scan vs scalar (h/2 per perspective).
    if h % 128 == 0 {
        let mut p1 = vec![0u8; h];
        let mut p2 = vec![0u8; h];
        let mut pz1 = vec![0u16; h / 4 + 8];
        let mut pz2 = vec![0u16; h / 4 + 8];
        let d1 = unsafe { to_u8_pw_nz_w::<W>(&a[..h], &a[h..], &mut p1, &mut pz1) };
        to_u8_pw_scalar(&a[..h], &mut p2[..h / 2], 255, 9);
        to_u8_pw_scalar(&a[h..], &mut p2[h / 2..], 255, 9);
        let d2 = scan_nz_scalar(&p2, &mut pz2);
        if p1 != p2 || d1 != d2 || pz1[..d1] != pz2[..d2] {
            return 1;
        }
    }
    for x in [x2, xs] {
        if l1_matmul::<32, W>(x, w) != l1_matmul_scalar(x, w, 32) {
            bad += 1;
        }
        if l1_matmul::<16, W>(x, &w[..16 * 2 * h]) != l1_matmul_scalar(x, &w[..16 * 2 * h], 16) {
            bad += 1;
        }
        if l1_matmul::<8, W>(x, &w[..8 * 2 * h]) != l1_matmul_scalar(x, &w[..8 * 2 * h], 8) {
            bad += 1;
        }
    }
    bad
}

pub fn l1check(trials: usize) -> usize {
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut bad = 0;
    for &h in &[128usize, 256, 512, 768, 1024, 2048] {
        for _ in 0..trials {
            let a: Vec<i16> = (0..2 * h).map(|_| (rnd() % 700) as i16 - 200).collect();
            let mut x2 = vec![0u8; 2 * h];
            to_u8_scalar(&a, &mut x2, 255, 9);
            let mut w = AlignedI8::zeroed(L1_SIZE * 2 * h);
            for v in w.iter_mut() {
                *v = ((rnd() % 255) as i32 - 127) as i8;
            }
            // Sparse inputs, as in real positions (few non-zero groups, odd counts).
            let keep = rnd() % 64;
            let xs: Vec<u8> = x2.iter().map(|&v| if rnd() % 64 < keep { v } else { 0 }).collect();
            bad += check_kernels::<false>(&a, h, &x2, &w, &xs);
            #[cfg(wide_kernels)]
            if wide() {
                bad += check_kernels::<true>(&a, h, &x2, &w, &xs);
            }
        }
    }
    // The float layers against the portable version, bit for bit, for each
    // layer shape eval_hidden uses. Pre-activations span below 0, 0..1 and
    // above 1, so every clamp region is used.
    let mut rf = || ((rnd() % 2001) as f32 - 1000.0) / 1000.0;
    for _ in 0..trials {
        // 64 inputs: the dual 32-neuron layer's weight scale (the bound for every shape).
        let (wq, kq) = quantise_l2(&std::array::from_fn(|_| std::array::from_fn(|_| rf())), 2 * L1_SIZE);
        let l1 = Hidden {
            n: L1_SIZE,
            shift: 9,
            in_scale: 1.0,
            w_scale: 1.0,
            w1: AlignedI8::zeroed(0),
            b1: vec![std::array::from_fn(|_| rf())],
            shared: false,
            pw: false,
            w2: vec![std::array::from_fn(|_| rf())],
            b2: vec![rf()],
            n2: 0,
            wq: vec![wq],
            kq: vec![kq],
            dual: false,
            bm: vec![std::array::from_fn(|_| rf())],
            wo: vec![std::array::from_fn(|_| rf())],
            skip_k: 0.0,
            lin: vec![std::array::from_fn(|_| rf())],
        };
        let z: [i32; L1_SIZE] = std::array::from_fn(|_| (rf() * 40000.0) as i32);
        let k = 1.0 / (12345.0 + rf() * 1000.0);
        let pairs = unsafe {
            [
                (hidden_float::<8, 0, false>(&l1, &z, k, 0, 0), hidden_float_portable::<8, 0, false>(&l1, &z, k, 0, 0)),
                (
                    hidden_float::<16, 0, false>(&l1, &z, k, 0, 0),
                    hidden_float_portable::<16, 0, false>(&l1, &z, k, 0, 0),
                ),
                (
                    hidden_float::<16, 16, false>(&l1, &z, k, 0, 0),
                    hidden_float_portable::<16, 16, false>(&l1, &z, k, 0, 0),
                ),
                (
                    hidden_float::<16, 32, false>(&l1, &z, k, 0, 0),
                    hidden_float_portable::<16, 32, false>(&l1, &z, k, 0, 0),
                ),
                (
                    hidden_float::<16, 16, true>(&l1, &z, k, 0, 0),
                    hidden_float_portable::<16, 16, true>(&l1, &z, k, 0, 0),
                ),
                (
                    hidden_float::<16, 32, true>(&l1, &z, k, 0, 0),
                    hidden_float_portable::<16, 32, true>(&l1, &z, k, 0, 0),
                ),
                (
                    hidden_float::<32, 32, true>(&l1, &z, k, 0, 0),
                    hidden_float_portable::<32, 32, true>(&l1, &z, k, 0, 0),
                ),
            ]
        };
        bad += pairs.iter().filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    }
    bad
}

/// Hidden-layer diagnostics over a FEN file with the network in `path`: per
/// output bucket and neuron, how often the neuron is active (pre-activation
/// above 0) and saturated (at least 1), its bias, and the share of int8
/// weights at the clip. Replaces the embedded network for the rest of the process.
pub fn l1stats(path: &str, fens: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
    let n = load(&bytes)?;
    unsafe { NET = Box::into_raw(Box::new(n)) };
    let n = net();
    let l1 = n.l1.as_ref().ok_or("network has no hidden layer")?;
    if l1.pw {
        return Err("not supported for pairwise nets yet".into());
    }
    let h = n.h;
    let nb = l1.b2.len();
    let mut cnt = vec![0u64; nb];
    let mut act = vec![[0u64; L1_SIZE]; nb];
    let mut sat = vec![[0u64; L1_SIZE]; nb];
    let mut maxv = vec![[f32::MIN; L1_SIZE]; nb];
    let text = std::fs::read_to_string(fens).map_err(|e| format!("{}: {}", fens, e))?;
    let mut acc = Acc::new();
    for line in text.lines() {
        let fen = line.split(['|', ';']).next().unwrap_or("").trim();
        let Some(pos) = crate::position::Position::from_fen(fen) else { continue };
        if (pos.occ().count_ones() as usize) >= n.bucket_of.len() {
            continue;
        }
        acc.refresh(&pos);
        let bucket = n.bucket_of[pos.occ().count_ones() as usize] as usize;
        let mut x = vec![0u8; 2 * h];
        to_u8_scalar(acc.side(pos.stm, h), &mut x[..h], n.qa, l1.shift);
        to_u8_scalar(acc.side(pos.stm ^ 1, h), &mut x[h..], n.qa, l1.shift);
        let b1i = if l1.shared { 0 } else { bucket };
        let ln = l1.n;
        let w = &l1.w1[b1i * ln * 2 * h..(b1i + 1) * ln * 2 * h];
        let z = l1_matmul_scalar(&x, w, ln);
        let k = 1.0 / (l1.in_scale * l1.w_scale);
        cnt[bucket] += 1;
        for i in 0..l1.n {
            let v = z[i] as f32 * k + l1.b1[b1i][i];
            act[bucket][i] += (v > 0.0) as u64;
            sat[bucket][i] += (v >= 1.0) as u64;
            maxv[bucket][i] = maxv[bucket][i].max(v);
        }
    }
    for b in 0..nb {
        let b1i = if l1.shared { 0 } else { b };
        let w = &l1.w1[b1i * l1.n * 2 * h..(b1i + 1) * l1.n * 2 * h];
        let clip = w.iter().filter(|&&v| v.unsigned_abs() >= 126).count();
        let c = cnt[b].max(1) as f64;
        let dead = (0..l1.n).filter(|&i| act[b][i] == 0).count();
        let always = (0..l1.n).filter(|&i| sat[b][i] == cnt[b] && cnt[b] > 0).count();
        print!(
            "bucket {} positions {} dead {} always-saturated {} clipped {:.2}% | active%:",
            b,
            cnt[b],
            dead,
            always,
            100.0 * clip as f64 / w.len() as f64
        );
        for i in 0..l1.n {
            print!(" {:.0}", 100.0 * act[b][i] as f64 / c);
        }
        print!(" | max:");
        for i in 0..l1.n {
            print!(" {:.2}", maxv[b][i]);
        }
        print!(" | b1:");
        for i in 0..l1.n {
            print!(" {:.2}", l1.b1[b1i][i]);
        }
        println!();
    }
    Ok(())
}

/// FT neuron order for a net with a hidden layer, from activity on a FEN file:
/// counts how often each neuron's u8 input is non-zero (both perspectives),
/// prints the share of non-zero 4-input groups now and after sorting neurons
/// by activity (most active first), and writes the order to `out` for the
/// converter's --permute. Replaces the embedded network.
pub fn l1perm(path: &str, fens: &str, out: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
    let n = load(&bytes)?;
    unsafe { NET = Box::into_raw(Box::new(n)) };
    let n = net();
    let l1 = n.l1.as_ref().ok_or("network has no hidden layer")?;
    // Hidden-layer inputs per perspective: h neurons (SCReLU) or h/2 products
    // of neuron pairs j, j + h/2 (pairwise; the order then moves whole pairs).
    let h = if l1.pw { n.h / 2 } else { n.h };
    let text = std::fs::read_to_string(fens).map_err(|e| format!("{}: {}", fens, e))?;
    let mut inputs: Vec<Vec<u8>> = Vec::new();
    let mut acc = Acc::new();
    for line in text.lines() {
        let fen = line.split(['|', ';']).next().unwrap_or("").trim();
        let Some(pos) = crate::position::Position::from_fen(fen) else { continue };
        acc.refresh(&pos);
        let mut x = vec![0u8; 2 * h];
        if l1.pw {
            to_u8_pw_scalar(acc.side(pos.stm, n.h), &mut x[..h], n.qa, l1.shift);
            to_u8_pw_scalar(acc.side(pos.stm ^ 1, n.h), &mut x[h..], n.qa, l1.shift);
        } else {
            to_u8_scalar(acc.side(pos.stm, h), &mut x[..h], n.qa, l1.shift);
            to_u8_scalar(acc.side(pos.stm ^ 1, h), &mut x[h..], n.qa, l1.shift);
        }
        inputs.push(x);
    }
    if inputs.len() < 2 {
        return Err("too few positions".into());
    }
    // Build the order on the even positions, measure it on the odd ones.
    let test: Vec<Vec<u8>> = inputs.iter().skip(1).step_by(2).cloned().collect();
    let inputs: Vec<Vec<u8>> = inputs.into_iter().step_by(2).collect();
    let mut active = vec![0u64; h];
    for x in &inputs {
        for j in 0..h {
            active[j] += (x[j] != 0) as u64 + (x[h + j] != 0) as u64;
        }
    }
    let mut sorted: Vec<usize> = (0..h).collect();
    sorted.sort_by_key(|&j| std::cmp::Reverse(active[j]));
    // Greedy co-activation grouping: bitsets of the samples (position x
    // perspective) where each neuron is active; each group starts from the
    // most active unassigned neuron and adds, three times, the neuron most
    // similar (Jaccard) to the group so far, so neurons that fire together
    // share a group.
    let samples = 2 * inputs.len();
    let words = samples.div_ceil(64);
    let mut bits = vec![0u64; h * words];
    for (k, x) in inputs.iter().enumerate() {
        for side in 0..2 {
            let sm = 2 * k + side;
            for j in 0..h {
                if x[side * h + j] != 0 {
                    bits[j * words + sm / 64] |= 1 << (sm % 64);
                }
            }
        }
    }
    let mut used = vec![false; h];
    let mut perm = Vec::with_capacity(h);
    for &seed in &sorted {
        if used[seed] {
            continue;
        }
        used[seed] = true;
        perm.push(seed);
        let mut union: Vec<u64> = bits[seed * words..(seed + 1) * words].to_vec();
        for _ in 0..3 {
            // Jaccard similarity of the neuron's active samples with the
            // group's: |A & U| / |A | U|.
            let un: u64 = union.iter().map(|u| u.count_ones() as u64).sum();
            let mut best = (-1.0f64, usize::MAX);
            for j in 0..h {
                if used[j] {
                    continue;
                }
                let b = &bits[j * words..(j + 1) * words];
                let add: u64 = b.iter().zip(&union).map(|(a, u)| (a & !u).count_ones() as u64).sum();
                let both = active[j] - add;
                let sim = both as f64 / (un + add).max(1) as f64;
                if sim > best.0 {
                    best = (sim, j);
                }
            }
            let j = best.1;
            used[j] = true;
            perm.push(j);
            for (u, a) in union.iter_mut().zip(&bits[j * words..(j + 1) * words]) {
                *u |= a;
            }
        }
    }
    // Share of 4-input groups with any non-zero input, for an order.
    let nz_share = |order: &[usize]| -> f64 {
        let mut nz = 0u64;
        for x in &test {
            for side in [0, h] {
                for g in order.chunks_exact(4) {
                    nz += g.iter().any(|&j| x[side + j] != 0) as u64;
                }
            }
        }
        nz as f64 / (test.len() * 2 * h / 4) as f64
    };
    let ident: Vec<usize> = (0..h).collect();
    let inputs_nz = active.iter().sum::<u64>() as f64 / (inputs.len() * 2 * h) as f64;
    println!(
        "positions {} (order) + {} (measured); non-zero inputs {:.1}%; non-zero 4-groups: current order {:.1}%, sorted by activity {:.1}%, co-activation groups {:.1}%",
        inputs.len(),
        test.len(),
        100.0 * inputs_nz,
        100.0 * nz_share(&ident),
        100.0 * nz_share(&sorted),
        100.0 * nz_share(&perm)
    );
    let dead = active.iter().filter(|&&a| a == 0).count();
    println!("FT neurons never active: {} of {}", dead, h);
    let s: Vec<String> = perm.iter().map(|i| i.to_string()).collect();
    std::fs::write(out, s.join(" ") + "\n").map_err(|e| format!("{}: {}", out, e))?;
    Ok(())
}

/// NEON: appends the indices (base + bit) of the set bits of mask mc (an
/// nz_mask8 result: mask in bits 0-7, its count in bits 8-11) to nz at
/// count, with one 16-byte store (as the x86 push_nz).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn push_nz(nz: &mut [u16], count: usize, mc: u32, base: u16) -> usize {
    use std::arch::aarch64::*;
    let idx = vaddq_u16(vld1q_u16(NZ_TABLE.get_unchecked((mc & 0xff) as usize).as_ptr()), vdupq_n_u16(base));
    vst1q_u16(nz.as_mut_ptr().add(count), idx);
    count + (mc >> 8) as usize
}

/// For the eight 4-byte groups of q0:q1 (32 bytes): bit k set if group k has
/// a non-zero byte (bits 0-7), and the number of such groups (bits 8-11).
/// Each group's all-ones/zero test, narrowed to 16 bits, is weighted by
/// 0x100 | its bit and summed, so one addv gives both and the count needs no
/// popcount (a slow vector-unit round trip on aarch64 without CSSC).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn nz_mask8(q0: std::arch::aarch64::uint8x16_t, q1: std::arch::aarch64::uint8x16_t) -> u32 {
    use std::arch::aarch64::*;
    const BITS: [u16; 8] = [0x101, 0x102, 0x104, 0x108, 0x110, 0x120, 0x140, 0x180];
    let (g0, g1) = (vreinterpretq_u32_u8(q0), vreinterpretq_u32_u8(q1));
    let t = vcombine_u16(vmovn_u32(vtstq_u32(g0, g0)), vmovn_u32(vtstq_u32(g1, g1)));
    vaddvq_u16(vandq_u16(t, vld1q_u16(BITS.as_ptr()))) as u32
}

/// NEON: clamp(a[o..o + 16], 0, 255) as u8 (vqmovun saturates i16 to 0..255).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn clamp_u8(ap: *const i16) -> std::arch::aarch64::uint8x16_t {
    use std::arch::aarch64::*;
    vqmovun_high_s16(vqmovun_s16(vld1q_s16(ap)), vld1q_s16(ap.add(8)))
}

/// NEON: (c1 * c2 + 256) >> 9 per byte. The u8 x u8 product is exact in u16
/// (at most 65025); a rounding shift by 9 leaves at most 127, which narrows
/// back to u8.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mul_255_9(
    c1: std::arch::aarch64::uint8x16_t,
    c2: std::arch::aarch64::uint8x16_t,
) -> std::arch::aarch64::uint8x16_t {
    use std::arch::aarch64::*;
    let (lo, hi) = (vmull_u8(vget_low_u8(c1), vget_low_u8(c2)), vmull_high_u8(c1, c2));
    vqmovn_high_u16(vqmovn_u16(vrshrq_n_u16::<9>(lo)), vrshrq_n_u16::<9>(hi))
}

/// NEON version of to_u8_pw_nz_255_9: per perspective, 32 outputs at a time,
/// (clamp(a[i]) * clamp(a[half + i]) + 256) >> 9. half is a multiple of 32.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn to_u8_pw_nz_255_9(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    use std::arch::aarch64::*;
    let half = a0.len() / 2;
    let mut count = 0;
    for (p, a) in [a0, a1].into_iter().enumerate() {
        let base = p * half;
        let ap = a.as_ptr();
        let prod = |o: usize| mul_255_9(clamp_u8(ap.add(o)), clamp_u8(ap.add(half + o)));
        for i in (0..half).step_by(32) {
            let (q0, q1) = (prod(i), prod(i + 16));
            let o = base + i;
            vst1q_u8(x.as_mut_ptr().add(o), q0);
            vst1q_u8(x.as_mut_ptr().add(o + 16), q1);
            count = push_nz(nz, count, nz_mask8(q0, q1), (o / 4) as u16);
        }
    }
    count
}

/// NEON version of to_u8_nz_255_9 (a.len() a multiple of 32).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn to_u8_nz_255_9(a0: &[i16], a1: &[i16], x: &mut [u8], nz: &mut [u16]) -> usize {
    use std::arch::aarch64::*;
    let mut count = 0;
    for (half, a) in [a0, a1].into_iter().enumerate() {
        let base = half * a0.len();
        let sq = |o: usize| {
            let c = clamp_u8(a.as_ptr().add(o));
            mul_255_9(c, c)
        };
        for i in (0..a.len()).step_by(32) {
            let (q0, q1) = (sq(i), sq(i + 16));
            let o = base + i;
            vst1q_u8(x.as_mut_ptr().add(o), q0);
            vst1q_u8(x.as_mut_ptr().add(o + 16), q1);
            count = push_nz(nz, count, nz_mask8(q0, q1), (o / 4) as u16);
        }
    }
    count
}

/// NEON version of to_u8_255_9 (a.len() a multiple of 32).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn to_u8_255_9(a: &[i16], x: &mut [u8]) {
    use std::arch::aarch64::*;
    for i in (0..a.len()).step_by(16) {
        let c = clamp_u8(a.as_ptr().add(i));
        vst1q_u8(x.as_mut_ptr().add(i), mul_255_9(c, c));
    }
}

/// NEON version of scan_nz (x.len() a multiple of 32).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_nz(x: &[u8], nz: &mut [u16]) -> usize {
    use std::arch::aarch64::*;
    let mut count = 0;
    for c in (0..x.len()).step_by(32) {
        let (q0, q1) = (vld1q_u8(x.as_ptr().add(c)), vld1q_u8(x.as_ptr().add(c + 16)));
        count = push_nz(nz, count, nz_mask8(q0, q1), (c / 4) as u16);
    }
    count
}

/// acc + Σ x · w over each 4-byte group, per 32-bit lane: one sdot when W
/// (the dot-product extension, see `wide`), else widening multiplies and
/// pairwise adds. The u8 inputs are at most 127, so they are exact as i8 and
/// the signed dot product gives the u8 x i8 result.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot4<const W: bool>(
    acc: std::arch::aarch64::int32x4_t,
    x: std::arch::aarch64::int8x16_t,
    w: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    // Only reached from the dotprod entry points, whose target feature lets
    // the intrinsic inline; vdotq_s32 is stable from Rust 1.98 (neon_dotprod).
    #[cfg(neon_dotprod)]
    if W {
        return vdotq_s32(acc, x, w);
    }
    // i8 x i8 products fit i16; pairs, then pairs of pairs, to i32.
    let lo = vpaddlq_s16(vmull_s8(vget_low_s8(x), vget_low_s8(w)));
    let hi = vpaddlq_s16(vmull_high_s8(x, w));
    vaddq_s32(acc, vpaddq_s32(lo, hi))
}

/// NEON, 16 outputs: a group's 64-byte weight row is four vectors of 4
/// outputs; per listed group, a broadcast of its 4 inputs and four dot4s.
/// Two groups per step into separate accumulators (eight chains).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn l1_product16<const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    use std::arch::aarch64::*;
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    let mut a = [vdupq_n_s32(0); 8];
    let mut step = |k: usize, g: usize| {
        let xb = vreinterpretq_s8_s32(vdupq_n_s32(xp.add(g).read_unaligned()));
        let wv = vld1q_s8_x4(wp.add(g * 64));
        a[4 * k] = dot4::<W>(a[4 * k], xb, wv.0);
        a[4 * k + 1] = dot4::<W>(a[4 * k + 1], xb, wv.1);
        a[4 * k + 2] = dot4::<W>(a[4 * k + 2], xb, wv.2);
        a[4 * k + 3] = dot4::<W>(a[4 * k + 3], xb, wv.3);
    };
    let mut i = 0;
    while i + 1 < count {
        step(0, *nz.get_unchecked(i) as usize);
        step(1, *nz.get_unchecked(i + 1) as usize);
        i += 2;
    }
    if i < count {
        step(0, *nz.get_unchecked(i) as usize);
    }
    let mut z = [0i32; L1_SIZE];
    for j in 0..4 {
        vst1q_s32(z.as_mut_ptr().add(4 * j), vaddq_s32(a[j], a[4 + j]));
    }
    z
}

/// NEON, 32 outputs: a group's 128-byte weight row is eight vectors of 4
/// outputs; one group per step (eight chains).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn l1_product32<const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    use std::arch::aarch64::*;
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    let mut a = [vdupq_n_s32(0); 8];
    for &g in nz.get_unchecked(..count) {
        let g = g as usize;
        let xb = vreinterpretq_s8_s32(vdupq_n_s32(xp.add(g).read_unaligned()));
        let lo = vld1q_s8_x4(wp.add(g * 128));
        let hi = vld1q_s8_x4(wp.add(g * 128 + 64));
        a[0] = dot4::<W>(a[0], xb, lo.0);
        a[1] = dot4::<W>(a[1], xb, lo.1);
        a[2] = dot4::<W>(a[2], xb, lo.2);
        a[3] = dot4::<W>(a[3], xb, lo.3);
        a[4] = dot4::<W>(a[4], xb, hi.0);
        a[5] = dot4::<W>(a[5], xb, hi.1);
        a[6] = dot4::<W>(a[6], xb, hi.2);
        a[7] = dot4::<W>(a[7], xb, hi.3);
    }
    let mut z = [0i32; L1_SIZE];
    for j in 0..8 {
        vst1q_s32(z.as_mut_ptr().add(4 * j), a[j]);
    }
    z
}

/// NEON, 8 outputs: a group's 32-byte weight row is two vectors of 4
/// outputs; four groups per step into separate accumulators (eight chains).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn l1_product8<const W: bool>(x: &[u8], nz: &[u16], count: usize, w: &[i8]) -> [i32; L1_SIZE] {
    use std::arch::aarch64::*;
    let (xp, wp) = (x.as_ptr() as *const i32, w.as_ptr());
    let mut a = [vdupq_n_s32(0); 8];
    let mut step = |k: usize, g: usize| {
        let xb = vreinterpretq_s8_s32(vdupq_n_s32(xp.add(g).read_unaligned()));
        let wv = vld1q_s8_x2(wp.add(g * 32));
        a[2 * k] = dot4::<W>(a[2 * k], xb, wv.0);
        a[2 * k + 1] = dot4::<W>(a[2 * k + 1], xb, wv.1);
    };
    let mut i = 0;
    while i + 3 < count {
        for k in 0..4 {
            step(k, *nz.get_unchecked(i + k) as usize);
        }
        i += 4;
    }
    while i < count {
        step(0, *nz.get_unchecked(i) as usize);
        i += 1;
    }
    let mut z = [0i32; L1_SIZE];
    for j in 0..2 {
        vst1q_s32(z.as_mut_ptr().add(4 * j), vaddq_s32(vaddq_s32(a[j], a[2 + j]), vaddq_s32(a[4 + j], a[6 + j])));
    }
    z
}

/// NEON version: four 8-lane vectors per 32-wide step, each with its own
/// pair of i32 accumulators (low and high halves of the widening multiply),
/// so the eight multiply-accumulate chains are independent.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot<const SCRELU: bool>(a: &[i16], w: &[i16], qa: i32) -> i32 {
    use std::arch::aarch64::*;
    let h = a.len();
    let zero = vdupq_n_s16(0);
    let qa = vdupq_n_s16(qa as i16);
    let mut s = [vdupq_n_s32(0); 8];
    let mut i = 0;
    while i < h {
        for k in 0..4 {
            let x = vld1q_s16(a.as_ptr().add(i + 8 * k));
            let wv = vld1q_s16(w.as_ptr().add(i + 8 * k));
            let c = vminq_s16(vmaxq_s16(x, zero), qa);
            let m = if SCRELU { vmulq_s16(c, wv) } else { wv };
            s[2 * k] = vmlal_s16(s[2 * k], vget_low_s16(c), vget_low_s16(m));
            s[2 * k + 1] = vmlal_high_s16(s[2 * k + 1], c, m);
        }
        i += 32;
    }
    let s = vaddq_s32(
        vaddq_s32(vaddq_s32(s[0], s[1]), vaddq_s32(s[2], s[3])),
        vaddq_s32(vaddq_s32(s[4], s[5]), vaddq_s32(s[6], s[7])),
    );
    vaddvq_s32(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small random network in the file format: FT 128 (pairwise), 32
    /// mirrored king buckets, optional pawn pairs, 16 -> 16 -> 1, 8 output
    /// buckets. Values are small, so the accumulators' i16 sums don't wrap.
    fn synth_net(pp: Option<usize>, seed: u64) -> Vec<u8> {
        synth_net_thr(pp, None, seed)
    }

    /// `synth_net` with threat inputs of variant `thr` (small i8 rows, last).
    fn synth_net_thr(pp: Option<usize>, thr: Option<usize>, seed: u64) -> Vec<u8> {
        synth_net_q(pp, thr, 1, seed)
    }

    /// `synth_net_thr` with `qb` queen buckets (1 or 2).
    fn synth_net_q(pp: Option<usize>, thr: Option<usize>, qb: usize, seed: u64) -> Vec<u8> {
        let (h, nkb, nb, l1, l2) = (128usize, 32usize, 8usize, 16usize, 16usize);
        let mut r = seed | 1;
        let mut next = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        let field = |out: &mut Vec<u8>, tag: u16, p: &[u8]| {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(p.len() as u32).to_le_bytes());
            out.extend_from_slice(p);
        };
        let mut f = Vec::new();
        let mut sets: Vec<(u16, u32)> = vec![(INPUT_PSQ768, 768)];
        if let Some(w) = pp {
            sets.push((INPUT_PAWN_PAIRS + w as u16, crate::pawnpairs::features(w) as u32));
        }
        if let Some(v) = thr {
            sets.push((INPUT_THREATS + v as u16, crate::threats::features(v) as u32));
        }
        let mut p = (sets.len() as u16).to_le_bytes().to_vec();
        for (k, c) in &sets {
            p.extend_from_slice(&k.to_le_bytes());
            p.extend_from_slice(&0u16.to_le_bytes());
            p.extend_from_slice(&c.to_le_bytes());
        }
        field(&mut f, TAG_INPUTS, &p);
        let mut p = vec![nkb as u8, 1, 0, 0];
        p.extend((0..64).map(|sq| ((sq / 8) * 4 + (sq % 8).min(7 - sq % 8)) as u8));
        field(&mut f, TAG_KING_BUCKETS, &p);
        if qb > 1 {
            field(&mut f, TAG_QUEEN_BUCKETS, &[qb as u8, 0, 0, 0]);
        }
        let mut p = (h as u32).to_le_bytes().to_vec();
        p.extend_from_slice(&[ACT_PAIRWISE, TYPE_I16, TYPE_I16, 0]);
        field(&mut f, TAG_FT, &p);
        field(&mut f, TAG_OUTPUT_BUCKETS, &[OUTPUT_MATERIAL, nb as u8, 0, 0]);
        for (i, o, a, w, b) in [
            (h, l1, ACT_SCRELU, TYPE_I8, TYPE_F32),
            (l1, l2, ACT_SCRELU, TYPE_F32, TYPE_F32),
            (l2, 1, ACT_NONE, TYPE_F32, TYPE_F32),
        ] {
            let mut p = (i as u32).to_le_bytes().to_vec();
            p.extend_from_slice(&(o as u32).to_le_bytes());
            p.extend_from_slice(&[a, w, b, 1]);
            field(&mut f, TAG_LAYER, &p);
        }
        let mut p = 255i32.to_le_bytes().to_vec();
        p.extend_from_slice(&128i32.to_le_bytes());
        p.extend_from_slice(&400i32.to_le_bytes());
        field(&mut f, TAG_QUANT, &p);
        let mut p = 9u32.to_le_bytes().to_vec();
        p.extend_from_slice(&128i32.to_le_bytes());
        p.extend_from_slice(&[0u8; 16]);
        field(&mut f, TAG_LAYER_QUANT, &p);
        f.extend_from_slice(&[0u8; 8]); // end of fields
        let header = (16 + f.len()).div_ceil(64) * 64;
        let mut d = MAGIC.to_vec();
        d.extend_from_slice(&1u16.to_le_bytes());
        d.extend_from_slice(&0u16.to_le_bytes());
        d.extend_from_slice(&(header as u32).to_le_bytes());
        d.extend_from_slice(&f);
        d.resize(header, 0);
        let rows = nkb * qb * 768 + pp.map_or(0, crate::pawnpairs::features);
        for _ in 0..rows * h + h {
            d.extend_from_slice(&((next() % 401) as i16 - 200).to_le_bytes());
        }
        d.extend((0..nb * l1 * h).map(|_| (next() % 41) as u8));
        let n_f32 = nb * l1 + nb * l2 * (l1 + 1) + nb * (l2 + 1);
        for _ in 0..n_f32 {
            d.extend_from_slice(&(((next() % 2001) as f32 - 1000.0) / 1000.0).to_le_bytes());
        }
        d.extend((0..thr.map_or(0, crate::threats::features) * h).map(|_| ((next() % 61) as i32 - 30) as i8 as u8));
        d
    }

    /// The SIMD row kernel (AVX2 or NEON) matches a plain wrapping loop:
    /// i16 rows added and subtracted, i8 rows widened, for a hidden size with
    /// full 128-value blocks and one with a 32-value tail.
    #[test]
    fn rows_base_matches_scalar() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for h in [1024usize, 160] {
            let mk16 = |n: usize, next: &mut dyn FnMut() -> u64| -> Vec<Vec<i16>> {
                (0..n).map(|_| (0..h).map(|_| next() as i16).collect()).collect()
            };
            let src: Vec<i16> = (0..h).map(|_| next() as i16).collect();
            let (a16, s16) = (mk16(3, &mut next), mk16(2, &mut next));
            let a8: Vec<Vec<i8>> = (0..5).map(|_| (0..h).map(|_| next() as i8).collect()).collect();
            let s8: Vec<Vec<i8>> = (0..4).map(|_| (0..h).map(|_| next() as i8).collect()).collect();
            let mut want = src.clone();
            for j in 0..h {
                for r in &a16 {
                    want[j] = want[j].wrapping_add(r[j]);
                }
                for r in &s16 {
                    want[j] = want[j].wrapping_sub(r[j]);
                }
                for r in &a8 {
                    want[j] = want[j].wrapping_add(r[j] as i16);
                }
                for r in &s8 {
                    want[j] = want[j].wrapping_sub(r[j] as i16);
                }
            }
            let p16 = |v: &Vec<Vec<i16>>| v.iter().map(|r| r.as_ptr()).collect::<Vec<_>>();
            let p8 = |v: &Vec<Vec<i8>>| v.iter().map(|r| r.as_ptr()).collect::<Vec<_>>();
            let mut got = vec![0i16; h];
            unsafe { rows_base(got.as_mut_ptr(), src.as_ptr(), h, &p16(&a16), &p16(&s16), &p8(&a8), &p8(&s8)) };
            assert_eq!(got, want, "h {}", h);
        }
    }

    /// The overflow check counts every pawn pair a position can have on top
    /// of the 32 piece rows, with pair weights as clamped to i8 at load.
    #[test]
    fn ft_range_counts_pawn_pairs() {
        // Two neurons; the piece rows alone fit (32 x 1000 < 32767).
        let (piece, bias) = ([1000i16, 0, 0, 0], [0i16, 0]);
        assert!(check_ft_range(&piece, &bias, piece.len()).is_ok());
        // Adding pair rows of 127 for neuron 0 can exceed i16 with 120 pairs.
        let with_pairs = [1000i16, 0, 0, 0, 127, 0];
        assert!(check_ft_range(&with_pairs, &bias, 4).is_err());
        // Pair weights count as clamped: 1100 overflows as a piece weight
        // (32 x 1100) but is 127 as a pair weight (120 x 127 fits).
        let small = [0i16, 0, 1100, 0];
        assert!(check_ft_range(&small, &bias, 2).is_ok());
        assert!(check_ft_range(&small, &bias, 4).is_err());
    }

    /// Chess960 start position `n` (0..960), the same for both sides.
    fn start960(n: usize) -> String {
        let mut b = [' '; 8];
        let (n2, b1) = (n / 4, n % 4);
        b[2 * b1 + 1] = 'b';
        let (n3, b2) = (n2 / 4, n2 % 4);
        b[2 * b2] = 'b';
        let (n4, q) = (n3 / 6, n3 % 6);
        let free = |b: &[char; 8]| (0..8).filter(|&i| b[i] == ' ').collect::<Vec<_>>();
        let f = free(&b);
        b[f[q]] = 'q';
        let f = free(&b);
        let kn = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)][n4];
        b[f[kn.0]] = 'n';
        b[f[kn.1]] = 'n';
        let f = free(&b);
        b[f[0]] = 'r';
        b[f[1]] = 'k';
        b[f[2]] = 'r';
        let l: String = b.iter().collect();
        format!("{}/pppppppp/8/8/8/8/PPPPPPPP/{} w KQkq - 0 1", l, l.to_uppercase())
    }

    /// The embedded net's chained updates equal a rebuild through long random
    /// games from Chess960 starts, castling, en passant and promotions
    /// preferred, with null moves and a sibling move before each played one.
    #[test]
    fn embedded_net_incremental_matches_refresh() {
        crate::attacks::init();
        init();
        let n = net();
        let mut cache = RefreshCache::new();
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut cnt, mut cas, mut ep, mut promo, mut q, mut nulls, mut maxabs) = (0u64, 0, 0, 0, 0, 0, 0i32);
        for g in (0..960).step_by(8) {
            let mut pos = Position::from_fen(&start960(g)).unwrap();
            let mut acc = Acc::new();
            acc.refresh(&pos);
            for _ in 0..200 {
                if pos.checkers == 0 && next() % 10 == 0 {
                    let mut c = pos;
                    c.make_null();
                    let mut f = Acc::new();
                    f.refresh(&c);
                    assert!(f.v == acc.v);
                    nulls += 1;
                    pos = c;
                }
                let mut list = MoveList::new();
                pos.gen_moves(&mut list, false);
                let legal: Vec<Move> = (0..list.len())
                    .map(|i| list[i])
                    .filter(|&m| {
                        let mut c = pos;
                        c.make_move(m)
                    })
                    .collect();
                if legal.is_empty() {
                    break;
                }
                let sp: Vec<Move> =
                    legal.iter().copied().filter(|&m| is_castle(m) || mflag(m) == F_EP || mflag(m) & 8 != 0).collect();
                let pick = if !sp.is_empty() && next() % 3 != 0 { &sp } else { &legal };
                let sib = legal[(next() % legal.len() as u64) as usize];
                let mv = pick[(next() % pick.len() as u64) as usize];
                let mut keep = None;
                for m in [sib, mv] {
                    let mut c = pos;
                    c.make_move(m);
                    let mut inc = Acc::new();
                    inc.update_from(&acc, &pos, &c, m, &mut cache);
                    let mut f = Acc::new();
                    f.refresh(&c);
                    assert!(inc.v == f.v, "{} {}", pos.to_fen(), pos.move_uci(m));
                    cnt += 1;
                    cas += is_castle(m) as u64;
                    ep += (mflag(m) == F_EP) as u64;
                    promo += (mflag(m) & 8 != 0) as u64;
                    q += (qon(n, &pos) != qon(n, &c)) as u64;
                    maxabs = maxabs.max(f.v.iter().map(|&x| (x as i32).abs()).max().unwrap());
                    keep = Some((c, inc));
                }
                let (c, a) = keep.unwrap();
                pos = c;
                acc = a;
            }
        }
        assert!(cas > 50 && ep > 10 && promo > 50 && nulls > 500, "{cnt} {cas} {ep} {promo} {nulls}");
        assert!(n.qoff == 0 || q > 50, "only {q} queen-bucket changes");
        assert!(maxabs < 16384, "accumulator value {maxabs}");
    }

    /// Incremental accumulator updates equal a full rebuild, for both sides,
    /// after every move of random games from varied positions (pawn moves,
    /// captures, en passant, promotions, castling, king moves that change
    /// bucket or mirror through the refresh cache), without pawn pairs and
    /// with each pair window.
    #[test]
    fn incremental_matches_refresh() {
        crate::attacks::init();
        let starts = [
            START_FEN,
            "r3k2r/1pp2pp1/p2p3p/4p3/4P3/P2P3P/1PP2PP1/R3K2R w KQkq - 0 1",
            "8/2P1P3/8/8/8/8/3p1p2/k6K w - - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "4k3/p1p1p1p1/1p1p1p1p/P1P1P1P1/1P1P1P1P/8/8/4K3 w - - 0 1",
            "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
            // Queens to trade and pawns to promote, for the queen buckets.
            "3qk3/1P6/8/3q4/3Q4/8/6p1/3QK3 w - - 0 1",
        ];
        let cases = [
            (None, None, 1),
            (Some(0), None, 1),
            (Some(1), None, 1),
            (Some(2), None, 1),
            (Some(2), Some(0), 1),
            (None, Some(2), 1),
            (None, None, 2),
            (Some(2), Some(0), 2),
        ];
        for (pp, thr, qb) in cases {
            let n = load(&synth_net_q(pp, thr, qb, 0x1234_5678)).unwrap();
            assert_eq!((n.pp, n.ppw, n.thr, n.qoff != 0), (pp.is_some(), pp.unwrap_or(0), thr, qb == 2));
            let mut cache = RefreshCache::with_net(&n);
            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            let (mut checked, mut qchanges) = (0, 0);
            for g in 0..60 {
                let mut pos = Position::from_fen(starts[g % starts.len()]).unwrap();
                let mut acc = Acc::new();
                for p in 0..2 {
                    refresh_persp::<128>(&mut acc, &n, p, &pos);
                }
                for _ in 0..120 {
                    let mut list = MoveList::new();
                    pos.gen_moves(&mut list, false);
                    let legal: Vec<Move> = (0..list.len())
                        .map(|i| list[i])
                        .filter(|&m| {
                            let mut c = pos;
                            c.make_move(m)
                        })
                        .collect();
                    if legal.is_empty() {
                        break;
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let m = legal[(seed % legal.len() as u64) as usize];
                    let mut child = pos;
                    child.make_move(m);
                    qchanges += (qon(&n, &pos) != qon(&n, &child)) as usize;
                    let mut inc = Acc::new();
                    update::<128>(&mut inc, &n, &acc, &pos, &child, m, &mut cache);
                    let mut full = Acc::new();
                    for p in 0..2 {
                        refresh_persp::<128>(&mut full, &n, p, &child);
                    }
                    assert!(
                        inc.v[..256] == full.v[..256],
                        "pawn pairs {:?}, threats {:?}, queen buckets {}: incremental != refresh after {} in {}",
                        pp,
                        thr,
                        qb,
                        pos.move_uci(m),
                        pos.to_fen()
                    );
                    checked += 1;
                    pos = child;
                    acc = inc;
                }
            }
            assert!(checked > 3000, "only {} positions checked", checked);
            assert!(qb == 1 || qchanges >= 10, "only {} queen-bucket changes", qchanges);
        }
    }

    /// The SIMD `dot` matches the scalar reference, including where the
    /// 16-bit products and 32-bit sums wrap.
    /// The hidden-layer kernels (u8 conversion, fused conversion + non-zero
    /// scan, pairwise conversion, sparse int8 products) against their scalar
    /// versions on random inputs.
    #[test]
    fn hidden_kernels_match_scalar() {
        assert_eq!(l1check(20), 0);
    }

    #[test]
    fn dot_matches_scalar() {
        let mut r = 0x9E3779B97F4A7C15u64;
        let mut next = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        for h in [32usize, 256, 1024, 2048] {
            for _ in 0..20 {
                let a = Aligned::from((0..h).map(|_| next() as i16));
                let w: Vec<i16> = (0..h).map(|_| next() as i16).collect();
                for qa in [255, 181, 127, 64] {
                    assert_eq!(
                        unsafe { dot::<true>(&a, &w, qa) },
                        dot_scalar::<true>(&a, &w, qa),
                        "screlu h={} qa={}",
                        h,
                        qa
                    );
                    assert_eq!(
                        unsafe { dot::<false>(&a, &w, qa) },
                        dot_scalar::<false>(&a, &w, qa),
                        "crelu h={} qa={}",
                        h,
                        qa
                    );
                }
            }
        }
    }
}
