// Board representation, make move, move generation, SEE.
use crate::attacks::*;
use std::mem::MaybeUninit;

pub type Move = u16;
pub const NO_MOVE: Move = 0;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const NONE_PC: u8 = 12;
pub const NO_SQ: u8 = 64;

// move flags
pub const F_QUIET: u16 = 0;
pub const F_DOUBLE: u16 = 1;
pub const F_KCASTLE: u16 = 2;
pub const F_QCASTLE: u16 = 3;
pub const F_CAPTURE: u16 = 4;
pub const F_EP: u16 = 5;
pub const F_PROMO: u16 = 8; // + (pt-1)
pub const F_PROMO_CAP: u16 = 12;

#[inline(always)]
pub fn mk(from: usize, to: usize, flag: u16) -> Move {
    (from as u16) | ((to as u16) << 6) | (flag << 12)
}
#[inline(always)]
pub fn mfrom(m: Move) -> usize {
    (m & 63) as usize
}
#[inline(always)]
pub fn mto(m: Move) -> usize {
    ((m >> 6) & 63) as usize
}
#[inline(always)]
pub fn mflag(m: Move) -> u16 {
    m >> 12
}
#[inline(always)]
pub fn is_capture(m: Move) -> bool {
    mflag(m) & 4 != 0
}
#[inline(always)]
pub fn is_promo(m: Move) -> bool {
    mflag(m) & 8 != 0
}
#[inline(always)]
pub fn promo_pt(m: Move) -> usize {
    ((mflag(m) & 3) + 1) as usize
}
/// Kinds of moves for `Position::gen`: captures, en passant and the queen
/// and knight promotions; quiet moves (pushes, piece moves, castling); the
/// bishop and rook promotions (searched last, after the quiets).
pub const GEN_NOISY: u8 = 1;
pub const GEN_QUIET: u8 = 2;
pub const GEN_UNDERPROMO: u8 = 4;

#[inline(always)]
pub fn is_noisy(m: Move) -> bool {
    mflag(m) & 12 != 0
}

// piece code = pt*2 + color
#[inline(always)]
pub fn pc_type(pc: u8) -> usize {
    (pc >> 1) as usize
}
#[inline(always)]
pub fn pc_color(pc: u8) -> usize {
    (pc & 1) as usize
}
#[inline(always)]
pub fn make_pc(pt: usize, c: usize) -> u8 {
    (pt * 2 + c) as u8
}

/// UCI_Chess960: castling moves are written king-takes-rook (e.g. e1h1) instead
/// of as the king's two-square move (e1g1).
pub static CHESS960: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Castling right bits, also indexing `Position::rook_sq`: white king side,
/// white queen side, black king side, black queen side.
#[inline(always)]
pub fn castle_right(c: usize, queen_side: bool) -> usize {
    c * 2 + queen_side as usize
}

#[inline(always)]
pub fn is_castle(m: Move) -> bool {
    let f = mflag(m);
    f == F_KCASTLE || f == F_QCASTLE
}

/// Squares from a to b inclusive (both on the same rank).
#[inline(always)]
fn span(a: usize, b: usize) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    (u64::MAX >> (63 - hi)) & (u64::MAX << lo)
}

pub fn sq_str(s: usize) -> String {
    format!("{}{}", (b'a' + (s % 8) as u8) as char, (b'1' + (s / 8) as u8) as char)
}

/// UCI text of a move in standard notation (castling as the king's move).
/// Use `Position::move_uci` where Chess960 notation may be needed.
pub fn move_str(m: Move) -> String {
    if m == NO_MOVE {
        return "0000".to_string();
    }
    let mut s = format!("{}{}", sq_str(mfrom(m)), sq_str(mto(m)));
    if is_promo(m) {
        s.push(['n', 'b', 'r', 'q'][promo_pt(m) - 1]);
    }
    s
}

/// Up to 256 values on the stack, left uninitialised until pushed (zeroing
/// the move list and move scores at every node costs measurable speed).
/// Only the pushed prefix is ever read: through as_slice, as_mut_slice or
/// indexing, all bounded by len.
pub struct Stack256<T: Copy> {
    items: [MaybeUninit<T>; 256],
    len: usize,
}

pub type MoveList = Stack256<Move>;

impl<T: Copy> Stack256<T> {
    #[inline(always)]
    pub fn new() -> Self {
        Stack256 { items: [const { MaybeUninit::uninit() }; 256], len: 0 }
    }
    #[inline(always)]
    pub fn push(&mut self, v: T) {
        self.items[self.len].write(v);
        self.len += 1;
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: items[..len] were written by push.
        unsafe { std::slice::from_raw_parts(self.items.as_ptr().cast(), self.len) }
    }
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: items[..len] were written by push.
        unsafe { std::slice::from_raw_parts_mut(self.items.as_mut_ptr().cast(), self.len) }
    }
}

impl<T: Copy> std::ops::Index<usize> for Stack256<T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        &self.as_slice()[i]
    }
}

impl<T: Copy> std::ops::IndexMut<usize> for Stack256<T> {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut T {
        &mut self.as_mut_slice()[i]
    }
}

#[derive(Clone, Copy)]
pub struct Position {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub board: [u8; 64],
    pub stm: usize,
    pub ep: u8,
    pub castling: u8,
    /// Home square of each castling rook, by right (see `castle_right`).
    /// Castling moves are stored king-from -> king-destination (g or c file),
    /// so the rook's square comes from here; this is what makes Chess960 work.
    pub rook_sq: [u8; 4],
    /// Squares whose king or rook still carries a castling right; a move that
    /// touches none of them leaves the rights alone.
    castle_touch: u64,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_key: u64,
    pub np_key: [u64; 2],
    pub checkers: u64,
}

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Position {
    pub fn empty() -> Position {
        Position {
            pieces: [0; 6],
            colors: [0; 2],
            board: [NONE_PC; 64],
            stm: WHITE,
            ep: NO_SQ,
            castling: 0,
            rook_sq: [7, 0, 63, 56],
            castle_touch: 0,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_key: 0,
            np_key: [0; 2],
            checkers: 0,
        }
    }

    pub fn from_fen(fen: &str) -> Option<Position> {
        let mut p = Position::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return None;
        }
        let mut rank = 7i32;
        let mut file = 0i32;
        for ch in parts[0].chars() {
            match ch {
                '/' => {
                    // Every rank must describe exactly 8 squares.
                    if file != 8 || rank == 0 {
                        return None;
                    }
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => {
                    file += ch as i32 - '0' as i32;
                    if file > 8 {
                        return None;
                    }
                }
                _ => {
                    let c = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    let pt = match ch.to_ascii_lowercase() {
                        'p' => PAWN,
                        'n' => KNIGHT,
                        'b' => BISHOP,
                        'r' => ROOK,
                        'q' => QUEEN,
                        'k' => KING,
                        _ => return None,
                    };
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return None;
                    }
                    p.put(make_pc(pt, c), (rank * 8 + file) as usize);
                    file += 1;
                }
            }
        }
        if rank != 0 || file != 8 {
            return None;
        }
        p.stm = match parts[1] {
            "w" => WHITE,
            "b" => BLACK,
            _ => return None,
        };
        if p.pieces[KING].count_ones() != 2 || (p.pieces[KING] & p.colors[WHITE]).count_ones() != 1 {
            return None;
        }
        // Reject what can't arise in a game and that move generation and the
        // NNUE rely on: more than 16 pieces a side (the material bucket table
        // stops at 32 pieces), pawns on the back ranks, and the side not to
        // move in check (its king could be captured).
        const BACK_RANKS: u64 = 0xFF00_0000_0000_00FF;
        if p.colors[WHITE].count_ones() > 16
            || p.colors[BLACK].count_ones() > 16
            || p.pieces[PAWN] & BACK_RANKS != 0
            || p.attackers_to(p.king_sq(p.stm ^ 1), p.occ()) & p.colors[p.stm] != 0
        {
            return None;
        }
        // Castling: KQkq means the outermost rook on that side of the king
        // (X-FEN); a file letter names the rook (Shredder-FEN, Chess960).
        // A right needs the king and that rook on the back rank.
        for ch in parts[2].chars() {
            let c = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
            let base = if c == WHITE { 0 } else { 56 };
            let ksq = p.king_sq(c);
            if ksq / 8 != base / 8 {
                continue;
            }
            let rooks: Vec<usize> = (0..8).map(|f| base + f).filter(|&sq| p.board[sq] == make_pc(ROOK, c)).collect();
            let rsq = match ch.to_ascii_lowercase() {
                'k' => rooks.iter().copied().filter(|&sq| sq > ksq).max(),
                'q' => rooks.iter().copied().filter(|&sq| sq < ksq).min(),
                f @ 'a'..='h' => Some(base + (f as u8 - b'a') as usize).filter(|sq| rooks.contains(sq)),
                _ => None,
            };
            if let Some(rsq) = rsq {
                let r = castle_right(c, rsq < ksq);
                p.castling |= 1 << r;
                p.rook_sq[r] = rsq as u8;
            }
        }
        // En passant: kept only if it matches a double push just played (the
        // square and the one the pawn left are empty, the pushed pawn is
        // there) and a pawn can capture; otherwise ignored.
        if let &[f @ b'a'..=b'h', r @ b'1'..=b'8', ..] = parts[3].as_bytes() {
            let sq = (r - b'1') as usize * 8 + (f - b'a') as usize;
            let ep_rank = if p.stm == WHITE { 5 } else { 2 };
            if sq / 8 == ep_rank {
                let (from, pushed) = if p.stm == WHITE { (sq + 8, sq - 8) } else { (sq - 8, sq + 8) };
                if p.occ() & (1 << sq | 1 << from) == 0
                    && p.pcs(p.stm ^ 1, PAWN) & 1 << pushed != 0
                    && pawn_attacks(p.stm ^ 1, sq) & p.pcs(p.stm, PAWN) != 0
                {
                    p.ep = sq as u8;
                }
            }
        }
        p.update_castle_touch();
        p.halfmove = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        p.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        p.hash ^= p.castle_key(p.castling);
        if p.ep != NO_SQ {
            p.hash ^= zob_ep(p.ep as usize % 8);
        }
        if p.stm == BLACK {
            p.hash ^= zob_stm();
        }
        p.checkers = p.attackers_to(p.king_sq(p.stm), p.occ()) & p.colors[p.stm ^ 1];
        Some(p)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let pc = self.board[r * 8 + f];
                if pc == NONE_PC {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    let ch = ['p', 'n', 'b', 'r', 'q', 'k'][pc_type(pc)];
                    s.push(if pc_color(pc) == WHITE { ch.to_ascii_uppercase() } else { ch });
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if r > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.stm == WHITE { " w " } else { " b " });
        if self.castling == 0 {
            s.push('-');
        } else {
            let standard = (0..4).all(|i| self.castling & (1 << i) == 0 || self.rook_sq[i] == [7, 0, 63, 56][i])
                && (self.castling & 3 == 0 || self.king_sq(WHITE) == 4)
                && (self.castling & 12 == 0 || self.king_sq(BLACK) == 60);
            for (i, ch) in ['K', 'Q', 'k', 'q'].iter().enumerate() {
                if self.castling & (1 << i) != 0 {
                    if standard {
                        s.push(*ch);
                    } else {
                        let f = (b'a' + self.rook_sq[i] % 8) as char;
                        s.push(if i < 2 { f.to_ascii_uppercase() } else { f });
                    }
                }
            }
        }
        if self.ep == NO_SQ {
            s.push_str(" -");
        } else {
            let e = self.ep as usize;
            s.push_str(&format!(" {}{}", (b'a' + (e % 8) as u8) as char, (b'1' + (e / 8) as u8) as char));
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }
    #[inline(always)]
    pub fn pcs(&self, c: usize, pt: usize) -> u64 {
        self.pieces[pt] & self.colors[c]
    }
    #[inline(always)]
    pub fn king_sq(&self, c: usize) -> usize {
        lsb(self.pcs(c, KING))
    }

    #[inline(always)]
    fn put(&mut self, pc: u8, sq: usize) {
        let b = 1u64 << sq;
        self.pieces[pc_type(pc)] |= b;
        self.colors[pc_color(pc)] |= b;
        self.board[sq] = pc;
        self.hash ^= zob_piece(pc as usize, sq);
        if pc_type(pc) == PAWN {
            self.pawn_key ^= zob_piece(pc as usize, sq);
        } else {
            self.np_key[pc_color(pc)] ^= zob_piece(pc as usize, sq);
        }
    }
    #[inline(always)]
    fn remove(&mut self, sq: usize) {
        let pc = self.board[sq];
        let b = 1u64 << sq;
        self.pieces[pc_type(pc)] ^= b;
        self.colors[pc_color(pc)] ^= b;
        self.board[sq] = NONE_PC;
        self.hash ^= zob_piece(pc as usize, sq);
        if pc_type(pc) == PAWN {
            self.pawn_key ^= zob_piece(pc as usize, sq);
        } else {
            self.np_key[pc_color(pc)] ^= zob_piece(pc as usize, sq);
        }
    }

    #[inline(always)]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        (pawn_attacks(WHITE, sq) & self.pcs(BLACK, PAWN))
            | (pawn_attacks(BLACK, sq) & self.pcs(WHITE, PAWN))
            | (knight_attacks(sq) & self.pieces[KNIGHT])
            | (king_attacks(sq) & self.pieces[KING])
            | (bishop_attacks(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]))
            | (rook_attacks(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]))
    }

    /// Every square attacked by colour `c`: pawns by their capture squares,
    /// sliders through the current occupancy.
    pub fn attacks_by(&self, c: usize) -> u64 {
        let occ = self.occ();
        let p = self.pcs(c, PAWN);
        let mut a = if c == WHITE {
            ((p & !FILE_A) << 7) | ((p & !FILE_H) << 9)
        } else {
            ((p & !FILE_A) >> 9) | ((p & !FILE_H) >> 7)
        };
        let mut b = self.pcs(c, KNIGHT);
        while b != 0 {
            a |= knight_attacks(b.trailing_zeros() as usize);
            b &= b - 1;
        }
        let mut b = self.pcs(c, BISHOP) | self.pcs(c, QUEEN);
        while b != 0 {
            a |= bishop_attacks(b.trailing_zeros() as usize, occ);
            b &= b - 1;
        }
        let mut b = self.pcs(c, ROOK) | self.pcs(c, QUEEN);
        while b != 0 {
            a |= rook_attacks(b.trailing_zeros() as usize, occ);
            b &= b - 1;
        }
        a | king_attacks(self.king_sq(c))
    }

    fn update_castle_touch(&mut self) {
        self.castle_touch = 0;
        for r in 0..4 {
            if self.castling & (1 << r) != 0 {
                self.castle_touch |= (1u64 << self.rook_sq[r]) | (1u64 << self.king_sq(r / 2));
            }
        }
    }

    #[inline(always)]
    fn attacked_occ(&self, sq: usize, by: usize, occ: u64) -> bool {
        (pawn_attacks(by ^ 1, sq) & self.pcs(by, PAWN)) != 0
            || (knight_attacks(sq) & self.pcs(by, KNIGHT)) != 0
            || (king_attacks(sq) & self.pcs(by, KING)) != 0
            || (bishop_attacks(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]) & self.colors[by]) != 0
            || (rook_attacks(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]) & self.colors[by]) != 0
    }

    /// Make a pseudo-legal move. Returns false if it leaves own king in check (position is then invalid).
    #[inline]
    pub fn make_move(&mut self, m: Move) -> bool {
        let us = self.stm;
        let them = us ^ 1;
        let from = mfrom(m);
        let to = mto(m);
        let flag = mflag(m);
        let pc = self.board[from];
        let old_castling = self.castling;
        if self.ep != NO_SQ {
            self.hash ^= zob_ep(self.ep as usize & 7);
            self.ep = NO_SQ;
        }
        self.halfmove += 1;
        if is_castle(m) {
            let q = flag == F_QCASTLE;
            let rsq = self.rook_sq[castle_right(us, q)] as usize;
            self.remove(from);
            self.remove(rsq);
            self.put(pc, to);
            self.put(make_pc(ROOK, us), if q { to + 1 } else { to - 1 });
        } else {
            if flag == F_EP {
                self.remove(to ^ 8);
            } else if self.board[to] != NONE_PC {
                self.remove(to);
                self.halfmove = 0;
            }
            self.remove(from);
            if flag & 8 != 0 {
                self.put(make_pc(promo_pt(m), us), to);
            } else {
                self.put(pc, to);
            }
        }
        if pc_type(pc) == PAWN {
            self.halfmove = 0;
            if flag == F_DOUBLE {
                let e = (from + to) / 2;
                if pawn_attacks(us, e) & self.pcs(them, PAWN) != 0 {
                    self.ep = e as u8;
                    self.hash ^= zob_ep(e & 7);
                }
            }
        }
        // Rights go when the king moves or a castling rook leaves or is captured.
        if ((1u64 << from) | (1u64 << to)) & self.castle_touch != 0 {
            if pc_type(pc) == KING {
                self.castling &= if us == WHITE { !3 } else { !12 };
            }
            for r in 0..4 {
                let rs = self.rook_sq[r] as usize;
                if rs == from || rs == to {
                    self.castling &= !(1 << r);
                }
            }
            self.update_castle_touch();
        }
        if self.castling != old_castling {
            self.hash ^= self.castle_key(old_castling) ^ self.castle_key(self.castling);
        }
        let occ = self.occ();
        if self.attackers_to(self.king_sq(us), occ) & self.colors[them] != 0 {
            return false;
        }
        self.stm = them;
        self.hash ^= zob_stm();
        if us == BLACK {
            self.fullmove += 1;
        }
        self.checkers = self.attackers_to(self.king_sq(them), occ) & self.colors[us];
        true
    }

    pub fn make_null(&mut self) {
        if self.ep != NO_SQ {
            self.hash ^= zob_ep(self.ep as usize & 7);
            self.ep = NO_SQ;
        }
        self.stm ^= 1;
        self.hash ^= zob_stm();
        // A pass isn't a game move: restart the fifty-move count, which also
        // keeps repetition detection (bounded by halfmove) from matching
        // positions across it.
        self.halfmove = 0;
        self.checkers = 0;
    }

    /// All pseudo-legal moves, or the noisy ones (captures, en passant,
    /// queen and knight promotions) alone.
    pub fn gen_moves(&self, list: &mut MoveList, noisy_only: bool) {
        self.gen(list, if noisy_only { GEN_NOISY } else { GEN_NOISY | GEN_QUIET | GEN_UNDERPROMO });
    }

    /// The pseudo-legal moves of the kinds in `want` (GEN_* bits), in a
    /// fixed order: pawn promotions and pushes, pawn captures, en passant,
    /// knight, bishop and queen, rook and queen, king moves, castling. The
    /// relative order of the moves of one kind is the same whatever else is
    /// generated with them, so the search can generate the kinds in stages.
    pub fn gen(&self, list: &mut MoveList, want: u8) {
        let (noisy, quiet) = (want & GEN_NOISY != 0, want & GEN_QUIET != 0);
        let us = self.stm;
        let them = us ^ 1;
        let occ = self.occ();
        let enemy = self.colors[them];
        let empty = !occ;
        let pawns = self.pcs(us, PAWN);
        let (up, rank3, rank8): (i32, u64, u64) = if us == WHITE { (8, RANK_3, RANK_8) } else { (-8, RANK_6, RANK_1) };
        #[inline(always)]
        fn sh(b: u64, d: i32) -> u64 {
            if d > 0 {
                b << d
            } else {
                b >> (-d)
            }
        }
        // In check only moves that answer it can be legal (besides the king's):
        // capturing a single checker or blocking its line; in double check none.
        // The legality test in make_move still handles pins and king safety;
        // this only spares generating and trying moves that can't help.
        let evade = self.evade_mask();
        let push1 = sh(pawns, up) & empty;
        let pushes = push1 & evade;
        for to in Bits(pushes & rank8) {
            let from = (to as i32 - up) as usize;
            if noisy {
                list.push(mk(from, to, F_PROMO + 3));
                // The knight promotion counts as noisy too: it can mate or fork
                // where the queen stalemates (8/5KP1/6Bk/5R2/8/8/8/8 w: g7g8n#).
                list.push(mk(from, to, F_PROMO));
            }
            if want & GEN_UNDERPROMO != 0 {
                list.push(mk(from, to, F_PROMO + 1));
                list.push(mk(from, to, F_PROMO + 2));
            }
        }
        if quiet {
            let push2 = sh(push1 & rank3, up) & empty & evade;
            for to in Bits(pushes & !rank8) {
                list.push(mk((to as i32 - up) as usize, to, F_QUIET));
            }
            for to in Bits(push2) {
                list.push(mk((to as i32 - 2 * up) as usize, to, F_DOUBLE));
            }
        }
        for (mask, d) in [(!FILE_A, up - 1), (!FILE_H, up + 1)] {
            if !noisy {
                break;
            }
            let caps = sh(pawns & mask, d) & enemy & evade;
            for to in Bits(caps & rank8) {
                let from = (to as i32 - d) as usize;
                list.push(mk(from, to, F_PROMO_CAP + 3));
                list.push(mk(from, to, F_PROMO_CAP));
                list.push(mk(from, to, F_PROMO_CAP + 1));
                list.push(mk(from, to, F_PROMO_CAP + 2));
            }
            for to in Bits(caps & !rank8) {
                list.push(mk((to as i32 - d) as usize, to, F_CAPTURE));
            }
        }
        // En passant also answers a check by the pawn it captures (which isn't
        // on the ep square itself).
        let ep_ok = noisy && self.ep != NO_SQ && {
            let victim = (self.ep as i32 - up) as usize;
            evade >> self.ep & 1 != 0 || self.checkers >> victim & 1 != 0
        };
        if ep_ok {
            let e = self.ep as usize;
            for from in Bits(pawn_attacks(them, e) & pawns) {
                list.push(mk(from, e, F_EP));
            }
        }
        let targets = if noisy { enemy } else { 0 } | if quiet { empty } else { 0 };
        let mut add = |from: usize, att: u64| {
            for to in Bits(att & targets) {
                list.push(mk(from, to, if enemy & (1u64 << to) != 0 { F_CAPTURE } else { F_QUIET }));
            }
        };
        let piece_targets = evade;
        for from in Bits(self.pcs(us, KNIGHT)) {
            add(from, knight_attacks(from) & piece_targets);
        }
        for from in Bits((self.pieces[BISHOP] | self.pieces[QUEEN]) & self.colors[us]) {
            add(from, bishop_attacks(from, occ) & piece_targets);
        }
        for from in Bits((self.pieces[ROOK] | self.pieces[QUEEN]) & self.colors[us]) {
            add(from, rook_attacks(from, occ) & piece_targets);
        }
        let ksq = self.king_sq(us);
        add(ksq, king_attacks(ksq));
        if quiet && self.checkers == 0 && self.castling & (3 << (2 * us)) != 0 {
            // The king ends on the g (c) file and the rook on the f (d) file.
            // Every square either piece crosses or lands on must be empty apart
            // from the two of them, and no square the king crosses or lands on
            // may be attacked (checked with both lifted off the board).
            let base = if us == WHITE { 0 } else { 56 };
            for (q, kdest, rdest, flag) in
                [(false, base + 6, base + 5, F_KCASTLE), (true, base + 2, base + 3, F_QCASTLE)]
            {
                let r = castle_right(us, q);
                if self.castling & (1 << r) == 0 {
                    continue;
                }
                let rsq = self.rook_sq[r] as usize;
                let rest = occ & !(1u64 << ksq) & !(1u64 << rsq);
                if (span(ksq, kdest) | span(rsq, rdest)) & rest != 0 {
                    continue;
                }
                if Bits(span(ksq, kdest) & !(1u64 << ksq)).all(|sq| !self.attacked_occ(sq, them, rest)) {
                    list.push(mk(ksq, kdest, flag));
                }
            }
        }
    }

    /// Neither side can mate: bare kings plus at most one minor piece, or
    /// only bishops, all on squares of one colour (a dead position).
    #[inline]
    pub fn insufficient_material(&self) -> bool {
        const DARK: u64 = 0xAA55_AA55_AA55_AA55;
        let heavy = self.pieces[PAWN] | self.pieces[ROOK] | self.pieces[QUEEN];
        let minors = self.pieces[KNIGHT] | self.pieces[BISHOP];
        let b = self.pieces[BISHOP];
        heavy == 0 && (minors.count_ones() <= 1 || (self.pieces[KNIGHT] == 0 && (b & DARK == 0 || b & !DARK == 0)))
    }

    /// The hash of castling rights `c`: the rights, and in Chess960 which
    /// rook each one belongs to (zero for the classical rook squares).
    #[inline]
    fn castle_key(&self, c: u8) -> u64 {
        let mut k = zob_castle(c);
        let mut m = c;
        while m != 0 {
            let r = m.trailing_zeros() as usize;
            k ^= zob_crook(r, self.rook_sq[r] as usize);
            m &= m - 1;
        }
        k
    }

    /// Whether the side to move has any legal move (slow; for rare cases).
    pub fn has_legal_move(&self) -> bool {
        let mut list = MoveList::new();
        self.gen_moves(&mut list, false);
        (0..list.len()).any(|i| {
            let mut c = *self;
            c.make_move(list[i])
        })
    }

    pub fn has_non_pawns(&self, c: usize) -> bool {
        (self.colors[c] & !(self.pieces[PAWN] | self.pieces[KING])) != 0
    }

    pub fn non_pawn_count(&self, c: usize) -> u32 {
        (self.colors[c] & !(self.pieces[PAWN] | self.pieces[KING])).count_ones()
    }

    #[inline]
    pub fn captured_type(&self, m: Move) -> usize {
        if mflag(m) == F_EP {
            PAWN
        } else if is_castle(m) {
            6
        } else {
            let pc = self.board[mto(m)];
            if pc == NONE_PC {
                6
            } else {
                pc_type(pc)
            }
        }
    }

    /// Cheapest piece of `side` among `candidates`: returns its square bit and piece type.
    /// Among several pieces of the same type the one on the lowest square is chosen.
    #[inline(always)]
    fn least_valuable_attacker(&self, candidates: u64, side: usize) -> Option<(u64, usize)> {
        let own = candidates & self.colors[side];
        if own == 0 {
            return None;
        }
        for pt in PAWN..=KING {
            let group = own & self.pieces[pt];
            if group != 0 {
                return Some((group & group.wrapping_neg(), pt));
            }
        }
        None
    }

    /// Is the piece on `bit` (of `side`, not a king) pinned to its own king by
    /// an enemy slider still on the board in `occupied`, with `target` off the
    /// pin line, so that it cannot capture there? A pinned piece may still
    /// capture along the line, including the pinner itself.
    fn pinned_off_line(&self, bit: u64, side: usize, occupied: u64, target: usize) -> bool {
        let ksq = self.king_sq(side);
        let them = self.colors[side ^ 1] & occupied;
        let seen = rook_attacks(ksq, occupied);
        let pinner = if seen & bit != 0 {
            rook_attacks(ksq, occupied ^ bit) & !seen & (self.pieces[ROOK] | self.pieces[QUEEN]) & them
        } else {
            let seen = bishop_attacks(ksq, occupied);
            if seen & bit == 0 {
                return false;
            }
            bishop_attacks(ksq, occupied ^ bit) & !seen & (self.pieces[BISHOP] | self.pieces[QUEEN]) & them
        };
        if pinner == 0 {
            return false;
        }
        let p = pinner.trailing_zeros() as usize;
        (between(ksq, p) | pinner) & (1u64 << target) == 0
    }

    /// Static exchange evaluation as a yes/no question: does playing `m` and then
    /// letting both sides trade on the destination square (always with their cheapest
    /// piece) leave the mover with at least `threshold` centipawns of material gain?
    ///
    /// The exchange is played out one capture at a time while a running `balance`
    /// (material won so far, seen from the side that played `m`) is updated. After every
    /// capture the other side may simply stop trading. It will stop exactly when stopping
    /// already puts the balance on its side of the threshold, so each capture either
    /// settles the answer immediately or forces the opponent to recapture. When the side
    /// that must recapture has nothing left to capture with, the side that captured last
    /// has won the argument. Removing a capturer from the occupancy can uncover a slider
    /// standing behind it; those x-ray attackers are added to the pool as they appear.
    /// A king may only join in when the other side has no attackers left on the square.
    /// Castling is not examined and counts as a zero gain; promotions include the
    /// promotion gain (with the promoted piece left on the target) and en passant
    /// removes the captured pawn from the occupancy.
    /// `val` holds the piece values by piece type (the search's SEE parameters).
    #[inline(always)]
    pub fn see_ge(&self, m: Move, threshold: i32, val: &[i32; 7]) -> bool {
        self.see_ge_impl(m, threshold, val, crate::params::on(crate::params::P::UsePinSee))
    }

    /// `see_ge` with the pin rule chosen by the caller (the tests compare both).
    fn see_ge_impl(&self, m: Move, threshold: i32, val: &[i32; 7], pins: bool) -> bool {
        let flag = mflag(m);
        if is_castle(m) {
            return threshold <= 0;
        }
        let us = self.stm;
        let origin = mfrom(m);
        let target = mto(m);

        // Best case: nobody recaptures. If even that falls short, the answer is no.
        let mut balance = val[self.captured_type(m)];
        let mut victim = if is_promo(m) {
            let pt = promo_pt(m);
            balance += val[pt] - val[PAWN];
            pt
        } else {
            pc_type(self.board[origin])
        };
        if balance < threshold {
            return false;
        }
        // Worst case: the moved piece is lost for nothing more (plus a queen
        // promotion if an enemy pawn can recapture on its back rank). If that
        // still clears the bar, the answer is yes.
        let enemy_promo = (us == WHITE && target < 8) || (us == BLACK && target >= 56);
        let worst_loss = val[victim] + if enemy_promo { val[QUEEN] - val[PAWN] } else { 0 };
        if balance - worst_loss >= threshold {
            return true;
        }

        let diagonal = self.pieces[BISHOP] | self.pieces[QUEEN];
        let straight = self.pieces[ROOK] | self.pieces[QUEEN];
        let mut occupied = self.occ() & !(1u64 << origin) & !(1u64 << target);
        if flag == F_EP {
            occupied &= !(1u64 << (target ^ 8));
        }
        let mut pool = self.attackers_to(target, occupied);
        let mut last_capturer = us;
        let promo_rank = target < 8 || target >= 56;

        loop {
            let recapturer = last_capturer ^ 1;
            pool &= occupied;
            let Some((bit, pt)) = self.least_valuable_attacker(pool, recapturer) else {
                return last_capturer == us;
            };
            if pt == KING && pool & self.colors[last_capturer] != 0 {
                // Taking with the king would walk into a recapture: not allowed.
                return last_capturer == us;
            }
            // A piece pinned to its king cannot leave the pin line: it is
            // out of the exchange while its pinner stands (the pinner joining
            // the exchange, and so leaving `occupied`, frees it).
            if pins && pt != KING && self.pinned_off_line(bit, recapturer, occupied, target) {
                pool ^= bit;
                continue;
            }

            // The recapture happens; the opponent of `recapturer` now decides whether
            // to go on, and stops at once if the balance already suits it.
            let (gain, next_victim) = if promo_rank && pt == PAWN {
                (val[victim] + val[QUEEN] - val[PAWN], QUEEN)
            } else {
                (val[victim], pt)
            };
            if recapturer == us {
                balance += gain;
                if balance < threshold {
                    return false;
                }
            } else {
                balance -= gain;
                if balance >= threshold {
                    return true;
                }
            }
            victim = next_victim;
            last_capturer = recapturer;
            occupied ^= bit;
            match pt {
                PAWN | BISHOP => pool |= bishop_attacks(target, occupied) & diagonal,
                ROOK => pool |= rook_attacks(target, occupied) & straight,
                QUEEN => {
                    pool |= (bishop_attacks(target, occupied) & diagonal) | (rook_attacks(target, occupied) & straight)
                }
                _ => {}
            }
        }
    }

    /// Squares a non-king move must reach to answer a check: anywhere when not
    /// in check, the checker or a square between it and the king in single
    /// check, none in double check. (En passant can also capture the checker
    /// from beside it; the generator allows for that.)
    #[inline(always)]
    fn evade_mask(&self) -> u64 {
        match self.checkers.count_ones() {
            0 => !0,
            1 => self.checkers | between(self.king_sq(self.stm), self.checkers.trailing_zeros() as usize),
            _ => 0,
        }
    }

    pub fn is_pseudo_legal(&self, m: Move) -> bool {
        if m == NO_MOVE {
            return false;
        }
        let from = mfrom(m);
        let to = mto(m);
        let flag = mflag(m);
        let pc = self.board[from];
        let us = self.stm;
        if pc == NONE_PC || pc_color(pc) != us {
            return false;
        }
        if flag == F_KCASTLE || flag == F_QCASTLE || flag == F_EP || flag == 6 || flag == 7 {
            let mut list = MoveList::new();
            self.gen_moves(&mut list, false);
            return list.as_slice().contains(&m);
        }
        if from == to {
            return false;
        }
        // In check the generator only makes moves that answer it (see gen_moves).
        if pc_type(pc) != KING && self.evade_mask() >> to & 1 == 0 {
            return false;
        }
        let target = self.board[to];
        if target != NONE_PC && (pc_color(target) == us || pc_type(target) == KING) {
            return false;
        }
        let cap = flag & 4 != 0;
        if cap != (target != NONE_PC) {
            return false;
        }
        let pt = pc_type(pc);
        if pt == PAWN {
            let last = (to >> 3) == if us == WHITE { 7 } else { 0 };
            if last != (flag & 8 != 0) {
                return false;
            }
            if cap {
                return pawn_attacks(us, from) & (1u64 << to) != 0;
            }
            let fwd = if us == WHITE { from + 8 } else { from.wrapping_sub(8) };
            if flag == F_DOUBLE {
                let start = (from >> 3) == if us == WHITE { 1 } else { 6 };
                let to2 = if us == WHITE { from + 16 } else { from.wrapping_sub(16) };
                return start && to == to2 && self.board[fwd] == NONE_PC;
            }
            return to == fwd;
        }
        if flag != F_QUIET && flag != F_CAPTURE {
            return false;
        }
        let occ = self.occ();
        let att = match pt {
            KNIGHT => knight_attacks(from),
            BISHOP => bishop_attacks(from, occ),
            ROOK => rook_attacks(from, occ),
            QUEEN => bishop_attacks(from, occ) | rook_attacks(from, occ),
            _ => king_attacks(from),
        };
        att & (1u64 << to) != 0
    }

    /// UCI text of a move made in this position (or any later position of the
    /// same game, since the castling rooks' home squares never change). With
    /// UCI_Chess960 castling is written king-takes-rook; so is a castle whose
    /// king or rook isn't on its classical square, since the king's
    /// destination alone could also be a plain king move (or no move at all).
    pub fn move_uci(&self, m: Move) -> String {
        if is_castle(m) {
            let us = if mfrom(m) < 8 { WHITE } else { BLACK };
            let right = castle_right(us, mflag(m) == F_QCASTLE);
            let rsq = self.rook_sq[right] as usize;
            let standard = mfrom(m) == [4, 60][us] && rsq == [7, 0, 63, 56][right];
            if CHESS960.load(std::sync::atomic::Ordering::Relaxed) || !standard {
                return format!("{}{}", sq_str(mfrom(m)), sq_str(rsq));
            }
        }
        move_str(m)
    }

    pub fn parse_move(&self, s: &str) -> Option<Move> {
        let mut list = MoveList::new();
        self.gen_moves(&mut list, false);
        for i in 0..list.len() {
            let m = list[i];
            if self.move_uci(m) == s {
                let mut c = *self;
                if c.make_move(m) {
                    return Some(m);
                }
            }
        }
        None
    }
}

pub fn perft(pos: &Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    pos.gen_moves(&mut list, false);
    let mut n = 0;
    for i in 0..list.len() {
        let mut c = *pos;
        if c.make_move(list[i]) {
            n += if depth <= 1 { 1 } else { perft(&c, depth - 1) };
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SEE leaves pinned pieces out of the exchange: Bxd5 wins a pawn because
    /// exd5 is illegal (the e6 pawn is pinned by Re1 against Ke8), and a pawn
    /// pinned along a file may still capture on that file.
    #[test]
    fn see_pinned_pieces() {
        crate::attacks::init();
        let val = [100, 320, 330, 500, 950, 20000, 0];
        let p = Position::from_fen("4k3/8/4p3/3p4/2B5/8/8/K3R3 w - - 0 1").unwrap();
        let m = p.parse_move("c4d5").unwrap();
        assert!(p.see_ge(m, 0, &val));
        assert!(p.see_ge(m, 100, &val));
        // No pin (king off the file): the pawn recaptures and Bxd5 loses.
        let q = Position::from_fen("3k4/8/4p3/3p4/2B5/8/8/K3R3 w - - 0 1").unwrap();
        assert!(!q.see_ge(q.parse_move("c4d5").unwrap(), 0, &val));
        // Pinned along the file but capturing on the file: Rxe6 is taken back.
        let r = Position::from_fen("4k3/8/4p3/4R3/8/8/8/K7 w - - 0 1").unwrap();
        let r2 = Position::from_fen("4k3/4q3/4p3/4R3/8/8/8/K7 w - - 0 1").unwrap();
        assert!(r.see_ge(r.parse_move("e5e6").unwrap(), 0, &val));
        assert!(!r2.see_ge(r2.parse_move("e5e6").unwrap(), 0, &val));
    }

    /// SEE evaluates promotions (quiet, capture, defended, and promoting
    /// recaptures on the back rank) and en passant (including x-rays uncovered
    /// behind the captured pawn).
    #[test]
    fn see_promotions_and_en_passant() {
        crate::attacks::init();
        let val = [100, 320, 330, 500, 950, 20000, 0];

        // Undefended quiet promotions: gain = val[promo] - val[PAWN].
        let p = Position::from_fen("k7/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let q = p.parse_move("e7e8q").unwrap();
        assert!(p.see_ge(q, 850, &val));
        assert!(!p.see_ge(q, 851, &val));
        let n = p.parse_move("e7e8n").unwrap();
        assert!(p.see_ge(n, 220, &val));
        assert!(!p.see_ge(n, 221, &val));

        // Promotion straight into an enemy rook loses the pawn (-100).
        let p = Position::from_fen("k6r/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let m = p.parse_move("e7e8q").unwrap();
        assert!(p.see_ge(m, -100, &val));
        assert!(!p.see_ge(m, -99, &val));

        // Same, with a friendly rook backing e8: e8=Q Rxe8 Rxe8 wins the exchange (+400).
        let p = Position::from_fen("k6r/4P3/8/8/8/8/4R3/4K3 w - - 0 1").unwrap();
        let m = p.parse_move("e7e8q").unwrap();
        assert!(p.see_ge(m, 400, &val));
        assert!(!p.see_ge(m, 401, &val));

        // Capture promotion taking a defended rook: +500 + 850 - 950 = +400.
        let p = Position::from_fen("k2r3r/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let m = p.parse_move("e7d8q").unwrap();
        assert!(p.see_ge(m, 400, &val));
        assert!(!p.see_ge(m, 401, &val));

        // Promoting recapture on the 8th rank: Qxe8 (+950) Rxe8 (0) dxe8=Q (+1350) => SEE = +950.
        let p = Position::from_fen("k3q2r/3P4/8/8/8/8/4Q3/4K3 w - - 0 1").unwrap();
        let m = p.parse_move("e2e8").unwrap();
        assert!(p.see_ge(m, 950, &val));
        assert!(!p.see_ge(m, 951, &val));

        // Enemy promoting recapture on the 1st rank: Rxe1 (+500) dxe1=Q (-850) => SEE = -850.
        let p = Position::from_fen("4k3/8/8/8/8/8/3p4/K3r2R w - - 0 1").unwrap();
        let m = p.parse_move("h1e1").unwrap();
        assert!(p.see_ge(m, -850, &val));
        assert!(!p.see_ge(m, -849, &val));

        // Undefended en passant wins a pawn (+100).
        let p = Position::from_fen("4k3/8/8/4Pp2/8/8/8/4K3 w - f6 0 1").unwrap();
        let m = p.parse_move("e5f6").unwrap();
        assert!(p.see_ge(m, 100, &val));
        assert!(!p.see_ge(m, 101, &val));

        // Defended en passant trades pawns (0).
        let p = Position::from_fen("4k3/6p1/8/4Pp2/8/8/8/4K3 w - f6 0 1").unwrap();
        let m = p.parse_move("e5f6").unwrap();
        assert!(p.see_ge(m, 0, &val));
        assert!(!p.see_ge(m, 1, &val));

        // Removing the captured pawn on f5 uncovers Rf2 defending f6: exf6 gxf6 Rxf6 (+100).
        let p = Position::from_fen("4k3/6p1/8/4Pp2/8/8/5R2/4K3 w - f6 0 1").unwrap();
        let m = p.parse_move("e5f6").unwrap();
        assert!(p.see_ge(m, 100, &val));
        assert!(!p.see_ge(m, 101, &val));
    }

    /// Chess960: which rook a castling right belongs to is part of the
    /// position, so it must be part of the hash (with RR on a1/b1, right A
    /// is blocked by the b1 rook, right B can castle).
    #[test]
    fn castling_rook_in_hash() {
        crate::attacks::init();
        let a = Position::from_fen("4k3/8/8/8/8/8/8/RR2K3 w A - 0 1").unwrap();
        let b = Position::from_fen("4k3/8/8/8/8/8/8/RR2K3 w B - 0 1").unwrap();
        assert_eq!(a.castling, b.castling, "same right bit");
        assert_ne!(a.hash, b.hash);
    }

    /// Positions from random games out of the perft suite, whose last five
    /// entries are Chess960 positions (kings and rooks off their classical
    /// squares), so 960 castling is exercised too.
    fn random_positions(per_start: usize, plies: usize) -> Vec<Position> {
        let text = include_str!("../tests/perft.epd");
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut out = Vec::new();
        for line in text.lines() {
            let fen = line.split(';').next().unwrap().trim();
            let Some(start) = Position::from_fen(fen) else { continue };
            for _ in 0..per_start {
                let mut pos = start;
                for _ in 0..plies {
                    out.push(pos);
                    let mut list = MoveList::new();
                    pos.gen_moves(&mut list, false);
                    let legal: Vec<Move> = (0..list.len())
                        .map(|i| list[i])
                        .filter(|&m| {
                            let mut c = pos;
                            c.make_move(m)
                        })
                        .collect();
                    if legal.is_empty() || pos.halfmove >= 100 {
                        break;
                    }
                    let m = legal[(rnd() % legal.len() as u64) as usize];
                    pos.make_move(m);
                }
            }
        }
        out
    }

    /// Malformed FENs are rejected; perft at depth 0 counts the position.
    #[test]
    fn fen_layout_and_perft_zero() {
        crate::attacks::init();
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let p = Position::from_fen(start).unwrap();
        assert_eq!(perft(&p, 0), 1);
        assert_eq!(perft(&p, 1), 20);
        for bad in [
            "4k3/8/8/8/8/8/8/8/4K3 w - - 0 1", // nine ranks
            "4k3/8/8/8/8/8/4K3 w - - 0 1",     // seven ranks
            "4k3/8/8/8/8/8/8/4K2 w - - 0 1",   // short rank
            "4k3/8/8/8/8/8/8/4K4 w - - 0 1",   // long rank
            "4k3/8/8/8/8/8/8/4K3 x - - 0 1",   // side to move
            "4k3/8/8/8/8/8/8/4K3/ w - - 0 1",  // trailing slash
        ] {
            assert!(Position::from_fen(bad).is_none(), "accepted {}", bad);
        }
    }

    /// Same-coloured bishops only is a dead position; noisy generation
    /// includes the knight promotion.
    #[test]
    fn dead_bishops_and_knight_promotion() {
        crate::attacks::init();
        let dead = |f: &str| Position::from_fen(f).unwrap().insufficient_material();
        assert!(dead("7k/8/8/8/8/8/1b6/2B3K1 w - - 0 1"));
        assert!(dead("7k/8/8/8/8/8/8/2B3K1 w - - 0 1"));
        assert!(!dead("7k/8/8/8/8/8/2b5/2B3K1 w - - 0 1"));
        assert!(!dead("7k/8/8/8/8/8/1n6/2B3K1 w - - 0 1"));
        let p = Position::from_fen("8/5KP1/6Bk/5R2/8/8/8/8 w - - 0 1").unwrap();
        let mut l = MoveList::new();
        p.gen_moves(&mut l, true);
        assert!((0..l.len()).any(|i| p.move_uci(l[i]) == "g7g8n"));
    }

    /// A null move restarts the fifty-move count, so a pass can't make a
    /// fifty-move draw or a repetition with positions before it.
    #[test]
    fn null_move_resets_halfmove() {
        crate::attacks::init();
        let mut p = Position::from_fen("R5nk/5K1P/6R1/8/8/8/8/8 b - - 99 1").unwrap();
        p.make_null();
        assert_eq!(p.halfmove, 0);
    }

    /// A Chess960 castle prints as king-takes-rook even with UCI_Chess960
    /// off: the king's destination alone could be a plain king move.
    #[test]
    fn nonstandard_castle_prints_king_takes_rook() {
        crate::attacks::init();
        let pos = Position::from_fen("rk3br1/pp3np1/2ppbp1p/4p2P/2N1PP2/P3B3/KPP2NPQ/3R1B1R b a - 0 18").unwrap();
        let mut list = MoveList::new();
        pos.gen_moves(&mut list, false);
        let castle = (0..list.len()).map(|i| list[i]).find(|&m| is_castle(m)).expect("a castle");
        assert_eq!(pos.move_uci(castle), "b8a8");
        assert_eq!(pos.parse_move("b8a8"), Some(castle));
        assert_ne!(pos.parse_move("b8c8"), Some(castle));
    }

    /// is_pseudo_legal (used on TT and other stored moves) must accept exactly
    /// the moves the generator produces, for every 16-bit encoding.
    #[test]
    fn pseudo_legal_matches_generator_exhaustively() {
        crate::attacks::init();
        let positions = random_positions(4, 75);
        assert!(positions.len() > 1000);
        for pos in &positions {
            let mut list = MoveList::new();
            pos.gen_moves(&mut list, false);
            let mut generated = vec![false; 1 << 16];
            for i in 0..list.len() {
                generated[list[i] as usize] = true;
            }
            let mut noisy = MoveList::new();
            pos.gen_moves(&mut noisy, true);
            for i in 0..noisy.len() {
                assert!(generated[noisy[i] as usize], "noisy move not in full list");
            }
            for m in 0..=u16::MAX {
                assert_eq!(
                    pos.is_pseudo_legal(m),
                    generated[m as usize],
                    "is_pseudo_legal({:#06x}) disagrees with the generator",
                    m
                );
            }
        }
    }

    /// Every count in the perft suite up to a node budget (the deep entries are
    /// left to `incipit epd tests/perft.epd perft 6`), so move generation, including the Chess960
    /// castles of the suite's last five positions, can't regress unnoticed.
    #[test]
    fn perft_suite_counts() {
        crate::attacks::init();
        let mut chess960 = 0;
        for line in include_str!("../tests/perft.epd").lines() {
            let mut parts = line.split(';');
            let fen = parts.next().unwrap().trim();
            let pos = Position::from_fen(fen).expect(fen);
            let mut checked = 0;
            for entry in parts {
                let (d, exp) = entry.trim()[1..].split_once(' ').unwrap();
                let exp: u64 = exp.trim().parse().unwrap();
                if exp > 1_000_000 {
                    continue;
                }
                assert_eq!(perft(&pos, d.parse().unwrap()), exp, "{fen} depth {d}");
                checked += 1;
            }
            assert!(checked >= 3, "{fen}: too few depths under the budget");
            let castling = fen.split(' ').nth(2).unwrap();
            chess960 += castling.chars().any(|c| !"KQkq-".contains(c)) as usize;
        }
        assert!(chess960 >= 5, "the suite lost its Chess960 positions");
    }

    /// Every castle reached in random Chess960 games prints king-takes-rook
    /// (the king's own destination could be a plain king move, or no move at
    /// all when the king starts there) and parses back to the same move.
    #[test]
    fn chess960_castles_round_trip() {
        crate::attacks::init();
        let mut castles = 0;
        let mut king_stays = 0;
        for pos in random_positions(8, 40) {
            let mut list = MoveList::new();
            pos.gen_moves(&mut list, false);
            for m in (0..list.len()).map(|i| list[i]).filter(|&m| is_castle(m)) {
                let mut c = pos;
                if !c.make_move(m) {
                    continue;
                }
                let us = if mfrom(m) < 8 { WHITE } else { BLACK };
                let rsq = pos.rook_sq[castle_right(us, mflag(m) == F_QCASTLE)] as usize;
                let text = pos.move_uci(m);
                if mfrom(m) != [4, 60][us] {
                    assert_eq!(text, format!("{}{}", sq_str(mfrom(m)), sq_str(rsq)));
                }
                assert_eq!(pos.parse_move(&text), Some(m), "{text}");
                castles += 1;
                king_stays += (mfrom(m) == mto(m)) as usize;
            }
        }
        assert!(castles >= 50, "only {castles} castles reached");
        println!("{castles} castles, {king_stays} with the king staying put");
    }
}
