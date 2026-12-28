// Self-play data generation for NNUE training.
use crate::position::*;
use crate::search::*;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// 32-byte packed position: occupancy, piece nibbles, white-relative score, result (0=black win,1=draw,2=white win), stm.
pub fn pack(pos: &Position, score_white: i16, result: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    let occ = pos.occ();
    out[0..8].copy_from_slice(&occ.to_le_bytes());
    let mut i = 0;
    for sq in crate::attacks::Bits(occ) {
        let pc = pos.board[sq];
        out[8 + i / 2] |= pc << ((i & 1) * 4);
        i += 1;
    }
    out[24..26].copy_from_slice(&score_white.to_le_bytes());
    out[26] = result;
    out[27] = pos.stm as u8;
    out
}

fn legal_moves(pos: &Position) -> Vec<Move> {
    let mut list = MoveList::new();
    pos.gen_moves(&mut list, false);
    let mut v = Vec::new();
    for i in 0..list.len() {
        let mut c = *pos;
        if c.make_move(list[i]) {
            v.push(list[i]);
        }
    }
    v
}

fn insufficient(pos: &Position) -> bool {
    let n = pos.occ().count_ones();
    if n == 2 {
        return true;
    }
    n == 3 && (pos.pieces[KNIGHT] | pos.pieces[BISHOP]) != 0
}

/// splitmix64: unrelated outputs for nearby inputs.
fn mix(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Self-play for `seconds` on `threads` threads, each appending whole
/// records to `{prefix}_{thread}.bin` (an existing file is extended, never
/// truncated) and flushing every 200 of its own games. `seed` makes a run
/// reproducible (0: from the clock).
pub fn run(threads: usize, prefix: &str, nodes: u64, seconds: u64, seed: u64) {
    let total_pos = Arc::new(AtomicU64::new(0));
    let total_games = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let mut hs = Vec::new();
    for t in 0..threads {
        let prefix = prefix.to_string();
        let total_pos = total_pos.clone();
        let total_games = total_games.clone();
        hs.push(std::thread::spawn(move || {
            let base = if seed != 0 {
                seed
            } else {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64
            };
            // Mixed before the low bit is set, or seeds 2k and 2k + 1 would play the same games.
            let mut rng = Rng(mix(base ^ (t as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15)) | 1);
            let path = format!("{}_{}.bin", prefix, t);
            let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap_or_else(|e| {
                eprintln!("{}: {}", path, e);
                std::process::exit(1)
            });
            let mut f = std::io::BufWriter::new(file);
            let mut my_games = 0u64;
            let mut s = Searcher::new(8, Arc::new(AtomicBool::new(false)));
            s.silent = true;
            let lim = Limits { soft_ms: None, hard_ms: None, depth: 64, nodes: Some(nodes) };
            while start.elapsed().as_secs() < seconds {
                // random opening
                let mut pos = Position::from_fen(START_FEN).unwrap();
                let mut hist: Vec<u64> = Vec::new();
                let nrand = 8 + (rng.next() % 2) as usize;
                let mut ok = true;
                for _ in 0..nrand {
                    let mv = legal_moves(&pos);
                    if mv.is_empty() {
                        ok = false;
                        break;
                    }
                    let m = mv[(rng.next() % mv.len() as u64) as usize];
                    hist.push(pos.hash);
                    pos.make_move(m);
                }
                if !ok || legal_moves(&pos).is_empty() {
                    continue;
                }
                s.clear();
                s.hash_hist = hist.clone();
                let (_, sc) = s.search(&pos, &lim);
                if sc.abs() > 500 {
                    continue;
                }
                let mut recs: Vec<(Position, i16)> = Vec::new();
                let result: u8;
                let mut win_cnt = 0i32;
                let mut draw_cnt = 0;
                let mut ply = 0;
                loop {
                    let mv = legal_moves(&pos);
                    if mv.is_empty() {
                        result = if pos.checkers != 0 {
                            if pos.stm == WHITE {
                                0
                            } else {
                                2
                            }
                        } else {
                            1
                        };
                        break;
                    }
                    if pos.halfmove >= 100 || insufficient(&pos) {
                        result = 1;
                        break;
                    }
                    // Threefold: two earlier occurrences, same side to move, since
                    // the last irreversible move.
                    let mut reps = 0;
                    let n = hist.len();
                    let mut k = 2;
                    while k <= (pos.halfmove as usize).min(n) {
                        if hist[n - k] == pos.hash {
                            reps += 1;
                        }
                        k += 2;
                    }
                    if reps >= 2 {
                        result = 1;
                        break;
                    }
                    s.hash_hist = hist.clone();
                    let (m, sc) = s.search(&pos, &lim);
                    if m == NO_MOVE {
                        result = 1;
                        break;
                    }
                    let ws = if pos.stm == WHITE { sc } else { -sc };
                    // Adjudicate a win after 4 consecutive scores >= 2000 for the
                    // same side (White-relative sign kept in win_cnt's sign).
                    if ws >= 2000 {
                        win_cnt = win_cnt.max(0) + 1;
                    } else if ws <= -2000 {
                        win_cnt = win_cnt.min(0) - 1;
                    } else {
                        win_cnt = 0;
                    }
                    if win_cnt.abs() >= 4 {
                        result = if win_cnt > 0 { 2 } else { 0 };
                        break;
                    }
                    if ply >= 80 && sc.abs() <= 8 {
                        draw_cnt += 1;
                    } else {
                        draw_cnt = 0;
                    }
                    if draw_cnt >= 10 || ply >= 400 {
                        result = 1;
                        break;
                    }
                    if pos.checkers == 0 && !is_noisy(m) && sc.abs() < MATE_BOUND {
                        recs.push((pos, ws.clamp(-32000, 32000) as i16));
                    }
                    hist.push(pos.hash);
                    pos.make_move(m);
                    ply += 1;
                }
                for (p, ws) in recs.iter() {
                    f.write_all(&pack(p, *ws, result)).unwrap();
                }
                total_pos.fetch_add(recs.len() as u64, Ordering::Relaxed);
                total_games.fetch_add(1, Ordering::Relaxed);
                my_games += 1;
                if my_games % 200 == 0 {
                    let _ = f.flush();
                }
                if t == 0 && rng.next() % 50 == 0 {
                    let el = start.elapsed().as_secs_f64();
                    let p = total_pos.load(Ordering::Relaxed);
                    println!(
                        "games {} positions {} ({:.0} pos/s) elapsed {:.0}s",
                        total_games.load(Ordering::Relaxed),
                        p,
                        p as f64 / el,
                        el
                    );
                }
            }
            f.flush().unwrap();
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    println!("done games {} positions {}", total_games.load(Ordering::Relaxed), total_pos.load(Ordering::Relaxed));
}

/// OpenBench datagen openings:
///   genfens <N> seed <S> book <None|path.epd> [moves <K>] [nodes <K>] [maxeval <cp>]
///           [sample <K>] [multipv <M>] [margin <cp>] [snodes <K>]
/// Prints N lines `info string genfens <FEN>`, a deterministic function of the arguments.
/// Each opening is a book line (or the start position) plus `moves` or `moves + 1` random
/// plies (default 8 without a book, 2 with one; 0 when sampling). With `sample K`, it then
/// plays K or K + 1 sampled plies: a `multipv`-line search (default 8) of `snodes` nodes
/// (default 20000), and a uniform pick among the lines within `margin` cp (default 40)
/// of the best. Positions in check, with no legal moves,
/// repeated within the run, or scoring beyond `maxeval` in a `nodes`-limited search are
/// rejected. Unrecognised arguments are ignored.
pub fn genfens(toks: &[&str]) {
    let n: usize = toks.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut seed = 0u64;
    let mut book_path: Option<&str> = None;
    let mut moves: Option<usize> = None;
    let mut nodes = 5000u64;
    let mut maxeval = 500i32;
    let mut sample = 0usize;
    let mut spv = 8usize;
    let mut margin = 40i32;
    let mut snodes = 20000u64;
    // dfrc: start each opening from a random double-Fischer-random position
    // (each side gets its own Chess960 back rank) instead of the book or the
    // start position. OB plays Chess960 when the book's name says FRC/960, so
    // pair this with such a book name.
    let mut dfrc = false;
    let mut i = 2;
    while i < toks.len() {
        let v = toks.get(i + 1).copied().unwrap_or("");
        let used = match toks[i] {
            "seed" => v.parse().map(|x| seed = x).is_ok(),
            "book" => {
                book_path = if v == "None" { None } else { Some(v) };
                !v.is_empty()
            }
            "moves" => v.parse().map(|x| moves = Some(x)).is_ok(),
            "nodes" => v.parse().map(|x: u64| nodes = x.max(1)).is_ok(),
            "maxeval" => v.parse().map(|x| maxeval = x).is_ok(),
            "sample" => v.parse().map(|x| sample = x).is_ok(),
            "multipv" => v.parse().map(|x: usize| spv = x.max(1)).is_ok(),
            "margin" => v.parse().map(|x| margin = x).is_ok(),
            "snodes" => v.parse().map(|x: u64| snodes = x.max(1)).is_ok(),
            "dfrc" => {
                dfrc = true;
                i += 1;
                continue;
            }
            _ => false,
        };
        i += if used { 2 } else { 1 };
    }

    let book: Vec<Position> = match book_path {
        _ if dfrc => Vec::new(),
        None => vec![Position::from_fen(START_FEN).unwrap()],
        Some(path) => {
            // Errors go to stderr only (an `info string genfens` line would be
            // read as an opening) and return: inside the UCI loop, exiting would
            // end the engine.
            let text = match std::fs::read_to_string(path) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("genfens: cannot read book {}: {}", path, e);
                    return;
                }
            };
            // EPD: first four fields are the position; any operations after them are ignored.
            // A line that is a full six-field FEN keeps its move counters, so games from
            // book lines record their true ply (the trainer's ply filter reads it).
            let book: Vec<Position> = text
                .lines()
                .filter_map(|l| {
                    let all: Vec<&str> = l.split_whitespace().collect();
                    let counters = all.len() >= 6 && all[4..6].iter().all(|x| x.parse::<u32>().is_ok());
                    let f = &all[..all.len().min(if counters { 6 } else { 4 })];
                    if f.len() >= 4 {
                        Position::from_fen(&f.join(" "))
                    } else {
                        None
                    }
                })
                .collect();
            if book.is_empty() {
                eprintln!("genfens: no positions in book {}", path);
                return;
            }
            book
        }
    };
    let base = moves.unwrap_or(if sample > 0 {
        0
    } else if book_path.is_some() && !dfrc {
        2
    } else {
        8
    });

    // splitmix64 so that nearby seeds (1, 2, 3...) give unrelated streams, and never zero.
    let mut rng = Rng(mix(seed) | 1);

    let mut s = Searcher::new(8, Arc::new(AtomicBool::new(false)));
    s.silent = true;
    let lim = Limits { soft_ms: None, hard_ms: None, depth: 64, nodes: Some(nodes) };
    let slim = Limits { soft_ms: None, hard_ms: None, depth: 64, nodes: Some(snodes) };
    let mut seen = std::collections::HashSet::new();
    let stdout = std::io::stdout();
    let mut done = 0;
    // Rejected attempts in a row. Past STUCK, the book can't give n distinct
    // positions (small book, few random moves), so repeats are allowed; past
    // 2 * STUCK nothing passes the eval filter either: give up rather than hang.
    const STUCK: usize = 1000;
    let mut fails = 0;
    let mut repeats = false;
    while done < n {
        if fails == STUCK && !repeats {
            eprintln!("genfens: fewer than {} distinct positions found; allowing repeats", n);
            repeats = true;
        } else if fails == 2 * STUCK {
            eprintln!("genfens: no position passes maxeval {} after {} tries; giving up", maxeval, fails);
            return;
        }
        fails += 1;
        let mut pos = if dfrc { dfrc_start(&mut rng) } else { book[(rng.next() % book.len() as u64) as usize] };
        let nrand = if base > 0 { base + (rng.next() % 2) as usize } else { 0 };
        let mut ok = true;
        for _ in 0..nrand {
            let mv = legal_moves(&pos);
            if mv.is_empty() {
                ok = false;
                break;
            }
            pos.make_move(mv[(rng.next() % mv.len() as u64) as usize]);
        }
        let nsample = if sample > 0 && ok { sample + (rng.next() % 2) as usize } else { 0 };
        s.multi_pv = spv;
        for _ in 0..nsample {
            if legal_moves(&pos).is_empty() {
                ok = false;
                break;
            }
            pos.make_move(sample_move(&mut s, &pos, &slim, margin, &mut rng));
        }
        s.multi_pv = 1;
        if !ok || pos.checkers != 0 || legal_moves(&pos).is_empty() || (!seen.insert(pos.hash) && !repeats) {
            continue;
        }
        s.clear();
        s.hash_hist.clear();
        let (_, sc) = s.search(&pos, &lim);
        if sc.abs() > maxeval {
            continue;
        }
        let mut out = stdout.lock();
        let _ = writeln!(out, "info string genfens {}", pos.to_fen());
        let _ = out.flush();
        done += 1;
        fails = 0;
    }
}

/// One sampled ply for genfens: a uniform pick among the searcher's MultiPV lines within
/// `margin` cp of the best line (the best move alone if no lines were kept).
fn sample_move(s: &mut Searcher, pos: &Position, lim: &Limits, margin: i32, rng: &mut Rng) -> Move {
    s.clear();
    s.hash_hist.clear();
    let (best, _) = s.search(pos, lim);
    // Margin from the best stored line, not the returned score: a node limit can stop a
    // later iteration whose score is above every stored line, leaving none to pick.
    let near: Vec<Move> = match s.lines.first() {
        None => vec![best],
        Some(&(top, _)) => s.lines.iter().filter(|l| l.0 >= top - margin).map(|l| l.1).collect(),
    };
    near[(rng.next() % near.len() as u64) as usize]
}

/// A random Chess960 back rank: bishops on opposite-coloured squares and the
/// king between the two rooks (the Chess960 rules), as piece letters a..h.
fn chess960_rank(rng: &mut Rng) -> [u8; 8] {
    loop {
        let mut r = *b"RNBQKBNR";
        for i in (1..8).rev() {
            r.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        let b: Vec<usize> = (0..8).filter(|&i| r[i] == b'B').collect();
        let rk: Vec<usize> = (0..8).filter(|&i| r[i] == b'R').collect();
        let k = r.iter().position(|&c| c == b'K').unwrap();
        if (b[0] + b[1]) % 2 == 1 && rk[0] < k && k < rk[1] {
            return r;
        }
    }
}

/// Double Fischer random start: independent Chess960 back ranks for each side,
/// all four castling rights.
fn dfrc_start(rng: &mut Rng) -> Position {
    let w = chess960_rank(rng);
    let b = chess960_rank(rng);
    let rooks =
        |r: &[u8; 8]| -> String { (0..8).filter(|&i| r[i] == b'R').map(|i| (b'a' + i as u8) as char).collect() };
    let fen = format!(
        "{}/pppppppp/8/8/8/8/PPPPPPPP/{} w {}{} - 0 1",
        String::from_utf8(b.iter().map(|c| c.to_ascii_lowercase()).collect()).unwrap(),
        String::from_utf8(w.to_vec()).unwrap(),
        rooks(&w).to_uppercase(),
        rooks(&b)
    );
    Position::from_fen(&fen).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sampled plies under tiny node limits (where searches stop mid-iteration most often)
    /// always return a legal move: an empty candidate list used to panic.
    #[test]
    fn sample_move_always_legal() {
        crate::attacks::init();
        crate::nnue::init();
        let mut s = Searcher::new(8, Arc::new(AtomicBool::new(false)));
        s.silent = true;
        s.multi_pv = 8;
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for nodes in [50u64, 200, 1000, 3000] {
            let lim = Limits { soft_ms: None, hard_ms: None, depth: 64, nodes: Some(nodes) };
            let mut pos = Position::from_fen(START_FEN).unwrap();
            for _ in 0..40 {
                let legal = legal_moves(&pos);
                if legal.is_empty() {
                    break;
                }
                let m = sample_move(&mut s, &pos, &lim, 40, &mut rng);
                assert!(legal.contains(&m), "illegal sampled move at {}", pos.to_fen());
                pos.make_move(m);
            }
        }
    }

    /// A node limit that stops the search among lines 2..N keeps the last
    /// complete set of lines rather than the finished part of the new one.
    #[test]
    fn stopped_multipv_keeps_complete_lines() {
        crate::attacks::init();
        crate::nnue::init();
        let mut s = Searcher::new(8, Arc::new(AtomicBool::new(false)));
        s.silent = true;
        s.multi_pv = 4;
        let pos = Position::from_fen(START_FEN).unwrap();
        for nodes in (100u64..3000).step_by(37) {
            s.clear();
            s.hash_hist.clear();
            let lim = Limits { soft_ms: None, hard_ms: None, depth: 64, nodes: Some(nodes) };
            s.search(&pos, &lim);
            assert!(s.lines.is_empty() || s.lines.len() == 4, "{} lines at {} nodes", s.lines.len(), nodes);
        }
    }
}

/// Positions from inside search (`incipit isample <threads> <prefix> <nodes> <seconds> <per_million> [seed]`).
/// Self-play games as in `run` (8-9 random plies, `nodes` per move); each
/// fresh evaluation below the root of a game search is sampled with
/// probability per_million / 10^6. Each sample is then searched on its own
/// (a second searcher, cleared per game, `nodes` per search) and kept if the
/// best move is quiet and the score not a mate: one line per position in
/// `{prefix}_{thread}.txt`: FEN, white-relative score, best move (UCI), the
/// game search's static eval (side to move) and the sample's ply in that
/// search, tab-separated. No game results: labels get a WDL later.
pub fn isample(threads: usize, prefix: &str, nodes: u64, seconds: u64, per_million: u64, seed: u64) {
    let kept = Arc::new(AtomicU64::new(0));
    let sampled = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let mut hs = Vec::new();
    for t in 0..threads {
        let prefix = prefix.to_string();
        let (kept, sampled) = (kept.clone(), sampled.clone());
        hs.push(std::thread::spawn(move || {
            let base = if seed != 0 {
                seed
            } else {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64
            };
            let mut rng = Rng(mix(base ^ (t as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15)) | 1);
            let path = format!("{}_{}.txt", prefix, t);
            let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap_or_else(|e| {
                eprintln!("{}: {}", path, e);
                std::process::exit(1)
            });
            let mut f = std::io::BufWriter::new(file);
            let mut s = Searcher::new(8, Arc::new(AtomicBool::new(false)));
            s.silent = true;
            let mut sc = Searcher::new(8, Arc::new(AtomicBool::new(false)));
            sc.silent = true;
            let thresh = ((per_million as u128 * (1u128 << 64)) / 1_000_000).min(u64::MAX as u128) as u64;
            s.sampler = Some(Box::new(crate::search::Sampler { state: rng.next(), thresh, out: Vec::new() }));
            let lim = Limits { soft_ms: None, hard_ms: None, depth: 64, nodes: Some(nodes) };
            let mut games = 0u64;
            while start.elapsed().as_secs() < seconds {
                let mut pos = Position::from_fen(START_FEN).unwrap();
                let mut hist: Vec<u64> = Vec::new();
                let nrand = 8 + (rng.next() % 2) as usize;
                let mut ok = true;
                for _ in 0..nrand {
                    let mv = legal_moves(&pos);
                    if mv.is_empty() {
                        ok = false;
                        break;
                    }
                    let m = mv[(rng.next() % mv.len() as u64) as usize];
                    hist.push(pos.hash);
                    pos.make_move(m);
                }
                if !ok || legal_moves(&pos).is_empty() {
                    continue;
                }
                s.clear();
                sc.clear();
                s.hash_hist = hist.clone();
                let (_, v) = s.search(&pos, &lim);
                if v.abs() > 500 {
                    continue;
                }
                s.sampler.as_mut().unwrap().out.clear();
                let mut win_cnt = 0i32;
                let mut draw_cnt = 0;
                let mut ply = 0;
                loop {
                    if legal_moves(&pos).is_empty() || pos.halfmove >= 100 || insufficient(&pos) {
                        break;
                    }
                    let n = hist.len();
                    let mut reps = 0;
                    let mut k = 2;
                    while k <= (pos.halfmove as usize).min(n) {
                        if hist[n - k] == pos.hash {
                            reps += 1;
                        }
                        k += 2;
                    }
                    if reps >= 2 {
                        break;
                    }
                    s.hash_hist = hist.clone();
                    let (m, v) = s.search(&pos, &lim);
                    if m == NO_MOVE {
                        break;
                    }
                    let ws = if pos.stm == WHITE { v } else { -v };
                    if ws >= 2000 {
                        win_cnt = win_cnt.max(0) + 1;
                    } else if ws <= -2000 {
                        win_cnt = win_cnt.min(0) - 1;
                    } else {
                        win_cnt = 0;
                    }
                    if win_cnt.abs() >= 4 {
                        break;
                    }
                    if ply >= 80 && v.abs() <= 8 {
                        draw_cnt += 1;
                    } else {
                        draw_cnt = 0;
                    }
                    if draw_cnt >= 10 || ply >= 400 {
                        break;
                    }
                    let samples = std::mem::take(&mut s.sampler.as_mut().unwrap().out);
                    sampled.fetch_add(samples.len() as u64, Ordering::Relaxed);
                    for (p, e, sply) in samples {
                        if p.checkers != 0 || legal_moves(&p).is_empty() {
                            continue;
                        }
                        sc.hash_hist.clear();
                        let (bm, bv) = sc.search(&p, &lim);
                        if bm == NO_MOVE || is_noisy(bm) || bv.abs() >= MATE_BOUND {
                            continue;
                        }
                        let w = if p.stm == WHITE { bv } else { -bv };
                        writeln!(f, "{}\t{}\t{}\t{}\t{}", p.to_fen(), w.clamp(-32000, 32000), p.move_uci(bm), e, sply)
                            .unwrap();
                        kept.fetch_add(1, Ordering::Relaxed);
                    }
                    hist.push(pos.hash);
                    pos.make_move(m);
                    ply += 1;
                }
                games += 1;
                if games % 20 == 0 {
                    let _ = f.flush();
                }
                if t == 0 && rng.next() % 20 == 0 {
                    let el = start.elapsed().as_secs_f64();
                    let k = kept.load(Ordering::Relaxed);
                    println!(
                        "sampled {} kept {} ({:.0} kept/s) elapsed {:.0}s",
                        sampled.load(Ordering::Relaxed),
                        k,
                        k as f64 / el,
                        el
                    );
                }
            }
            f.flush().unwrap();
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    println!("done sampled {} kept {}", sampled.load(Ordering::Relaxed), kept.load(Ordering::Relaxed));
}
