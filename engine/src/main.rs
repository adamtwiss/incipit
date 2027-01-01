mod attacks;
mod datagen;
mod epd;
mod eval;
mod netshm;
mod nnue;
mod params;
mod pawnpairs;
mod position;
mod san;
mod search;
mod smp;
mod tb;
mod threats;
mod tt;
mod uci;
use position::*;
use search::*;
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;

const NAME: &str = concat!("Incipit ", env!("INCIPIT_VERSION"));
const AUTHOR: &str = "Adam Twiss";

// Bench positions: 50 positions sampled from Incipit's own self-play (clean
// generation c4, OB datagen #3780) with `datatools fens 50 20260930`, spread
// over game phases and search-stressing kinds.
const BENCH_FENS: [&str; 50] = [
    // opening (26-32 pieces)
    "r2qk2r/1b2npbp/ppnpp1p1/2p5/2P5/3P1NP1/PPN1PPBP/1RBQ1RK1 b kq - 3 11",
    "rnbqk2r/p1p2p2/4p2b/NP1n3p/1P1P2p1/1Q2PP2/3B2PP/3RKBNR b Kkq - 5 13",
    "r3k2r/ppqn1bpp/2p2n2/3pb3/3P2P1/7P/PPP3K1/RNB1QB1R w kq - 1 16",
    "r2qkbnr/pp2pppp/2b1n3/2p5/2P5/4P1PP/P2P1PBR/RNBQK1N1 b Qkq - 2 10",
    "r1bqkb1r/p4npp/n1p2p2/3p4/4p3/1PP2NP1/P1NPPPBP/R1BQK2R w KQkq - 0 10",
    "r2q1bnr/3k1p1p/8/p2pp1p1/Np6/5P1P/PPPP3P/R1BQK2R w KQ - 0 12",
    "2kr3r/1bp1n1q1/pp1p1p1p/3P1pp1/2P2P2/1PN1P3/P3BP1P/R2QK1R1 w - - 0 18",
    "r2nkbr1/pppbqp2/3p1p2/3P4/1P2P2p/2P1B1p1/P2NBPPP/2RQ1RK1 b q - 1 15",
    // middlegame (16-25)
    "r4rk1/3Bq3/4p2b/p1pp1p2/Pp1P2pP/4P3/P1PQN3/2R1K2R b - - 0 21",
    "2r2k1r/pp1q1ppp/2n1pn2/8/Q7/2N2N2/P2PPP1P/1R3RK1 b - - 1 18",
    "4rr2/1bp3k1/1p1p2p1/pP2np1p/P3P3/2NP4/2P3PP/3BRRK1 b - - 1 29",
    "6r1/1pp1k2p/3bbp1P/4p3/3pP3/P2B4/1P1B1P2/2K3R1 w - - 6 27",
    "6kb/2rp3p/p3p1p1/n1N5/4NP2/4P1P1/3P2KP/1R6 w - - 0 38",
    "2kr3r/p1p2p2/1p4pp/3b4/P4P1q/4Q1R1/1P4PP/1B3RK1 w - - 0 22",
    "6r1/1pk5/4b1p1/1BPpPp1p/3K1P1P/5P2/8/6R1 w - - 2 48",
    "1rbr4/pp4k1/2p2p2/4b1p1/N7/P4BPp/1PP1R2P/4R2K b - - 9 27",
    "3r3r/p1pqnkp1/b4p2/3P4/PbN1B3/4B1Pp/1PQ2P1P/1R4KR b - - 8 21",
    "4r1k1/pBB2pp1/8/2b4p/6b1/2PK4/PP2r1PP/R6R w - - 3 20",
    "rb4R1/8/1pk2p2/1Np4n/2P4P/p4P2/P3NK2/8 w - - 0 32",
    "r3kr2/1ppbqp1n/p3P3/7p/5P2/PP3Q1P/1B2N1P1/2KR3R b q - 0 25",
    // endgame (8-15)
    "8/1k6/1P4p1/3K1bPp/5P1P/8/8/6B1 b - - 48 98",
    "8/2p2r2/p1pp3P/8/Pk1P4/4KR2/1B6/1b6 b - - 1 44",
    "8/5p1p/3k4/p6R/P4K2/8/6r1/8 b - - 1 46",
    "8/6k1/R7/p2r1BKp/8/6p1/8/8 w - - 0 54",
    "8/3k4/2Np4/2n1b3/2P5/8/2K3B1/8 w - - 27 79",
    "2R5/5b2/5k2/r1p1p3/1p2P3/1P1P4/1KP3N1/8 w - - 0 45",
    "5k2/3R4/4pp2/4p1p1/6P1/4PK1P/3P4/1r6 w - - 0 42",
    "4k3/p7/5p2/4p1rP/4P2K/1Pr3P1/P3R1R1/8 b - - 2 29",
    "8/1R6/6pk/5p1p/2r4P/6PK/8/8 w - - 18 85",
    "8/1kr1rp2/1p3R2/p7/P7/1P6/1KP2R2/8 w - - 8 45",
    // late endgame (3-7)
    "8/8/3B4/3b4/p7/P3K1pk/8/8 w - - 82 103",
    "8/Br6/8/8/4k3/6K1/8/8 w - - 54 113",
    "8/8/4p3/4k3/1R2P3/4P3/5K2/3r4 w - - 12 132",
    "8/8/8/3k4/3p3R/2r5/3K4/8 w - - 14 65",
    "5k2/7R/r7/6PK/8/8/8/8 b - - 10 106",
    "8/6k1/1R6/4K1p1/8/8/5r2/8 w - - 2 65",
    // tactical (5+ legal captures)
    "r3k2r/3pbppp/2b1pn2/1N1n4/4PP2/P1N5/2BB2PP/R3K2R b KQk - 2 19",
    "1k1r4/1bp5/pp3q1p/P4p2/1QPrnN1P/1P1NRpP1/5P1K/5R2 b - - 2 31",
    "2b2r1k/rp1nq1pp/p1p5/3p1p2/1PPP1Nn1/P2BP3/3N1P1P/R2QK1R1 w Q - 2 16",
    "r6r/1kp1qpb1/1pn3p1/1p1pp3/1P1P4/P1PNPPB1/1K3QPP/2R2R2 b - - 0 26",
    "r3q2r/1pp3p1/p1np2k1/P3PRBp/1P5P/2P5/3N2P1/R2Q2K1 b - - 0 20",
    "r4rk1/p5b1/4p1q1/R2p4/3P1nQ1/4N2P/1P1B1PP1/5R1K w - - 1 28",
    // closed (3+ blocked pawn pairs)
    "4b1k1/p1r1r1p1/1p3p1p/P2p1P1P/3PpP2/2P1P3/R3K3/3N3R b - - 0 36",
    "5n2/4kpb1/4p1p1/2Pp2P1/1BrP1PBp/3K3P/4N3/3R4 b - - 0 58",
    "r6r/1bqpb1k1/4p1p1/pp2PpNp/PPpP1PnP/2P2B2/R2BQ1P1/4R1K1 w - - 0 23",
    "1k6/6R1/p2p2p1/P2Pp1P1/1pP1r2P/1P6/6K1/8 b - - 0 53",
    "r2q1rk1/1p2b1p1/4bn1p/2p2p2/PpP1pP2/1P2P1P1/1BQ1BN1P/R4RK1 b - - 1 19",
    // pawn endgame
    "8/p2k4/P7/2pPPppp/2P4P/6K1/8/8 b - - 0 40",
    "8/8/8/8/7p/5k1p/8/7K w - - 6 65",
    "8/8/p3k3/1p2p1P1/4K3/P3P3/8/8 b - - 0 63",
];

fn bench(depth: i32) {
    let mut s = Searcher::new(16, Arc::new(AtomicBool::new(false)));
    s.silent = true;
    let t = Instant::now();
    let mut nodes = 0;
    for f in BENCH_FENS.iter() {
        let pos = Position::from_fen(f).unwrap();
        s.clear();
        s.hash_hist.clear();
        let lim = Limits { soft_ms: None, hard_ms: None, depth, nodes: None };
        let (m, sc) = s.search(&pos, &lim);
        println!("{} -> {} {}", f, pos.move_uci(m), sc);
        nodes += s.nodes;
    }
    let el = t.elapsed().as_secs_f64();
    print!("\n=== Search stats (all bench positions, depth {}) ===\n{}", depth, s.stats.report(nodes));
    println!("slider indexing: {}, nnue kernels: {}", crate::attacks::slider_indexing(), nnue::kernel_isa());
    // Keep this line last: OpenBench reads "<N> nodes <M> nps".
    println!("{} nodes {} nps", nodes, (nodes as f64 / el) as u64);
}

/// Threads option maximum: a round number above today's core counts.
const MAX_THREADS: usize = 256;

struct Uci {
    pos: Position,
    hist: Vec<u64>,
    searcher: Searcher,
    /// Lazy SMP helper threads (Threads - 1).
    pool: smp::Pool,
    overhead: i64,
    /// MoveReserve: in sudden death (increment below the move overhead),
    /// budget as if this many further moves each cost the overhead, so very
    /// long games don't run the clock down to where network lag flags us.
    /// 0 (default) = off; set it where moves really cost the overhead (online
    /// play), not in lag-free matches.
    reserve_moves: i64,
    /// Measured lag: the clock we lose per move beyond our own thinking
    /// time (network and GUI), an average over recent moves, in ms.
    lag_ms: f64,
    /// The previous move's clock, increment, own time and game length, to
    /// measure the next move's lag from.
    lag_prev: Option<(i64, i64, u64, usize)>,
    /// Hash of the last `position` command's base (startpos or the FEN,
    /// before its moves): a different base without ucinewgame, unless the
    /// position continues the last one (see `continues_game`), means an
    /// unrelated position (test suites, analysis), handled as a new game:
    /// TT and histories are cleared. None after ucinewgame.
    base: Option<u64>,
}

/// Whether a `position` command with a new base continues the game the
/// engine last saw (`prev`): the same position again, a move list passing
/// through it, or a position one or two moves on from it (a GUI that sends
/// the current position as a FEN each turn). Anything else is a new game.
fn continues_game(prev: &Position, pos: &Position, hist: &[u64]) -> bool {
    if pos.hash == prev.hash || hist.contains(&prev.hash) {
        return true;
    }
    let mut list = MoveList::new();
    prev.gen_moves(&mut list, false);
    for i in 0..list.len() {
        let mut c = *prev;
        if !c.make_move(list[i]) {
            continue;
        }
        if c.hash == pos.hash {
            return true;
        }
        let mut replies = MoveList::new();
        c.gen_moves(&mut replies, false);
        for k in 0..replies.len() {
            let mut d = c;
            if d.make_move(replies[k]) && d.hash == pos.hash {
                return true;
            }
        }
    }
    false
}

impl Uci {
    fn set_position(&mut self, toks: &[&str]) {
        // Index of the first token after "startpos" / "fen".
        let mut i = 2;
        let mut pos;
        if toks.get(1) == Some(&"startpos") {
            pos = Position::from_fen(START_FEN).unwrap();
        } else if toks.get(1) == Some(&"fen") {
            let mut fen = String::new();
            while i < toks.len() && toks[i] != "moves" {
                fen.push_str(toks[i]);
                fen.push(' ');
                i += 1;
            }
            match Position::from_fen(&fen) {
                Some(p) => pos = p,
                None => {
                    println!("info string invalid fen ignored: {}", fen.trim());
                    return;
                }
            }
        } else {
            return;
        }
        let base = pos.hash;
        let mut hist = Vec::new();
        if toks.get(i) == Some(&"moves") {
            for mstr in &toks[i + 1..] {
                match pos.parse_move(mstr) {
                    Some(m) => {
                        hist.push(pos.hash);
                        pos.make_move(m);
                    }
                    None => {
                        // Say so: silently stopping here leaves the engine on a
                        // different position from the GUI's.
                        println!("info string illegal move {}: the moves from it on are ignored", mstr);
                        break;
                    }
                }
            }
        }
        if self.base.is_some_and(|b| b != base) && !continues_game(&self.pos, &pos, &hist) {
            self.searcher.clear();
            self.pool.each(|s| s.clear());
        }
        self.base = Some(base);
        self.hist = hist;
        self.pos = pos;
    }

    fn go(&mut self, toks: &[&str]) {
        let mut wtime = None;
        let mut btime = None;
        let mut winc = 0i64;
        let mut binc = 0i64;
        let mut mtg = 0i64;
        let mut movetime = None;
        let mut depth = MAX_PLY as i32;
        let mut nodes = None;
        let mut mate: Option<u32> = None;
        let mut ponder = false;
        let mut infinite = false;
        let mut search_moves = Vec::new();
        // A clock keyword whose value doesn't parse: move at once rather than
        // search without a limit.
        let mut bad_clock = false;
        // An increment or movestogo without any clock or other limit: likewise.
        let mut clock_part = false;
        let mut i = 1;
        while i < toks.len() {
            // Integers, or decimals (truncated) from GUIs that send them.
            let v =
                toks.get(i + 1).and_then(|s| s.parse::<i64>().ok().or_else(|| s.parse::<f64>().ok().map(|f| f as i64)));
            if v.is_none() && matches!(toks[i], "wtime" | "btime" | "movetime") {
                bad_clock = true;
            }
            clock_part |= matches!(toks[i], "winc" | "binc" | "movestogo");
            match toks[i] {
                // searchmoves <move> ...: every following token that is a
                // legal move here (it ends at the next keyword).
                "searchmoves" => {
                    i += 1;
                    while let Some(m) = toks.get(i).and_then(|t| self.pos.parse_move(t)) {
                        search_moves.push(m);
                        i += 1;
                    }
                    continue;
                }
                "wtime" => wtime = v,
                "btime" => btime = v,
                "winc" => winc = v.unwrap_or(0),
                "binc" => binc = v.unwrap_or(0),
                "movestogo" => mtg = v.unwrap_or(0),
                "movetime" => movetime = v,
                "depth" => depth = v.unwrap_or(depth as i64).clamp(1, MAX_PLY as i64 - 4) as i32,
                "nodes" => nodes = v.map(|x| x.max(1) as u64),
                "mate" => mate = v.filter(|&n| n > 0).map(|n| n.min(MAX_PLY as i64 / 2) as u32),
                "ponder" | "infinite" => {
                    ponder |= toks[i] == "ponder";
                    infinite |= toks[i] == "infinite";
                    i += 1;
                    continue;
                }
                _ => {
                    i += 1;
                    continue;
                }
            }
            i += 2;
        }
        let (time, inc) = if self.pos.stm == WHITE { (wtime, winc) } else { (btime, binc) };
        // Lag: what the clock lost since our last move, beyond that move's own
        // time. Only between consecutive moves of one game; a jump over 1 s is
        // a clock change (or a takeback), not lag.
        if let (Some(t), Some((pt, pinc, pown, plen))) = (time, self.lag_prev.take()) {
            let lag = pt.saturating_add(pinc).saturating_sub(pown as i64).saturating_sub(t);
            if self.hist.len() == plen + 2 && (0..=1000).contains(&lag) {
                self.lag_ms += (lag as f64 - self.lag_ms) / 8.0;
            }
        }
        let limited = depth != MAX_PLY as i32 || nodes.is_some() || mate.is_some() || infinite || ponder;
        bad_clock |= clock_part && !limited;
        // Our clock missing (or unparsable) but the other side's given: use
        // theirs rather than searching without a limit.
        let time = time.or(wtime).or(btime).or(if bad_clock && movetime.is_none() { Some(0) } else { None });
        let mut lim = Limits { soft_ms: None, hard_ms: None, depth, nodes };
        let mut base_soft = 0u64;
        let t0 = search::now_ms();
        if let Some(mt) = movetime {
            lim.hard_ms = Some(mt.saturating_sub(self.overhead).max(1) as u64);
        } else if let Some(t) = time {
            // Saturating arithmetic: absurd clock values must not wrap.
            let left = t.saturating_sub(self.overhead).max(1);
            // MoveReserve is for sudden death only (no movestogo).
            // Plus TmLagMoves moves at the measured lag: with a lag of L per
            // move, a clock below L x moves left flags however fast we move
            // (long lichess endgames at 1+0 to 10+0 flagged this way). The
            // longer the game already is, the longer it may still run, so the
            // reserve also grows by one move per move played: a fixed 40 still
            // flagged drawn 1+0 endgames at move ~130 (0.2 s lag per move).
            let played = (self.hist.len() / 2) as f64;
            let reserve = self
                .overhead
                .saturating_mul(self.reserve_moves)
                .max((self.lag_ms * (params::tp(params::P::TmLagMoves) as f64 + played)) as i64);
            let left = if mtg == 0 && inc < self.overhead { left.saturating_sub(reserve).max(1) } else { left };
            let soft = if mtg > 0 {
                (left / mtg.saturating_add(1).min(40)).saturating_add(inc.saturating_mul(3) / 4)
            } else {
                (left / params::tp(params::P::TmSoftDiv) as i64)
                    .saturating_add(inc.saturating_mul(params::tp(params::P::TmIncPct) as i64) / 100)
            };
            base_soft = soft.max(1) as u64;
            let soft = (soft as f64 * self.searcher.pt.feed_scale()) as i64;
            // Hard cap: 2/5 of what's left, except just before a time control,
            // when the clock refills after the move: at movestogo 1 this move
            // may use 4/5 of it (the rest covers the overhead and the time
            // check's lag), falling linearly to 2/5 at movestogo 4. Otherwise
            // the soft target (left / 2 at movestogo 1) exceeded the cap, and
            // the last move before the control was always cut mid-iteration.
            let hard_num = if (1..=3).contains(&mtg) { 12 - 2 * (mtg - 1) } else { 6 };
            let hard = (left.saturating_mul(hard_num) / 15)
                .min(soft.saturating_mul(params::tp(params::P::TmHardMul) as i64))
                .max(1);
            let soft = soft.min(hard).max(1);
            lim.soft_ms = Some(soft as u64);
            lim.hard_ms = Some(hard as u64);
        }
        self.searcher.hash_hist.clear();
        self.searcher.hash_hist.extend_from_slice(&self.hist);
        self.searcher.pt.pondering = ponder;
        self.searcher.pt.ponder_seen |= ponder;
        self.searcher.search_moves = search_moves;
        self.searcher.mate_moves = mate;
        self.pool.start(&self.pos, &self.hist, &self.searcher);
        let (m, _) = self.searcher.search(&self.pos, &lim);
        // Whether the search saw the hit at its last check, not a fresh read:
        // a hit landing in between would otherwise get no repeated line.
        let hit_at_return = self.searcher.pt.hit_seen;
        self.pool.finish();
        // UCI: no bestmove while pondering, until ponderhit or stop, nor in
        // an infinite search (which can end early: max depth, a mate, a
        // tablebase root), until stop.
        while ((ponder && self.searcher.pt.hit.load(Ordering::SeqCst) == 0) || infinite)
            && !self.searcher.stop_flag.load(Ordering::SeqCst)
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // A ponder search that finished before the hit: its last info line
        // went out while pondering, and GUIs attribute this move only to
        // output after the hit, so repeat it now (the search itself does this
        // when the hit comes first).
        if ponder
            && !hit_at_return
            && self.searcher.pt.hit.load(Ordering::SeqCst) != 0
            && !self.searcher.stop_flag.load(Ordering::SeqCst)
            && !self.searcher.silent
            && self.searcher.pt.last_info.0 > 0
        {
            self.searcher.print_last_info();
        }
        self.searcher.pt.pondering = false;
        // Budget feedback: our own clock time for this move (from the hit when
        // pondering; a ponder miss isn't counted).
        let hit = self.searcher.pt.hit.load(Ordering::SeqCst);
        let own = if !ponder {
            Some(search::now_ms() - t0)
        } else if hit > 0 {
            Some(search::now_ms().saturating_sub(hit - 1))
        } else {
            None
        };
        if let Some(own) = own {
            self.searcher.pt.record_spend(own, base_soft);
        }
        self.lag_prev = match (time, own) {
            (Some(t), Some(own)) if movetime.is_none() => Some((t, inc, own, self.hist.len())),
            _ => None,
        };
        let pm = self.searcher.ponder_move(m);
        let mut after = self.pos;
        let ok = pm != 0 && after.make_move(m) && after.is_pseudo_legal(pm) && {
            let mut q = after;
            q.make_move(pm)
        };
        if ok {
            println!("bestmove {} ponder {}", self.pos.move_uci(m), after.move_uci(pm));
        } else {
            println!("bestmove {}", self.pos.move_uci(m));
        }
    }
}

fn main() {
    attacks::init();
    nnue::init();
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 {
        // OpenBench runs `./incipit "genfens N seed S book B EXTRA" quit`.
        let toks: Vec<&str> = args[1].split_whitespace().collect();
        if toks.first() == Some(&"genfens") {
            datagen::genfens(&toks);
            return;
        }
        match args[1].as_str() {
            "tune-spec" => {
                params::print_spec();
                return;
            }
            "epd" if args.len() >= 3 => {
                // epd <file> [nodes N | movetime MS | depth D] [hash MB] [threads T] [perft D] [verbose] [Param=value ...]
                let mut limit = epd::Limit::Nodes(1_000_000);
                let (mut hash, mut threads, mut perft_max, mut verbose) = (64, 1, 5, false);
                let mut i = 3;
                while i < args.len() {
                    // Param=value, as for bench (tune builds only): e.g. UseSeeNoisy=0.
                    if let Some((k, v)) = args[i].split_once('=') {
                        if !cfg!(feature = "tune") {
                            eprintln!("{}: search parameters are constants in this build; build with --features tune (make TUNE=1)", args[i]);
                            std::process::exit(1);
                        }
                        if !v.parse().is_ok_and(|v| params::set(k, v)) {
                            eprintln!("unknown parameter {}", args[i]);
                            std::process::exit(1);
                        }
                        i += 1;
                        continue;
                    }
                    let val = args.get(i + 1).and_then(|v| v.parse::<u64>().ok());
                    match (args[i].as_str(), val) {
                        ("nodes", Some(v)) => limit = epd::Limit::Nodes(v),
                        ("movetime", Some(v)) => limit = epd::Limit::Ms(v),
                        ("depth", Some(v)) => limit = epd::Limit::Depth(v as i32),
                        ("hash", Some(v)) => hash = v as usize,
                        ("threads", Some(v)) => threads = (v as usize).clamp(1, MAX_THREADS),
                        ("perft", Some(v)) => perft_max = v as u32,
                        ("verbose", _) => {
                            verbose = true;
                            i += 1;
                            continue;
                        }
                        _ => {
                            eprintln!(
                                "usage: incipit epd <file> [nodes N | movetime MS | depth D] [hash MB] [threads T] [perft D] [verbose] [Param=value ...]"
                            );
                            std::process::exit(2);
                        }
                    }
                    i += 2;
                }
                let sum = epd::run(&args[2], limit, hash, threads, perft_max, verbose);
                std::process::exit(if sum.perft_bad > 0 { 1 } else { 0 });
            }
            "datagen" => {
                // datagen <threads> <prefix> <nodes> <seconds> [seed]
                let num = |i: usize| args.get(i).and_then(|s| s.parse::<u64>().ok());
                let (Some(threads), Some(prefix), Some(nodes), Some(seconds)) = (num(2), args.get(3), num(4), num(5))
                else {
                    eprintln!("usage: incipit datagen <threads> <prefix> <nodes> <seconds> [seed]");
                    std::process::exit(2);
                };
                datagen::run(threads as usize, prefix, nodes, seconds, num(6).unwrap_or(0));
                return;
            }
            "isample" => {
                // isample <threads> <prefix> <nodes> <seconds> <per_million> [seed]
                let num = |i: usize| args.get(i).and_then(|s| s.parse::<u64>().ok());
                let (Some(threads), Some(prefix), Some(nodes), Some(seconds), Some(pm)) =
                    (num(2), args.get(3), num(4), num(5), num(6))
                else {
                    eprintln!("usage: incipit isample <threads> <prefix> <nodes> <seconds> <per_million> [seed]");
                    std::process::exit(2);
                };
                datagen::isample(threads as usize, prefix, nodes, seconds, pm, num(7).unwrap_or(0));
                return;
            }
            "statevals" => {
                // Appends the static eval (side to move, as `isample` writes it) and a ply of 0
                // to each tab-separated line of stdin that starts with a FEN.
                use std::io::{BufRead, Write};
                let out = std::io::stdout();
                let mut w = std::io::BufWriter::with_capacity(1 << 20, out.lock());
                let (mut acc, mut scr) = (nnue::Acc::new(), nnue::Scratch::new());
                for line in std::io::stdin().lock().lines() {
                    let line = line.expect("read stdin");
                    let fen = line.split('\t').next().unwrap();
                    let pos = position::Position::from_fen(fen).unwrap_or_else(|| panic!("bad FEN {}", fen));
                    acc.refresh(&pos);
                    writeln!(w, "{}\t{}\t0", line, nnue::evaluate(&acc, &pos, &mut scr)).expect("write stdout");
                }
                w.flush().expect("write stdout");
                return;
            }
            "l1perm" if args.len() >= 5 => {
                if let Err(e) = nnue::l1perm(&args[2], &args[3], &args[4]) {
                    eprintln!("error: {}", e);
                    std::process::exit(1);
                }
                return;
            }
            "l1stats" if args.len() >= 4 => {
                if let Err(e) = nnue::l1stats(&args[2], &args[3]) {
                    eprintln!("error: {}", e);
                    std::process::exit(1);
                }
                return;
            }
            "pawnpairs-fixture" if args.len() >= 3 => {
                // Developer tool: fixture lines (fen | white features | black
                // features) for each FEN in the file, for the trainer and engine tests.
                // An optional second argument picks the pair window (default 0).
                let w: usize = args.get(3).and_then(|x| x.parse().ok()).unwrap_or(0).min(pawnpairs::WINDOWS - 1);
                let text = std::fs::read_to_string(&args[2]).unwrap_or_else(|e| {
                    eprintln!("{}: {}", args[2], e);
                    std::process::exit(2);
                });
                for fen in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    match Position::from_fen(fen) {
                        Some(p) => println!("{}", pawnpairs::fixture_line(w, &p)),
                        None => eprintln!("skipped invalid FEN: {}", fen),
                    }
                }
                return;
            }
            "threats-fixture" if args.len() >= 3 => {
                // Developer tool: threat fixture lines (fen | white features |
                // black features) for each FEN in the file, variant 0.
                let text = std::fs::read_to_string(&args[2]).unwrap_or_else(|e| {
                    eprintln!("{}: {}", args[2], e);
                    std::process::exit(2);
                });
                for fen in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    match Position::from_fen(fen) {
                        Some(p) => println!("{}", threats::fixture_line(0, &p)),
                        None => eprintln!("skipped invalid FEN: {}", fen),
                    }
                }
                return;
            }
            "l1check" => {
                println!("l1check mismatches {}", nnue::l1check(200));
                return;
            }
            "nnuecheck" => {
                let mut seed = 12345u64;
                let mut bad = 0;
                let mut cache = nnue::RefreshCache::new();
                for _g in 0..200 {
                    let mut pos = Position::from_fen(START_FEN).unwrap();
                    let mut acc = nnue::Acc::new();
                    acc.refresh(&pos);
                    for _ in 0..200 {
                        let mut list = MoveList::new();
                        pos.gen_moves(&mut list, false);
                        let mut legal = vec![];
                        for i in 0..list.len() {
                            let mut c = pos;
                            if c.make_move(list[i]) {
                                legal.push(list[i]);
                            }
                        }
                        if legal.is_empty() {
                            break;
                        }
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let m = legal[(seed % legal.len() as u64) as usize];
                        let mut child = pos;
                        child.make_move(m);
                        let mut a2 = nnue::Acc::new();
                        a2.update_from(&acc, &pos, &child, m, &mut cache);
                        let mut a3 = nnue::Acc::new();
                        a3.refresh(&child);
                        if a2.v != a3.v {
                            bad += 1;
                            println!("mismatch {} {}", pos.to_fen(), move_str(m));
                        }
                        pos = child;
                        acc = a3;
                    }
                }
                println!("bad {}", bad);
                println!(
                    "startpos eval {}",
                    nnue::evaluate(
                        &{
                            let mut a = nnue::Acc::new();
                            a.refresh(&Position::from_fen(START_FEN).unwrap());
                            a
                        },
                        &Position::from_fen(START_FEN).unwrap(),
                        &mut nnue::Scratch::new()
                    )
                );
                return;
            }
            "bench" => {
                // `bench [depth] [Param=value ...]`, e.g. `bench 13 UseProbcut=0` for ablations.
                let mut depth = 13;
                for a in &args[2..] {
                    if let Some((k, v)) = a.split_once('=') {
                        if !cfg!(feature = "tune") {
                            eprintln!("{a}: search parameters are constants in this build; build with --features tune (make TUNE=1)");
                            std::process::exit(1);
                        }
                        if !v.parse().is_ok_and(|v| params::set(k, v)) {
                            eprintln!("unknown parameter {a}");
                            std::process::exit(1);
                        }
                    } else if let Ok(d) = a.parse::<i32>() {
                        if d < 1 {
                            eprintln!("bench: depth must be at least 1");
                            std::process::exit(1);
                        }
                        depth = d;
                    } else {
                        // A parameter without a value would otherwise be skipped
                        // silently and the run would measure the baseline.
                        eprintln!("bench: unexpected argument {a}; usage: bench [depth] [Param=value ...]");
                        std::process::exit(1);
                    }
                }
                bench(depth);
                return;
            }
            // Known commands without enough arguments: a usage line, not UCI mode.
            "epd" | "l1perm" | "l1stats" => {
                eprintln!(
                    "usage: {}",
                    match args[1].as_str() {
                        "epd" => "incipit epd <file> [nodes N | movetime MS | depth D] [hash MB] [threads T] [perft D] [verbose] [Param=value ...]",
                        "l1perm" => "incipit l1perm <net.nnue> <fens.txt> <perm out>",
                        _ => "incipit l1stats <net.nnue> <fens.txt>",
                    }
                );
                std::process::exit(2);
            }
            _ => {}
        }
    }

    let stop = Arc::new(AtomicBool::new(false));
    let searching = Arc::new(AtomicBool::new(false));
    // Set by the main thread while it runs a go, so every command queued
    // before that go has been handled.
    let started = Arc::new(AtomicBool::new(false));
    let ponder_hit = Arc::new(AtomicU64::new(0));
    let (tx, rx) = mpsc::channel::<String>();
    {
        let stop = stop.clone();
        let ponder_hit = ponder_hit.clone();
        let searching = searching.clone();
        let started = started.clone();
        std::thread::spawn(move || {
            let stdin = std::io::stdin();
            let mut raw = Vec::new();
            loop {
                raw.clear();
                // Bytes, not a String: a path in a legacy code page isn't
                // UTF-8, and reading it as such fails like the end of input.
                match stdin.lock().read_until(b'\n', &mut raw) {
                    Ok(0) | Err(_) => {
                        stop.store(true, Ordering::SeqCst);
                        let _ = tx.send("quit".to_string());
                        break;
                    }
                    _ => {}
                }
                let cmd = String::from_utf8_lossy(&raw).trim().to_string();
                let first = cmd.split_whitespace().next().unwrap_or("");
                match first {
                    "stop" => stop.store(true, Ordering::SeqCst),
                    "quit" => {
                        stop.store(true, Ordering::SeqCst);
                        let _ = tx.send(cmd);
                        break;
                    }
                    "isready" if searching.load(Ordering::SeqCst) => {
                        // Answer here only once the search has started: before
                        // that, commands ahead of this one (uci, setoption...)
                        // may still be queued, and readyok must follow their
                        // replies. If the search ends first, queue it instead.
                        while searching.load(Ordering::SeqCst) && !started.load(Ordering::SeqCst) {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        if started.load(Ordering::SeqCst) {
                            println!("readyok");
                        } else {
                            let _ = tx.send(cmd);
                        }
                    }
                    "go" => {
                        // The previous search may still be running (e.g. a
                        // stop it hasn't seen yet, then this go): resetting the
                        // flags now would lose that stop, so wait for its
                        // bestmove first. A go during a search that wasn't
                        // stopped (out of protocol, e.g. during go infinite)
                        // stops it, so this reader never waits forever.
                        if searching.load(Ordering::SeqCst) {
                            stop.store(true, Ordering::SeqCst);
                        }
                        while searching.load(Ordering::SeqCst) {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        stop.store(false, Ordering::SeqCst);
                        ponder_hit.store(0, Ordering::SeqCst);
                        searching.store(true, Ordering::SeqCst);
                        let _ = tx.send(cmd);
                    }
                    "ponderhit" => ponder_hit.store(search::now_ms() + 1, Ordering::SeqCst),
                    _ => {
                        let _ = tx.send(cmd);
                    }
                }
            }
        });
    }

    let mut uci = Uci {
        pos: Position::from_fen(START_FEN).unwrap(),
        hist: Vec::new(),
        searcher: Searcher::new(64, stop.clone()),
        pool: smp::Pool::new(0),
        overhead: 20,
        reserve_moves: 0,
        lag_ms: 0.0,
        lag_prev: None,
        base: None,
    };
    uci.searcher.pt.hit = ponder_hit;
    let mut hash_mb = 64usize;
    while let Ok(cmd) = rx.recv() {
        let toks: Vec<&str> = cmd.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        match toks[0] {
            "uci" => {
                println!("id name {}", NAME);
                println!("id author {}", AUTHOR);
                println!("option name Hash type spin default 64 min 1 max 65536");
                println!("option name Threads type spin default 1 min 1 max {}", MAX_THREADS);
                println!("option name MoveOverhead type spin default 20 min 0 max 5000");
                println!("option name MoveReserve type spin default 0 min 0 max 100");
                println!("option name Ponder type check default false");
                println!("option name UCI_Chess960 type check default false");
                println!("option name MultiPV type spin default 1 min 1 max 256");
                println!("option name Clear Hash type button");
                println!("option name UCI_ShowWDL type check default false");
                println!("option name NormalizeScore type check default true");
                println!("option name TmLog type check default false");
                println!("option name SyzygyPath type string default <empty>");
                if cfg!(feature = "tune") {
                    params::print_options();
                }
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => {
                uci.lag_prev = None;
                uci.base = None;
                uci.searcher.clear();
                uci.pool.each(|s| s.clear());
            }
            "setoption" => {
                // setoption name <id> value <x>
                let lower: Vec<String> = toks.iter().map(|s| s.to_lowercase()).collect();
                let ni = lower.iter().position(|s| s == "name");
                let vi = lower.iter().position(|s| s == "value");
                // A button: Clear Hash empties the TT and every thread's
                // histories, as ucinewgame does. Some GUIs send a value with
                // it (`value` or `value true`), which is ignored.
                let button = ni.map(|ni| lower[ni + 1..vi.filter(|&vi| vi > ni).unwrap_or(lower.len())].join(" "));
                if button.as_deref() == Some("clear hash") {
                    uci.searcher.clear();
                    uci.pool.each(|s| s.clear());
                }
                if let Some((ni, vi)) = ni.zip(vi).filter(|(ni, vi)| vi > ni) {
                    let name = lower[ni + 1..vi].join(" ");
                    let val = toks.get(vi + 1).copied().unwrap_or("");
                    match name.as_str() {
                        "hash" => {
                            if let Ok(mb) = val.parse::<usize>() {
                                let mb = mb.clamp(1, 65536);
                                if mb != hash_mb {
                                    // Free the old table first so the peak is the new size,
                                    // and halve rather than abort if the memory isn't there.
                                    // Helpers are idle and hold no reference, so this drops it.
                                    uci.searcher.tt = Arc::new(tt::TT::new(1));
                                    let mut got = mb;
                                    let mut table = tt::TT::try_new(got);
                                    while table.is_none() && got > 1 {
                                        got /= 2;
                                        table = tt::TT::try_new(got);
                                    }
                                    match table {
                                        Some(t) => uci.searcher.tt = Arc::new(t),
                                        None => got = 1,
                                    }
                                    if got != mb {
                                        println!("info string Hash {} MB not available, using {} MB", mb, got);
                                    }
                                    hash_mb = got;
                                }
                            }
                        }
                        "threads" => {
                            if let Ok(n) = val.parse::<usize>() {
                                let n = n.clamp(1, MAX_THREADS);
                                if n != uci.pool.len() + 1 {
                                    // Replacing the pool joins the old helpers first.
                                    uci.pool = smp::Pool::new(0);
                                    uci.pool = smp::Pool::new(n - 1);
                                    uci.searcher.helper_slots = uci.pool.slots();
                                }
                            }
                        }
                        "syzygypath" => {
                            // The value verbatim (case, spaces; GUI quotes removed), then a
                            // PATH-style list (':' on Unix, ';' on Windows) of directories.
                            let raw = uci::option_value(&cmd).unwrap_or_default();
                            let dirs = uci::split_paths(if raw == "<empty>" { "" } else { &raw });
                            let n = tb::init(&dirs.join(if cfg!(windows) { ";" } else { ":" }));
                            println!(
                                "info string syzygy: {} director{}, {}-man tables loaded",
                                dirs.len(),
                                if dirs.len() == 1 { "y" } else { "ies" },
                                n
                            );
                        }
                        "uci_showwdl" => {
                            search::SHOW_WDL.store(val.eq_ignore_ascii_case("true"), Ordering::Relaxed);
                        }
                        "tmlog" => search::TM_LOG.store(val.eq_ignore_ascii_case("true"), Ordering::Relaxed),
                        "multipv" => {
                            if let Ok(v) = val.parse::<usize>() {
                                uci.searcher.multi_pv = v.clamp(1, 256);
                            }
                        }
                        "normalizescore" => {
                            search::NORMALIZE_SCORE.store(val.eq_ignore_ascii_case("true"), Ordering::Relaxed)
                        }
                        "uci_chess960" => {
                            CHESS960.store(val.eq_ignore_ascii_case("true"), Ordering::Relaxed);
                        }
                        // "Move Overhead" (with a space) is the spelling many testers send.
                        "moveoverhead" | "move overhead" => {
                            if let Ok(v) = val.parse::<i64>() {
                                uci.overhead = v.clamp(0, 5000);
                            }
                        }
                        "movereserve" => {
                            if let Ok(v) = val.parse::<i64>() {
                                uci.reserve_moves = v.clamp(0, 100);
                            }
                        }
                        other => {
                            if !cfg!(feature = "tune") {
                                // Not silently: a test setting a parameter would
                                // otherwise measure the defaults.
                                if let Some(name) = params::find(other) {
                                    println!("info string {} ignored: search parameters are constants in this build (make TUNE=1)", name);
                                }
                            } else if let Ok(v) = val.parse::<i32>() {
                                let scale = params::tp(params::P::EvalScale);
                                if params::set(other, v) {
                                    uci.searcher.init_lmr();
                                    // Cached evals, TT scores and correction history are
                                    // at the old eval scale: start again, as a new game does.
                                    let rescaled = params::tp(params::P::EvalScale) != scale;
                                    if rescaled {
                                        uci.searcher.clear();
                                    }
                                    uci.pool.each(move |s| {
                                        s.init_lmr();
                                        if rescaled {
                                            s.clear();
                                        }
                                    });
                                }
                            }
                        }
                    }
                }
            }
            "position" => uci.set_position(&toks),
            "go" => {
                started.store(true, Ordering::SeqCst);
                uci.go(&toks);
                started.store(false, Ordering::SeqCst);
                searching.store(false, Ordering::SeqCst);
            }
            "d" => println!("{}", uci.pos.to_fen()),
            // Legal moves of the current position, in UCI notation.
            "legal" => {
                let mut list = MoveList::new();
                uci.pos.gen_moves(&mut list, false);
                let mut v: Vec<String> = (0..list.len())
                    .filter(|&i| uci.pos.clone().make_move(list[i]))
                    .map(|i| uci.pos.move_uci(list[i]))
                    .collect();
                v.sort();
                println!("legal {}", v.join(" "));
            }
            // Static NNUE eval of the current position (side to move's view, cp).
            "eval" => {
                let mut acc = nnue::Acc::new();
                acc.refresh(&uci.pos);
                println!("eval {} (side to move, cp)", nnue::evaluate(&acc, &uci.pos, &mut nnue::Scratch::new()));
            }
            "genfens" => datagen::genfens(&toks),
            // Tablebase result of the current position: tbprobe [path]
            "tbprobe" => {
                if toks.len() > 1 {
                    tb::init(&toks[1..].join(" "));
                }
                let mut z = uci.pos;
                z.halfmove = 0;
                println!(
                    "tbprobe largest {} wdl {:?} root {:?}",
                    tb::largest(),
                    tb::probe_wdl(&z),
                    tb::probe_root(&uci.pos).map(|(w, m)| (w, uci.pos.move_uci(m)))
                );
            }
            "tune-spec" => params::print_spec(),
            "quit" => break,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same game sent as a FEN of the current position (each turn, or
    /// after the opponent's reply) is not a new game; an unrelated one is.
    #[test]
    fn continuation_is_not_a_new_game() {
        attacks::init();
        let start = Position::from_fen(START_FEN).unwrap();
        let mut e4 = start;
        e4.make_move(e4.parse_move("e2e4").unwrap());
        let fen = |p: &Position| Position::from_fen(&p.to_fen()).unwrap();
        assert!(continues_game(&e4, &fen(&e4), &[]));
        let mut e5 = e4;
        e5.make_move(e5.parse_move("e7e5").unwrap());
        assert!(continues_game(&e4, &fen(&e5), &[]));
        let mut nf3 = e5;
        nf3.make_move(nf3.parse_move("g1f3").unwrap());
        assert!(continues_game(&e4, &fen(&nf3), &[]));
        // Three moves on from the last position, with no move list: new game.
        let mut nc6 = nf3;
        nc6.make_move(nc6.parse_move("b8c6").unwrap());
        assert!(!continues_game(&e4, &fen(&nc6), &[]));
        // But a move list through the last position continues it.
        assert!(continues_game(&e4, &nc6, &[start.hash, e4.hash, e5.hash, nf3.hash]));
        let other = Position::from_fen("kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1").unwrap();
        assert!(!continues_game(&e4, &other, &[]));
    }
}
