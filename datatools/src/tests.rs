// Checks our viriformat output against the reference reader (the viriformat
// crate, a test-only dependency): it must decode the same positions, moves and
// scores that we wrote.
use crate::pgn;
use crate::position::*;
use crate::viri::{self, Game};
use crate::TbLabel;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn legal(pos: &Position) -> Vec<Move> {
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

/// Decodes `game` with the reference reader and checks every position it
/// visits packs to the same bytes as ours, with the same score.
fn check_roundtrip(game: &Game) {
    let mut bytes = Vec::new();
    game.write(&mut bytes).unwrap();
    let decoded = viriformat::dataformat::Game::deserialise_from(&mut &bytes[..], Vec::new()).unwrap();
    assert_eq!(decoded.len(), game.moves.len());
    let mut pos = game.start;
    let mut i = 0;
    decoded.visit_positions(|board, eval| {
        let theirs = board.to_marlinformat(0, game.wdl, 0).as_bytes();
        let ours = viri::pack_board(&pos, 0, game.wdl);
        assert_eq!(theirs, ours, "position {} differs: ours {}", i, pos.to_fen());
        assert_eq!(eval, game.moves[i].1 as i32);
        pos.make_move(game.moves[i].0);
        i += 1;
    });
    assert_eq!(i, game.moves.len());
    // Re-serialising the decoded game gives back our exact bytes.
    let mut again = Vec::new();
    decoded.serialise_into(&mut again).unwrap();
    assert_eq!(again, bytes);
}

#[test]
fn random_games_roundtrip() {
    crate::attacks::init();
    let starts = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 5 30",
        "8/2P5/8/8/8/8/5p2/K6k w - - 0 60",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        // Black double pushes beside White's fifth-rank pawns invite en passant.
        "4k3/pppppppp/8/1P1P1P1P/8/8/8/4K3 b - - 0 1",
        "4k3/8/8/8/p1p1p1p1/8/PPPPPPPP/4K3 w - - 0 1",
    ];
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let (mut castles, mut eps, mut promos) = (0, 0, 0);
    for g in 0..600 {
        let start = Position::from_fen(starts[g % starts.len()]).unwrap();
        let mut pos = start;
        let mut moves = Vec::new();
        for _ in 0..200 {
            let l = legal(&pos);
            if l.is_empty() || pos.halfmove >= 100 {
                break;
            }
            let m = l[(rng.next() % l.len() as u64) as usize];
            match mflag(m) {
                F_KCASTLE | F_QCASTLE => castles += 1,
                F_EP => eps += 1,
                _ if is_promo(m) => promos += 1,
                _ => {}
            }
            moves.push((m, (rng.next() % 2001) as i16 - 1000));
            pos.make_move(m);
        }
        check_roundtrip(&Game { start, wdl: (g % 3) as u8, moves });
    }
    // Make sure the special moves were actually exercised.
    assert!(castles > 50 && eps > 50 && promos > 50, "castles {} eps {} promos {}", castles, eps, promos);
}

#[test]
fn san_roundtrips_for_every_legal_move() {
    crate::attacks::init();
    let mut rng = Rng(12345);
    let mut pos = Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
    for _ in 0..3000 {
        let l = legal(&pos);
        if l.is_empty() {
            pos = Position::from_fen(START_FEN).unwrap();
            continue;
        }
        for &m in &l {
            let s = crate::san::san(&pos, m, &l);
            assert_eq!(crate::san::find_san(&pos, &format!("{}+", s)), Some(m), "{} in {}", s, pos.to_fen());
        }
        pos.make_move(l[(rng.next() % l.len() as u64) as usize]);
    }
}

#[test]
fn fastchess_pgn() {
    crate::attacks::init();
    let text = r#"[Event "Fastchess Tournament"]
[White "Incipit-dev"]
[Black "Incipit-base"]
[Result "1-0"]
[FEN "r3k2r/ppp2ppp/8/3pP3/8/8/PPP2PPP/R3K2R w KQkq d6 0 12"]
[SetUp "1"]

13. exd6 {+1.50/10 0.004s, n=9000, sd=14} O-O-O {-1.20/9 0.004s, n=8000, sd=12}
14. O-O {+1.10/10 0.004s, n=9100, sd=15} Rxd6 {-0.90/10 0.004s, n=9000, sd=13}
15. Rad1 {0.00/9 0.004s, n=100, sd=3} Rhd8 {-M5/20 0.004s, n=9000, sd=13}
16. Rxd6 {+M4/9 0.004s, n=100, sd=3} 1-0

[Event "Fastchess Tournament"]
[Result "1/2-1/2"]

1. e4 {+0.30/10 0.004s} e5 {-0.25/10 0.004s} 1/2-1/2
"#;
    let games = pgn::split_games(text);
    assert_eq!(games.len(), 2);
    let g = pgn::to_game(&games[0]).unwrap();
    assert_eq!(g.wdl, viri::WDL_WHITE_WIN);
    let scores: Vec<i16> = g.moves.iter().map(|m| m.1).collect();
    // White-relative: black's -1.20 is +120 for white; mates are unscored.
    assert_eq!(scores, vec![150, 120, 110, 90, 0, viri::NO_SCORE, viri::NO_SCORE]);
    check_roundtrip(&g);
    let g2 = pgn::to_game(&games[1]).unwrap();
    assert_eq!(g2.wdl, viri::WDL_DRAW);
    assert_eq!(g2.moves.iter().map(|m| m.1).collect::<Vec<_>>(), vec![30, 25]);
    check_roundtrip(&g2);
}

/// A random Chess960 back rank: bishops on opposite colours, king between the
/// rooks.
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

/// A DFRC start position (independent white and black back ranks) with
/// Shredder-FEN castling rights.
fn dfrc_start(rng: &mut Rng) -> String {
    let w = chess960_rank(rng);
    let b = chess960_rank(rng);
    let files = |r: &[u8; 8], upper: bool| -> String {
        (0..8)
            .filter(|&i| r[i] == b'R')
            .map(|i| {
                let f = (b'a' + i as u8) as char;
                if upper {
                    f.to_ascii_uppercase()
                } else {
                    f
                }
            })
            .collect()
    };
    format!(
        "{}/pppppppp/8/8/8/8/PPPPPPPP/{} w {}{} - 0 1",
        String::from_utf8(b.iter().map(|c| c.to_ascii_lowercase()).collect()).unwrap(),
        String::from_utf8(w.to_vec()).unwrap(),
        files(&w, true),
        files(&b, false)
    )
}

#[test]
fn dfrc_games_roundtrip() {
    crate::attacks::init();
    let mut rng = Rng(0xD1F7C0DE);
    let mut castles = 0;
    for g in 0..400 {
        let start = Position::from_fen(&dfrc_start(&mut rng)).unwrap();
        assert_eq!(start.castling, 15, "{}", start.to_fen());
        let mut pos = start;
        let mut moves = Vec::new();
        for _ in 0..160 {
            let l = legal(&pos);
            if l.is_empty() || pos.halfmove >= 100 {
                break;
            }
            // Prefer castling when it's legal, so plenty of it gets written.
            let castle = l.iter().copied().find(|&m| matches!(mflag(m), F_KCASTLE | F_QCASTLE));
            let m = match castle {
                Some(c) if rng.next() % 2 == 0 => c,
                _ => l[(rng.next() % l.len() as u64) as usize],
            };
            if matches!(mflag(m), F_KCASTLE | F_QCASTLE) {
                castles += 1;
            }
            // Every legal move's SAN finds that move again (Chess960 castling
            // can share its squares with a normal king move).
            for &o in &l {
                let s = crate::san::san(&pos, o, &l);
                assert_eq!(crate::san::find_san(&pos, &s), Some(o), "{} in {}", s, pos.to_fen());
            }
            // Packing then unpacking any position gives it back.
            let (back, _, _) = viri::unpack_board(&viri::pack_board(&pos, 0, 1)).unwrap();
            assert_eq!(back.to_fen(), pos.to_fen());
            moves.push((m, (rng.next() % 2001) as i16 - 1000));
            pos.make_move(m);
        }
        check_roundtrip(&Game { start, wdl: (g % 3) as u8, moves });
    }
    assert!(castles > 200, "castles {}", castles);
}

#[test]
fn dfrc_king_move_vs_castling_san() {
    crate::attacks::init();
    // King d8 with a queen-side right (rook a8): O-O-O puts the king on c8,
    // which is also an ordinary king move. Seen in real OB DFRC games.
    let pos = Position::from_fen("r2k1rb1/1pqpp3/6R1/n1P1Pn2/pQ6/P7/2P2P2/B1KR1B1N b fa - 2 19").unwrap();
    let k = crate::san::find_san(&pos, "Kc8").unwrap();
    let c = crate::san::find_san(&pos, "O-O-O").unwrap();
    assert_eq!((mfrom(k), mto(k), mflag(k)), (59, 58, F_QUIET));
    assert_eq!((mfrom(c), mto(c), mflag(c)), (59, 58, F_QCASTLE));
}

#[test]
fn dfrc_pgn() {
    crate::attacks::init();
    // Shredder-FEN start; king b1 / b8, rooks a and h. O-O-O: king c1, rook d1.
    let text = r#"[Event "Fastchess Tournament"]
[Variant "fischerandom"]
[Result "1/2-1/2"]
[FEN "rkbqnbnr/pppppppp/8/8/8/8/PPPPPPPP/RKBQNBNR w HAha - 0 1"]
[SetUp "1"]

1. d3 {+0.20/10 0.004s} d6 {-0.10/10 0.004s} 2. Be3 {+0.25/10 0.004s} Be6 {-0.15/10 0.004s} 3. Qd2 {+0.30/10 0.004s} Qd7 {-0.20/10 0.004s} 4. O-O-O {+0.35/10 0.004s} O-O-O {-0.25/10 0.004s} 1/2-1/2
"#;
    let games = pgn::split_games(text);
    let g = pgn::to_game(&games[0]).unwrap();
    assert_eq!(g.moves.len(), 8);
    check_roundtrip(&g);
    let mut pos = g.start;
    for &(m, _) in &g.moves {
        pos.make_move(m);
    }
    assert_eq!(pos.to_fen(), "2krnbnr/pppqpppp/3pb3/8/8/3PB3/PPPQPPPP/2KRNBNR w - - 6 5");
}

/// Opt-in: decode every game in a real file with the reference reader and
/// replay every move. `DATATOOLS_CHECK=file.vf cargo test --release -- --ignored`
#[test]
#[ignore]
fn check_file_with_reference_reader() {
    let path = std::env::var("DATATOOLS_CHECK").expect("set DATATOOLS_CHECK to a .vf file");
    let data = std::fs::read(&path).unwrap();
    let mut reader = &data[..];
    let (mut games, mut positions) = (0u64, 0u64);
    while !reader.is_empty() {
        let game = viriformat::dataformat::Game::deserialise_from(&mut reader, Vec::new()).unwrap();
        game.visit_positions(|_, _| positions += 1);
        games += 1;
    }
    println!("{}: {} games, {} positions decoded", path, games, positions);
}

/// Opt-in: check a converted old-datagen file against its source. Replaying
/// the .vf with the reference reader, the scored positions must be the .bin
/// records, in order, with the same boards, side to move and scores (only
/// records at the end of a chain may be missing).
/// `DATATOOLS_BIN=x.bin DATATOOLS_VF=x.vf cargo test --release -- --ignored`
#[test]
#[ignore]
fn check_oldbin_conversion() {
    let (Ok(bin), Ok(vf)) = (std::env::var("DATATOOLS_BIN"), std::env::var("DATATOOLS_VF")) else {
        return;
    };
    let records = std::fs::read(&bin).unwrap();
    let data = std::fs::read(&vf).unwrap();
    let mut reader = &data[..];
    let mut next = 0usize; // next .bin record to match
    let (mut matched, mut skipped) = (0u64, 0u64);
    while !reader.is_empty() {
        let game = viriformat::dataformat::Game::deserialise_from(&mut reader, Vec::new()).unwrap();
        game.visit_positions(|board, eval| {
            if eval == viri::NO_SCORE as i32 {
                return;
            }
            let packed = board.to_marlinformat(0, 0, 0).as_bytes();
            let occ = u64::from_le_bytes(packed[0..8].try_into().unwrap());
            let mut want = [NONE_PC; 64];
            let (mut bits, mut i) = (occ, 0);
            while bits != 0 {
                let sq = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let code = (packed[8 + i / 2] >> ((i & 1) * 4)) & 15;
                let pt = if code & 7 == 6 { ROOK } else { (code & 7) as usize };
                want[sq] = make_pc(pt, (code >> 3) as usize);
                i += 1;
            }
            let stm = (packed[24] >> 7) as usize;
            loop {
                assert!(next * 32 < records.len(), "ran out of records");
                let rec = crate::oldbin::decode(&records[next * 32..next * 32 + 32]);
                next += 1;
                if rec.board == want && rec.stm == stm && rec.score as i32 == eval {
                    matched += 1;
                    break;
                }
                skipped += 1;
            }
        });
    }
    println!("{} records matched in order, {} records not in the output", matched, skipped);
}

#[test]
fn score_parsing() {
    assert_eq!(pgn::parse_score("+0.35/12 0.010s"), Some(35));
    assert_eq!(pgn::parse_score("-12.07/9 0.009s, n=8836"), Some(-1207));
    assert_eq!(pgn::parse_score("+M3/10 0.009s"), None);
    assert_eq!(pgn::parse_score("inf/10 0.009s"), None);
    assert_eq!(pgn::parse_score("NaN/10 0.009s"), None);
    // Tablebase scores (cp +-(20000 - plies)) are not evals.
    assert_eq!(pgn::parse_score("+199.99/1 0.000s"), None);
    assert_eq!(pgn::parse_score("-199.80/14 0.010s"), None);
}

/// Readers reject a buffer with a partial board after the last game, as
/// count() does.
#[test]
fn viri_readers_reject_trailing_bytes() {
    crate::attacks::init();
    let games = pgn::split_games("[Result \"1/2-1/2\"]\n\n1. e4 {+0.30/10 0.004s} e5 {-0.25/10 0.004s} 1/2-1/2\n");
    let mut buf = Vec::new();
    pgn::to_game(&games[0]).unwrap().write(&mut buf).unwrap();
    assert!(viri::for_each_game(&buf, |_, _| {}).is_ok());
    assert!(viri::for_each_position(&buf, |_, _, _, _| {}).is_ok());
    buf.extend_from_slice(&[1, 2, 3]);
    assert!(viri::count(&buf).is_err());
    assert!(viri::for_each_game(&buf, |_, _| {}).is_err());
    assert!(viri::for_each_position(&buf, |_, _, _, _| {}).is_err());
}

#[test]
fn rescale_scales_scores_only() {
    crate::attacks::init();
    let start = Position::from_fen(START_FEN).unwrap();
    let mut pos = start;
    let mut moves = Vec::new();
    for (k, s) in [100i16, -37, viri::NO_SCORE, 0, 21000].into_iter().enumerate() {
        let m = legal(&pos)[k];
        moves.push((m, s));
        pos.make_move(m);
    }
    let game = Game { start, wdl: viri::WDL_DRAW, moves };
    let mut bytes = Vec::new();
    game.write(&mut bytes).unwrap();
    let out = viri::rescale(&bytes, 1.5).unwrap();
    let mut got = Vec::new();
    viri::for_each_position(&out, |_, m, s, w| got.push((m, s, w))).unwrap();
    let want: Vec<_> = [150i16, -56, viri::NO_SCORE, 0, 30000]
        .iter()
        .zip(&game.moves)
        .map(|(&s, &(m, _))| (m, s, viri::WDL_DRAW))
        .collect();
    assert_eq!(got, want);
    assert!(viri::rescale(&bytes[..bytes.len() - 2], 1.5).is_err());
}

#[test]
fn map_scores_sees_positions() {
    crate::attacks::init();
    let start = Position::from_fen(START_FEN).unwrap();
    let mut pos = start;
    let mut moves = Vec::new();
    for (k, s) in [100i16, -37, viri::NO_SCORE, 0].into_iter().enumerate() {
        let m = legal(&pos)[k];
        moves.push((m, s));
        pos.make_move(m);
    }
    let game = Game { start, wdl: viri::WDL_DRAW, moves };
    let mut bytes = Vec::new();
    game.write(&mut bytes).unwrap();
    // Score = side to move's index (0 white, 1 black) * 1000 + the old score's sign.
    let out = viri::map_scores(&bytes, |p, s| if s == viri::NO_SCORE { s } else { p.stm as i16 * 1000 + s.signum() })
        .unwrap();
    let mut got = Vec::new();
    viri::for_each_position(&out, |_, _, s, _| got.push(s)).unwrap();
    assert_eq!(got, vec![1, 999, viri::NO_SCORE, 1000]);
}

#[test]
fn rewrite_games_changes_only_result_and_scores() {
    crate::attacks::init();
    let start = Position::from_fen(START_FEN).unwrap();
    let mut pos = start;
    let mut moves = Vec::new();
    for (k, s) in [100i16, -37, viri::NO_SCORE, 0].into_iter().enumerate() {
        let m = legal(&pos)[k];
        moves.push((m, s));
        pos.make_move(m);
    }
    let game = Game { start, wdl: viri::WDL_DRAW, moves };
    let mut bytes = Vec::new();
    game.write(&mut bytes).unwrap();
    bytes.extend(bytes.clone());
    // A no-op rewrite is byte-identical.
    assert_eq!(viri::rewrite_games(&bytes, |_, _, _| {}).unwrap(), bytes);
    // The callback sees each game's positions and scores; its result and
    // score changes are written back, everything else is kept.
    let mut seen = Vec::new();
    let out = viri::rewrite_games(&bytes, |g, wdl, sc| {
        seen.push(g.iter().map(|(p, s)| (p.stm, *s)).collect::<Vec<_>>());
        *wdl = viri::WDL_WHITE_WIN;
        sc[1] = 555;
    })
    .unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], vec![(0, 100), (1, -37), (0, viri::NO_SCORE), (1, 0)]);
    let mut got = Vec::new();
    viri::for_each_position(&out, |_, m, s, w| got.push((m, s, w))).unwrap();
    let want: Vec<_> = [100i16, 555, viri::NO_SCORE, 0]
        .iter()
        .zip(&game.moves)
        .map(|(&s, &(m, _))| (m, s, viri::WDL_WHITE_WIN))
        .collect();
    assert_eq!(&got[..4], &want[..]);
    assert_eq!(&got[4..], &want[..]);
}

#[test]
fn tb_label_scores() {
    let p = |fen| Position::from_fen(fen).unwrap();
    let krk = p("8/8/4k3/8/8/8/3RK3/8 w - - 0 1");
    let dtz = TbLabel::Dtz { lo: 600, hi: 1400, per_pawn: 40 };
    // Graded by DTZ (hi at 0, lo at 100 and beyond) plus 40 cp per pawn of lead.
    assert_eq!(dtz.win_score(&krk, 1, 0, 0), 1400 + 200);
    assert_eq!(dtz.win_score(&krk, 1, 50, 0), 1000 + 200);
    assert_eq!(dtz.win_score(&krk, 1, 300, 0), 600 + 200);
    // The lead counts for the winner; a win with much less material is
    // floored at lo / 2.
    let kpkr = p("8/8/4k3/8/8/4r3/3PK3/8 w - - 0 1");
    assert_eq!(dtz.win_score(&kpkr, -1, 100, 0), 600 + 160);
    let kpkq = p("8/8/4k3/8/8/4q3/3PK3/8 w - - 0 1");
    assert_eq!(dtz.win_score(&kpkq, 1, 100, 0), 300);
    assert_eq!(dtz.win_score(&krk, 0, 10, 0), 0);
    assert_eq!(TbLabel::Flat(1000).win_score(&krk, -1, 7, 55), 1000);
    // Keep: the search score (white-relative) when it shows the win clearly enough.
    let keep = TbLabel::Keep(600);
    assert_eq!(keep.win_score(&krk, 1, 0, 900), 900);
    assert_eq!(keep.win_score(&krk, 1, 0, 300), 600);
    assert_eq!(keep.win_score(&krk, -1, 0, -900), 900);
    assert_eq!(keep.win_score(&krk, -1, 0, 200), 600);
    // An unscored position (--label-unscored) gets the floor for either winner.
    let none = viri::NO_SCORE as i32;
    assert_eq!(keep.win_score(&krk, 1, 0, none), 600);
    assert_eq!(keep.win_score(&krk, -1, 0, none), 600);
}

#[test]
fn output_paths_refuse_collisions_and_overwrites() {
    use crate::{output_paths, output_paths_named};
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let vf = |f: &std::ffi::OsStr| {
        let mut n = std::path::Path::new(f).file_stem().unwrap_or_default().to_os_string();
        n.push(".vf");
        n
    };
    // bin: <stem>.vf collides for the same stem in two directories, or two extensions.
    assert!(output_paths_named("out", &s(&["run1/t0.bin", "run2/t0.bin"]), vf).is_err());
    assert!(output_paths_named("out", &s(&["t0.bin", "t0.dat"]), vf).is_err());
    let ok = output_paths_named("out", &s(&["run1/t0.bin", "run1/t1.bin"]), vf).unwrap();
    assert_eq!(ok, vec![std::path::Path::new("out/t0.vf"), std::path::Path::new("out/t1.vf")]);
    // tbrelabel, rescale, calibrate keep the file name: same name in two directories collides.
    assert!(output_paths("out", &s(&["a/x.vf", "b/x.vf"])).is_err());
    // An output that is its own input.
    let dir = std::env::temp_dir().join(format!("incipit-outpaths-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("x.vf");
    std::fs::write(&input, b"").unwrap();
    let d = dir.to_string_lossy().to_string();
    assert!(output_paths(&d, &[input.to_string_lossy().to_string()]).is_err());
    assert!(output_paths_named(&d, &[input.to_string_lossy().to_string()], vf).is_err());
    // cmd_bin refuses colliding inputs before creating its output directory.
    let out = dir.join("binout");
    assert!(crate::cmd_bin(&out.to_string_lossy(), &s(&["run1/t0.bin", "run2/t0.bin"])).is_err());
    assert!(!out.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn oldbin_skips_corrupt_records() {
    use crate::oldbin;
    // A plausible record: kings on e1/e8, white to move, a draw.
    let mut good = [0u8; 32];
    good[0..8].copy_from_slice(&((1u64 << 4) | (1u64 << 60)).to_le_bytes());
    good[8] = 10 | (11 << 4); // white king (5*2+0), black king (5*2+1)
    good[26] = 1;
    good[27] = 0;
    assert!(!oldbin::decode(&good).bad);
    let mut bad_piece = good;
    bad_piece[8] = 15 | (11 << 4); // piece code 15 used to panic
    let mut bad_empty = good;
    bad_empty[8] = 12 | (11 << 4); // "empty" on an occupied square
    let mut bad_stm = good;
    bad_stm[27] = 2;
    let mut bad_result = good;
    bad_result[26] = 3;
    for r in [bad_piece, bad_empty, bad_stm, bad_result] {
        assert!(oldbin::decode(&r).bad);
    }
    let mut data = Vec::new();
    for r in [good, bad_piece, good, bad_stm] {
        data.extend_from_slice(&r);
    }
    let mut stats = oldbin::Stats::default();
    oldbin::rebuild(&data, &mut stats, |_| {});
    assert_eq!((stats.records, stats.corrupt, stats.first_corrupt), (4, 2, Some(1)));
}

/// A shard cut off among a game's tags: the next game keeps its own result.
#[test]
fn pgn_cut_in_tags_does_not_merge_games() {
    crate::attacks::init();
    let text =
        "[Event \"x\"]\n[Result \"0-1\"]\n[Event \"x\"]\n[Result \"1-0\"]\n\n1. e4 {+0.30/10} e5 {-0.25/10} 1-0\n";
    let games = pgn::split_games(text);
    assert_eq!(games.len(), 2);
    assert!(games[0].movetext.is_empty());
    assert_eq!(pgn::to_game(&games[1]).unwrap().wdl, viri::WDL_WHITE_WIN);
}

/// Games that ended by accident, or whose two results disagree, aren't used.
#[test]
fn pgn_unusable_results_rejected() {
    crate::attacks::init();
    let game = |term: &str, end: &str| {
        let t = format!("[Result \"1-0\"]\n[Termination \"{term}\"]\n\n1. e4 {{+0.30/10}} e5 {{-0.25/10}} {end}\n");
        pgn::to_game(&pgn::split_games(&t)[0]).is_ok()
    };
    for t in ["abandoned", "time forfeit", "illegal move", "unterminated"] {
        assert!(!game(t, "1-0"), "{t}");
    }
    assert!(game("adjudication", "1-0") && game("normal", "1-0"));
    assert!(!game("normal", "0-1"));
}

/// The no-result bit changes byte 31 of each game's board and nothing else,
/// keeps the other bits, and our readers and viriformat's still accept the file.
#[test]
fn no_result_bit() {
    let start = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
    let m = start.parse_move("e2e4").unwrap();
    let mut data = Vec::new();
    for wdl in 0..3 {
        Game { start, wdl, moves: vec![(m, 123)] }.write(&mut data).unwrap();
    }
    let before = data.clone();
    data[31] = 0x80;
    assert_eq!(viri::set_extra(&mut data, viri::EXTRA_NO_RESULT), Ok(3));
    let changed: Vec<_> = (0..data.len()).filter(|&i| data[i] != before[i]).map(|i| (i, data[i])).collect();
    assert_eq!(changed, vec![(31, 0x81), (71, 1), (111, 1)]);
    let mut rd = std::io::Cursor::new(&data);
    for wdl in 0..3u8 {
        let g = viriformat::dataformat::Game::deserialise_from(&mut rd, Vec::new()).unwrap();
        let want =
            [viriformat::dataformat::WDL::Loss, viriformat::dataformat::WDL::Draw, viriformat::dataformat::WDL::Win];
        assert!(g.outcome() == want[wdl as usize]);
    }
    assert!(viri::set_extra(&mut data[..50].to_vec(), 1).is_err());
}
