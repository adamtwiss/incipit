// PGN reader for OpenBench/fastchess datagen output.
//
// Each game has tags ([Result], optionally [FEN]) and movetext of SAN moves,
// each followed by a comment such as {+0.52/12 0.004s, n=8123, sd=17}. The
// score is in pawns from the mover's point of view; `+M3`/`-M2` are mates.
use crate::position::*;
use crate::san::find_san;
use crate::viri::{self, Game};

pub struct PgnGame {
    pub tags: Vec<(String, String)>,
    pub movetext: String,
}

impl PgnGame {
    pub fn tag(&self, name: &str) -> Option<&str> {
        self.tags.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

/// Splits PGN text into games. A game starts at a tag line following movetext,
/// at the first tag line, or at a tag the current game already has: a file cut
/// off among a game's tags must not lend its result to the next game.
#[cfg(test)]
pub fn split_games(text: &str) -> Vec<PgnGame> {
    Games::new(text.as_bytes()).collect::<std::io::Result<_>>().unwrap()
}

/// Reads games one at a time from a stream, so memory stays at one game
/// however large the input (a datagen shard group is several GB of PGN).
pub struct Games<R> {
    input: R,
    line: String,
    cur: Option<PgnGame>,
    in_movetext: bool,
}

impl<R: std::io::BufRead> Games<R> {
    pub fn new(input: R) -> Self {
        Games { input, line: String::new(), cur: None, in_movetext: false }
    }
}

impl<R: std::io::BufRead> Iterator for Games<R> {
    type Item = std::io::Result<PgnGame>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            self.line.clear();
            match self.input.read_line(&mut self.line) {
                Err(e) => return Some(Err(e)),
                Ok(0) => return self.cur.take().map(Ok),
                Ok(_) => {}
            }
            let t = self.line.trim();
            if t.starts_with('[') && t.ends_with(']') && !(self.in_movetext && t.contains('{')) {
                let tag = parse_tag(t);
                let repeated = match (&self.cur, &tag) {
                    (Some(g), Some((k, _))) => g.tag(k).is_some(),
                    _ => false,
                };
                let mut done = None;
                if self.in_movetext || repeated || self.cur.is_none() {
                    done = self.cur.take();
                    self.cur = Some(PgnGame { tags: Vec::new(), movetext: String::new() });
                    self.in_movetext = false;
                }
                if let Some((k, v)) = tag {
                    self.cur.as_mut().unwrap().tags.push((k, v));
                }
                if let Some(g) = done {
                    return Some(Ok(g));
                }
            } else if !t.is_empty() {
                if let Some(g) = self.cur.as_mut() {
                    self.in_movetext = true;
                    g.movetext.push_str(t);
                    g.movetext.push(' ');
                }
            }
        }
    }
}

fn parse_tag(t: &str) -> Option<(String, String)> {
    let inner = &t[1..t.len() - 1];
    let sp = inner.find(' ')?;
    let val = inner[sp + 1..].trim();
    let val = val.strip_prefix('"')?.strip_suffix('"')?;
    Some((inner[..sp].to_string(), val.replace("\\\"", "\"")))
}

/// Label written for a tablebase win/loss score (cp, mover's view; 0 = off),
/// set by `datatools pgn --tb-label CP`.
pub static TB_LABEL: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Parses the score at the start of a fastchess comment: Some(cp) from the
/// mover's point of view, or None for a mate score, a tablebase score or no
/// parseable score. Mates aren't trained on as evals. Tablebase scores (from
/// datagen with engine probing) become +-TB_LABEL when that is set, so a
/// proven tablebase result trains as a decisive label instead of being dropped.
pub fn parse_score(comment: &str) -> Option<i16> {
    let s = comment.trim().split('/').next()?.trim();
    let pawns: f64 = s.parse().ok()?;
    // f64 parsing also accepts "inf" and "NaN", which are no score.
    if !pawns.is_finite() {
        return None;
    }
    let cp = (pawns * 100.0).round();
    // The engine reports tablebase wins/losses as cp +-(20000 - plies), plies
    // < 256; no search eval comes near that.
    if cp.abs() < TB_SCORE_MIN {
        return Some(cp as i16);
    }
    let label = TB_LABEL.load(std::sync::atomic::Ordering::Relaxed);
    (label != 0).then(|| (label * cp.signum() as i32) as i16)
}

/// Smallest |cp| treated as a tablebase score.
const TB_SCORE_MIN: f64 = 19000.0;

/// The positions and moves of one PGN game with each move's comment (empty if
/// none): (position before the move, move, comment). For analysing time use.
pub fn moves_with_comments(g: &PgnGame) -> Result<Vec<(Position, Move, String)>, String> {
    let mut pos = match g.tag("FEN") {
        Some(fen) => Position::from_fen(fen).ok_or_else(|| format!("bad FEN {}", fen))?,
        None => Position::from_fen(START_FEN).unwrap(),
    };
    let mut out: Vec<(Position, Move, String)> = Vec::new();
    let mut commented = true;
    let text = &g.movetext;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == b'{' {
            let end = text[i..].find('}').map(|e| i + e).ok_or("unterminated comment")?;
            if !commented {
                commented = true;
                out.last_mut().unwrap().2 = text[i + 1..end].to_string();
            }
            i = end + 1;
        } else if c == b'(' || c == b';' {
            return Err("variations or line comments are not supported".into());
        } else {
            let end = text[i..].find(|ch: char| ch.is_whitespace() || ch == '{').map_or(text.len(), |e| i + e);
            let tok = &text[i..end];
            i = end;
            if tok.ends_with('.') || tok.starts_with('$') || matches!(tok, "1-0" | "0-1" | "1/2-1/2" | "*") {
                continue;
            }
            let tok = tok.rsplit('.').next().unwrap();
            let m =
                find_san(&pos, tok).ok_or_else(|| format!("illegal or unknown move {} in {}", tok, pos.to_fen()))?;
            out.push((pos, m, String::new()));
            commented = false;
            pos.make_move(m);
        }
    }
    Ok(out)
}

/// Terminations whose result says nothing about the position: a crash, a
/// disconnect, a lost clock or a match stopped mid-game.
const BAD_TERMINATIONS: [&str; 4] = ["abandoned", "time forfeit", "illegal move", "unterminated"];

/// Converts one PGN game. Returns Err with a reason if it can't be used.
pub fn to_game(g: &PgnGame) -> Result<Game, String> {
    if let Some(t) = g.tag("Termination") {
        if BAD_TERMINATIONS.iter().any(|b| t.eq_ignore_ascii_case(b)) {
            return Err(format!("termination \"{}\"", t));
        }
    }
    let result = g.movetext.split_whitespace().last().filter(|t| matches!(*t, "1-0" | "0-1" | "1/2-1/2"));
    if result.is_some() && result != g.tag("Result") {
        return Err(format!("result tag {:?} but the moves end in {:?}", g.tag("Result"), result));
    }
    let wdl = match g.tag("Result") {
        Some("1-0") => viri::WDL_WHITE_WIN,
        Some("0-1") => viri::WDL_BLACK_WIN,
        Some("1/2-1/2") => viri::WDL_DRAW,
        other => return Err(format!("unusable result {:?}", other)),
    };
    let start = match g.tag("FEN") {
        Some(fen) => Position::from_fen(fen).ok_or_else(|| format!("bad FEN {}", fen))?,
        None => Position::from_fen(START_FEN).unwrap(),
    };
    let mut pos = start;
    // (move, mover-relative cp); None = mate or unscored.
    let mut moves: Vec<(Move, Option<i16>)> = Vec::new();
    let mut scored: Vec<bool> = Vec::new(); // whether a comment was seen for each move
    let text = &g.movetext;
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == b'{' {
            let end = text[i..].find('}').map(|e| i + e).ok_or("unterminated comment")?;
            // The first comment after a move scores it (from the mover's side).
            if let Some(seen) = scored.last_mut() {
                if !*seen {
                    *seen = true;
                    moves.last_mut().unwrap().1 = parse_score(&text[i + 1..end]);
                }
            }
            i = end + 1;
        } else if c == b'(' || c == b';' {
            return Err("variations or line comments are not supported".into());
        } else {
            let end = text[i..].find(|ch: char| ch.is_whitespace() || ch == '{').map_or(text.len(), |e| i + e);
            let tok = &text[i..end];
            i = end;
            if tok.ends_with('.') || tok.starts_with('$') || matches!(tok, "1-0" | "0-1" | "1/2-1/2" | "*") {
                continue;
            }
            let tok = tok.rsplit('.').next().unwrap();
            let m =
                find_san(&pos, tok).ok_or_else(|| format!("illegal or unknown move {} in {}", tok, pos.to_fen()))?;
            moves.push((m, None));
            scored.push(false);
            pos.make_move(m);
        }
    }
    // Make scores white-relative; mates and unscored moves become NO_SCORE.
    let mut p = start;
    let mut out = Vec::with_capacity(moves.len());
    for (m, score) in moves {
        let white = match score {
            Some(cp) if p.stm == WHITE => cp,
            Some(cp) => -cp,
            None => viri::NO_SCORE,
        };
        out.push((m, white));
        p.make_move(m);
    }
    Ok(Game { start, wdl, moves: out })
}
