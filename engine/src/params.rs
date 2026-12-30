use std::ptr::{addr_of, addr_of_mut};

// Tunable search parameters. Built with `--features tune` (`make openbench`), they are
// advertised as UCI options for SPSA and can be set (also as bench ablations);
// `tune-spec` prints them in OpenBench's SPSA format. Other builds use the
// defaults as compile-time constants.
pub struct Param {
    pub name: &'static str,
    pub val: i32,
    pub min: i32,
    pub max: i32,
    pub step: i32,
}

macro_rules! params {
    ($($id:ident = $name:literal, $v:expr, $lo:expr, $hi:expr, $step:expr;)*) => {
        #[allow(non_camel_case_types, dead_code)]
        #[repr(usize)]
        pub enum P { $($id,)* COUNT }
        pub static mut PARAMS: [Param; P::COUNT as usize] = [$(Param { name: $name, val: $v, min: $lo, max: $hi, step: $step },)*];
        #[cfg(not(feature = "tune"))]
        const DEFAULTS: [i32; P::COUNT as usize] = [$($v,)*];

        /// A parameter's value: from PARAMS (settable) with `tune`, else its
        /// default as a constant, which folds into the code using it.
        #[inline(always)]
        pub fn tp(p: P) -> i32 {
            #[cfg(feature = "tune")]
            {
                unsafe { PARAMS[p as usize].val }
            }
            #[cfg(not(feature = "tune"))]
            {
                DEFAULTS[p as usize]
            }
        }
    };
}

// name = UCI name, default, min, max, SPSA step (c_end). Step = (max - min) / 20, at least 1.
params! {
    RfpMargin = "RfpMargin", 61, 30, 150, 6;
    // RFP margin taken off at an improving node (cp), sized separately from
    // the per-depth margin RfpMargin.
    RfpImp = "RfpImp", 56, 0, 150, 6;
    // Floor on the net RFP margin (cp) after improving and uncertainty terms.
    RfpMinMargin = "RfpMinMargin", 15, 0, 80, 4;
    // Extra RFP margin (cp) when the opponent's last move improved their
    // static eval (static_eval + stack[ply - 1].static_eval < 0).
    RfpOppImp = "RfpOppImp", 20, 0, 100, 5;
    // An RFP cut returns this percentage of the way from beta to the eval
    // (50: the midpoint).
    RfpBlendPct = "RfpBlendPct", 40, 0, 100, 5;
    // Razoring at any depth: eval + RazorBase + RazorMul * depth^2 <= alpha.
    RazorBase = "RazorBase", 309, 100, 800, 35;
    RazorMul = "RazorMul", 88, 20, 200, 9;
    NmpEvalDiv = "NmpEvalDiv", 132, 60, 400, 15;
    ProbcutMargin = "ProbcutMargin", 284, 100, 350, 13;
    FutBase = "FutBase", 62, 30, 250, 11;
    FutMul = "FutMul", 55, 10, 200, 8;
    // Futility margin by quiet history: a quiet's history sum (the ordering
    // score, four tables of +-16384) over this is added to the margin, so a
    // well-scored quiet survives a margin a badly scored one does not.
    FutHistDiv = "FutHistDiv", 68, 32, 512, 12;
    HistPrune = "HistPrune", 3731, 500, 5000, 225;
    SeeQuiet = "SeeQuiet", 9, 0, 80, 4;
    // Quiet SEE bar by history: the history sum over this is subtracted from
    // the bar.
    SeeHistDiv = "SeeHistDiv", 82, 32, 512, 12;
    SeeNoisy = "SeeNoisy", 106, 10, 200, 10;
    // Good-capture SEE boundary shift by capture history (self.capt / CapSeeDiv).
    CapSeeDiv = "CapSeeDiv", 64, 16, 256, 12;
    LmrBaseX100 = "LmrBaseX100", 52, 30, 130, 5;
    LmrDivX100 = "LmrDivX100", 295, 150, 350, 10;
    LmrHistDiv = "LmrHistDiv", 12018, 3000, 16000, 650;
    AspDelta = "AspDelta", 12, 3, 40, 2;
    HistMul = "HistMul", 795, 100, 1200, 40;
    HistOff = "HistOff", 17, 0, 500, 25;
    HistMax = "HistMax", 2841, 1000, 4000, 150;
    // Ordering bonus for a quiet move giving direct check, on the history
    // scale (HistMax is one saturated table): a check comes ahead of quiets
    // with ordinary history and behind ones every table rates highly.
    CheckBonus = "CheckBonus", 8675, 0, 16384, 256;
    // Quiet ordering: the move's learned eval gain (cp, see `gain_learn`)
    // times this joins the history score.
    GainOrdMul = "GainOrdMul", 25, 0, 256, 8;
    // History pruning counts a quiet's learned gain relative to GainHpMid
    // (cp, about the median quiet gain), times GainHpMul: the number of
    // pruned moves stays about the same and gain only shifts which ones.
    GainHpMid = "GainHpMid", -177, -300, 100, 15;
    GainHpMul = "GainHpMul", 27, 0, 256, 8;
    // Bonus for the opponent's previous quiet move when this node fails low (it refuted
    // every reply): PriorBonusPct% of the cutoff bonus at this depth; 0 disables it.
    PriorBonusPct = "PriorBonusPct", 52, 0, 150, 8;
    // A cutoff beating beta by more than this (cp) earns the history bonus of
    // one ply deeper.
    HistBonusMargin = "HistBonusMargin", 42, 0, 300, 15;
    // Quiet ordering: the continuation histories (previous move, ours two plies
    // back, and four plies back) weigh in at ContW/8 against the main
    // history's 8/8 (8, 8, 4: the old 1, 1, 1/2).
    ContW1 = "ContW1", 8, 0, 16, 1;
    ContW2 = "ContW2", 7, 0, 16, 1;
    ContW4 = "ContW4", 3, 0, 16, 1;
    // Capture ordering: capture history / CapOrdDiv joins the victim value x 16.
    CapOrdDiv = "CapOrdDiv", 12, 4, 64, 3;
    // In-check qsearch tries quiet evasions only while fewer than this many
    // moves have been legal.
    QsEvasions = "QsEvasions", 4, 1, 6, 1;
    // LMR applies from this depth (at depth 2 the reduction is clamped to 0).
    LmrMinDepth = "LmrMinDepth", 3, 3, 6, 1;
    SeDouble = "SeDouble", 14, 5, 50, 2;
    // A reduced search that beats the best score so far by more than LmrDeeper is
    // re-searched one ply deeper than the full depth.
    LmrDeeper = "LmrDeeper", 93, 10, 200, 10;
    CevLmrMargin = "CevLmrMargin", 19, -100, 200, 10;
    CevLmrMore = "CevLmrMore", 69, 20, 400, 15;
    // A second ply less where the child eval is at least alpha + CevLess2
    // (UseCevLess2).
    CevLess2 = "CevLess2", 100, 0, 400, 15;
    // Qsearch skips a capture only if SEE says it loses more than this (cp),
    // so near-equal trades (a bishop for a knight at the SEE values) are tried.
    QsSeeMargin = "QsSeeMargin", 46, 0, 200, 10;
    // LMR by the best score so far at an expected all-node: one ply more
    // when it equals alpha, one less when it is more than BsaLess (cp) below.
    BsaLess = "BsaLess", 63, 0, 400, 20;
    // RFP margin by the parent's move index: RfpMargin plus RfpPidx times
    // 2, 1, 0, -1, -2 for index 1, 2-3, 4-7, 8-15, 16+.
    RfpPidx = "RfpPidx", 8, 0, 24, 2;
    // RFP by the size of the eval correction: the eval counts for less by
    // (|correction| - UncRfpMid) x UncRfpMul / 16, so more where the
    // correction is large and slightly less where it is small.
    UncRfpMid = "UncRfpMid", 26, 0, 80, 5;
    UncRfpMul = "UncRfpMul", 8, 0, 32, 2;
    // Horizon extension: a stand-pat cut at the main search's horizon less
    // than HxMargin (cp) above beta, with an eval correction of HxCorr or
    // more either way, is searched at depth 1 instead. Round values: any
    // close cut (HxCorr 0) beat close cuts on a large correction (25, 40).
    HxMargin = "HxMargin", 10, 0, 100, 5;
    HxCorr = "HxCorr", 0, 0, 120, 8;
    RfpDepth = "RfpDepth", 8, 3, 12, 1;
    // Null move needs static_eval >= beta - NmpDepthMul * depth + NmpMarginBase.
    NmpDepthMul = "NmpDepthMul", 22, 0, 60, 3;
    NmpMarginBase = "NmpMarginBase", 147, 0, 400, 20;
    // Largest |TT score| still used for a cutoff at halfmove >= 90.
    HmGuard = "HmGuard", 36, 0, 300, 15;
    NmpBase = "NmpBase", 5, 2, 7, 1;
    LmpBase = "LmpBase", 7, 1, 8, 1;
    // Late-move pruning limit: (LmpBase + LmpQuadPct/100 * depth^2), times
    // LmpNonImpPct/100 at a node that isn't improving (100 and 50: the old
    // (LmpBase + depth^2) / (2 - improving)).
    LmpQuadPct = "LmpQuadPct", 107, 40, 200, 8;
    LmpNonImpPct = "LmpNonImpPct", 42, 25, 100, 4;
    // Null move: the eval term of the reduction, (eval - beta) / NmpEvalDiv,
    // is capped at NmpEvalCap plies; the eval must clear beta by NmpEvalMin
    // (0: any eval at or above beta).
    NmpEvalCap = "NmpEvalCap", 4, 0, 6, 1;
    NmpEvalMin = "NmpEvalMin", 15, 0, 100, 5;
    SeMul = "SeMul", 41, 8, 64, 2;
    CapLmrDiv = "CapLmrDiv", 5335, 1000, 16000, 700;
    TmSoftDiv = "TmSoftDiv", 28, 12, 40, 1;
    TmIncPct = "TmIncPct", 79, 40, 100, 3;
    TmHardMul = "TmHardMul", 5, 2, 6, 1;
    // Exponent (x100) on the soft target's combined scale (node share x
    // stability x fail-lows): 100 = linear.
    TmScalePow = "TmScalePow", 106, 50, 250, 15;
    // On a ponder hit, move at once if we pondered at least PonderHitPct% of
    // the time we'd want for this move; otherwise keep thinking until pondering
    // + thinking reaches it (PonderCredit% of the pondering time counts).
    PonderHitPct = "PonderHitPct", 80, 30, 1000, 8;
    PonderCredit = "PonderCredit", 100, 30, 100, 10;
    // Least thinking after a hit, % of the soft limit. With 0, a ponder that
    // covered the target ended in an instant move (24-39% of moves in local
    // ponder gauntlets, 38-49% on lichess) and the clock went unused; 30 keeps
    // instant moves at 2-4%, like other engines that ponder.
    PonderMinPct = "PonderMinPct", 30, 0, 100, 5;
    TmFinishPct = "TmFinishPct", 100, 50, 150, 10;
    TmFailLow = "TmFailLow", 28, 0, 100, 8;
    // Node-share scale (TmNodeBase/100 - best move's share of root nodes):
    // a larger base flattens it. Stability scale: the table's distance from 1
    // times TmStabAmp/100.
    TmNodeBase = "TmNodeBase", 150, 110, 250, 10;
    TmStabAmp = "TmStabAmp", 100, 0, 200, 15;
    TmFeedMax = "TmFeedMax", 250, 100, 400, 20;
    // Soft-target extensions stop at |score| >= TmDecided (internal cp; round
    // value at the start of the bucket where extension gained nothing).
    TmDecided = "TmDecided", 400, 200, 2000, 50;
    // Sudden death: keep this many moves' worth of the measured lag in reserve
    // (round value; lag-free matches measure ~0, so OB can't tune it).
    TmLagMoves = "TmLagMoves", 40, 0, 200, 10;
    // Depth gates.
    NmpDepth = "NmpDepth", 1, 1, 6, 1;
    // Verify a null-move cutoff with a reduced real search from this depth on
    // (null move stays off at that ply).
    NmpVerifyDepth = "NmpVerifyDepth", 15, 6, 30, 2;
    ProbcutDepth = "ProbcutDepth", 4, 3, 8, 1;
    // A TT entry at least depth - ProbcutTtDepth deep whose score can't reach
    // the ProbCut beta skips ProbCut.
    ProbcutTtDepth = "ProbcutTtDepth", 1, 0, 6, 1;
    ProbcutRed = "ProbcutRed", 6, 2, 8, 1;
    IirDepth = "IirDepth", 2, 1, 8, 1;
    FutDepth = "FutDepth", 10, 4, 12, 1;
    HistPruneDepth = "HistPruneDepth", 4, 2, 8, 1;
    SeeNoisyDepth = "SeeNoisyDepth", 9, 3, 10, 1;
    // A capture whose static exchange gain is at least this (cp) is ordered
    // as a good capture, before the killers and quiets;
    // the rest follow the quiets, and with staged generation the quiets are
    // generated as soon as only those remain.
    GoodCaptureSee = "GoodCaptureSee", -46, -150, 0, 8;
    // SEE piece values (pawn = 100), used by SEE pruning,
    // ProbCut, qsearch SEE and capture ordering.
    SeeKnight = "SeeKnight", 319, 150, 650, 25;
    SeeBishop = "SeeBishop", 341, 150, 650, 25;
    SeeRook = "SeeRook", 573, 250, 1000, 37;
    SeeQueen = "SeeQueen", 1059, 500, 2000, 75;
    SeDepth = "SeDepth", 5, 4, 10, 1;
    // A TT entry qualifies its move for the singular test when its depth is
    // at least the node's depth minus this.
    SeTtDepth = "SeTtDepth", 5, 0, 6, 1;
    // TT replacement: a was-PV entry counts this many plies deeper when a
    // victim is chosen (one age step is 8).
    TtPvKeep = "TtPvKeep", 5, 0, 8, 1;
    // Correction history. The eval correction is (CorrPawnWeight * pawn entry +
    // CorrNonPawnWeight * (white + black non-pawn entries) + the continuation
    // terms below) / 128.
    CorrPawnWeight = "CorrPawnWeight", 91, 0, 256, 13;
    CorrNonPawnWeight = "CorrNonPawnWeight", 156, 0, 256, 13;
    // Update: an entry moves toward the search's eval error (clamped to
    // +-CorrDiffClamp cp) by min(depth + 1, CorrUpdateCap) / 256; entries are
    // kept within +-CorrLimit cp.
    CorrUpdateCap = "CorrUpdateCap", 17, 4, 64, 3;
    CorrDiffClamp = "CorrDiffClamp", 313, 100, 1000, 45;
    CorrLimit = "CorrLimit", 41, 8, 256, 12;
    // Weight of the continuation correction (keyed by the previous move's
    // piece and square).
    CorrContWeight = "CorrContWeight", 62, 0, 256, 13;
    // Weight of the continuation correction keyed by our own move two plies back.
    CorrCont2Weight = "CorrCont2Weight", 69, 0, 256, 13;
    // Network output multiplier in percent, applied to every search eval. Lets a
    // net trained on differently scaled labels be run at Incipit's eval scale
    // (which the pruning margins and other cp thresholds are tuned to) without
    // retuning them. Step 0 keeps it out of tune-spec; set it per test.
    EvalScale = "EvalScale", 100, 25, 400, 0;
    // Lazy SMP vote: a thread's weight is rel * VoteBase + min(score - lowest
    // score, VoteCap), with rel its depth relative to the iteration (1 for
    // d - 1, 2 for d, 3 for d + 1). VoteBase is one unit per ply of relative
    // depth (a round number; only ratios matter). VoteCap 50: optimism
    // beyond half a pawn adds nothing, and the score term is worth at most
    // half a ply, so depth decides and the score only breaks near-ties.
    VoteBase = "VoteBase", 100, 20, 300, 10;
    VoteCap = "VoteCap", 50, 0, 200, 10;
    // Feature switches for ablation tests (1 = on, 0 = off). Step 0 keeps them out of
    // tune-spec; OpenBench builds advertise them, so a test can set e.g. UseProbcut=0.
    UseTtCut = "UseTtCut", 1, 0, 1, 0;
    UseRfp = "UseRfp", 1, 0, 1, 0;
    UseRazor = "UseRazor", 1, 0, 1, 0;
    // No razoring while alpha is a mate score.
    UseRazorMateGuard = "UseRazorMateGuard", 1, 0, 1, 0;
    UseNmp = "UseNmp", 1, 0, 1, 0;
    UseProbcut = "UseProbcut", 1, 0, 1, 0;
    UseIir = "UseIir", 1, 0, 1, 0;
    UseLmp = "UseLmp", 1, 0, 1, 0;
    UseFut = "UseFut", 1, 0, 1, 0;
    UseFutHist = "UseFutHist", 1, 0, 1, 0;
    UseHistPrune = "UseHistPrune", 1, 0, 1, 0;
    UseSeeQuiet = "UseSeeQuiet", 1, 0, 1, 0;
    UseSeeHist = "UseSeeHist", 1, 0, 1, 0;
    UseSeeNoisy = "UseSeeNoisy", 1, 0, 1, 0;
    // Shift GoodCaptureSee by -capt_hist / CapSeeDiv when classifying good vs losing captures.
    UseCapSeeHist = "UseCapSeeHist", 1, 0, 1, 0;
    UseSe = "UseSe", 1, 0, 1, 0;
    UseSeDoubleExt = "UseSeDoubleExt", 1, 0, 1, 0;
    UseSeNegExt = "UseSeNegExt", 1, 0, 1, 0;
    UseSeNeg2 = "UseSeNeg2", 1, 0, 1, 0;
    UseLmr = "UseLmr", 1, 0, 1, 0;
    UseLmrCutNoTt = "UseLmrCutNoTt", 1, 0, 1, 0;
    UseLmrDeeper = "UseLmrDeeper", 1, 0, 1, 0;
    UseTtPv = "UseTtPv", 1, 0, 1, 0;
    UseTtPvKeep = "UseTtPvKeep", 1, 0, 1, 0;
    UseQsSee = "UseQsSee", 1, 0, 1, 0;
    // SEE leaves pieces pinned to their king out of the exchange while
    // the pinner stands.
    UsePinSee = "UsePinSee", 1, 0, 1, 0;
    UseQsEvasionLimit = "UseQsEvasionLimit", 1, 0, 1, 0;
    UseCorrHist = "UseCorrHist", 1, 0, 1, 0;
    UseAsp = "UseAsp", 1, 0, 1, 0;
    // Soft time limit scaled by best-move node share and stability (0: plain soft limit).
    UseTm = "UseTm", 1, 0, 1, 0;
    // Don't start a depth predicted (elapsed x last branching factor) to end past
    // TmFinishPct% of the hard limit: it would be cut off anyway.
    UseTmFinish = "UseTmFinish", 0, 0, 1, 0;
    // Extend the soft target by TmFailLow% per root aspiration fail-low in the
    // last depth (up to 3): the best line just got worse, so look harder.
    UseTmFailLow = "UseTmFailLow", 1, 0, 1, 0;
    // Extend the soft target when the score drops between depths.
    UseTmScore = "UseTmScore", 0, 0, 1, 0;
    // 1: the fail-low and score-drop extensions count once (the larger of the
    // two) instead of multiplying: they mostly fire on the same moves.
    UseTmExtMax = "UseTmExtMax", 0, 0, 1, 0;
    // Budget feedback: scale the soft limit by 1 / (running average of our own
    // clock spend / base soft limit), between 1 and TmFeedMax/100. Spends the
    // time ponder hits would otherwise leave unused. Only in games where the
    // GUI ponders (without pondering spend already meets the budget).
    UseTmFeed = "UseTmFeed", 1, 0, 1, 0;
    UseKillers = "UseKillers", 1, 0, 1, 0;
    // Quiet history split by whether the moving piece is attacked.
    UseThreatHist = "UseThreatHist", 1, 0, 1, 0;
    // ... and by whether the square it goes to is attacked.
    UseThreatHist2 = "UseThreatHist2", 1, 0, 1, 0;
    UseCheckOrder = "UseCheckOrder", 1, 0, 1, 0;
    UseGainHist = "UseGainHist", 1, 0, 1, 0;
    UseGainHistPrune = "UseGainHistPrune", 1, 0, 1, 0;
    // Correction history: incremental updates toward zero residual (1) or the
    // old average toward the residual (0).
    UseCorrIncr = "UseCorrIncr", 1, 0, 1, 0;
    // Continuation correction history (the previous move's piece-square).
    UseCorrCont = "UseCorrCont", 1, 0, 1, 0;
    UseCorrCont2 = "UseCorrCont2", 1, 0, 1, 0;
    // Quadratic depth weighting for correction-history updates: dampens
    // shallow leaf noise and gives deeper searches proportionally more weight.
    UseCorrQuad = "UseCorrQuad", 1, 0, 1, 0;
    // LMR by the child's static eval: one ply less for a move whose child eval
    // (mover's view) is at least alpha - CevLmrMargin, one more below
    // alpha - CevLmrMore.
    UseCevLmr = "UseCevLmr", 1, 0, 1, 0;
    UseCevLess2 = "UseCevLess2", 1, 0, 1, 0;
    // In-search draws (repetition, fifty moves, insufficient material) score
    // +1 or -1 cp by node-count parity instead of exactly 0.
    UseDrawJitter = "UseDrawJitter", 1, 0, 1, 0;
    UseBsaLmr = "UseBsaLmr", 1, 0, 1, 0;
    UseRfpPidx = "UseRfpPidx", 0, 0, 1, 0;
    UseUncRfp = "UseUncRfp", 1, 0, 1, 0;
    UseCorrUndamped = "UseCorrUndamped", 1, 0, 1, 0;
    UseHorizonExt = "UseHorizonExt", 1, 0, 1, 0;
    // No null-move pruning at a node whose beta is a draw score (0, or +-1
    // with UseDrawJitter): the side to move would claim the draw.
    UseNmpDrawGuard = "UseNmpDrawGuard", 1, 0, 1, 0;
    // Negative extension (-1) for a non-singular TT move at an expected cut
    // node even when tt_score < beta.
    UseSeCutNeg1 = "UseSeCutNeg1", 1, 0, 1, 0;
    // Extra negative extension (-1) when a non-singular verification also had
    // sbeta >= beta (another move already beat beta at half depth).
    UseSeSbetaNeg = "UseSeSbetaNeg", 1, 0, 1, 0;
    // Clamp the net RFP margin at or above RfpMinMargin.
    UseRfpMinMargin = "UseRfpMinMargin", 1, 0, 1, 0;
    // Extra history bonus depth at a beta cutoff whose eval was <= alpha:
    // the alpha the node started with (UseLowEvalOrig), or else the cutoff score.
    UseHistLowEval = "UseHistLowEval", 1, 0, 1, 0;
    // Coupled residual gravity on continuation-history updates: main history
    // keeps its own gravity while cont1/2/4 use the combined quiet_history sum.
    UseContCoupledGrav = "UseContCoupledGrav", 1, 0, 1, 0;
    UseLowEvalOrig = "UseLowEvalOrig", 1, 0, 1, 0;
    // Extra RFP margin when the opponent's last move improved their static eval.
    UseRfpOppImp = "UseRfpOppImp", 1, 0, 1, 0;
    // After an aspiration fail-high the root is searched one ply shallower
    // per fail-high in a row (at most AspFhMax plies), back at full depth
    // after a fail-low: the fail-high already names the move, and the
    // repeat only has to place its score.
    AspFhMax = "AspFhMax", 3, 0, 6, 1;
    UseAspFhShallow = "UseAspFhShallow", 1, 0, 1, 0;
    // At a PV node, a later move that beat alpha in its null-window search
    // gets its full-window search one ply shallower, from depth PvFhDepth.
    PvFhDepth = "PvFhDepth", 6, 2, 20, 1;
    UsePvFhShallow = "UsePvFhShallow", 1, 0, 1, 0;
    // The log-shaped LMR table flattens out at high depth, while reduced
    // searches there beat alpha ever more rarely: one more ply of reduction
    // for every LmrDeepDiv plies of depth above LmrDeepStart, below the root.
    LmrDeepStart = "LmrDeepStart", 10, 6, 20, 1;
    LmrDeepDiv = "LmrDeepDiv", 4, 2, 10, 1;
    UseLmrDeep = "UseLmrDeep", 1, 0, 1, 0;
}

/// A feature switch (a step-0 parameter) is on.
#[inline(always)]
pub fn on(p: P) -> bool {
    tp(p) != 0
}

/// The parameter's UCI name, if `name` (any case) is one.
pub fn find(name: &str) -> Option<&'static str> {
    unsafe { (*addr_of!(PARAMS)).iter().find(|p| p.name.eq_ignore_ascii_case(name)).map(|p| p.name) }
}

/// Sets a parameter by UCI name; false if there is none or (without `tune`)
/// parameters are constants.
pub fn set(name: &str, v: i32) -> bool {
    if !cfg!(feature = "tune") {
        return false;
    }
    unsafe {
        for p in (*addr_of_mut!(PARAMS)).iter_mut() {
            if p.name.eq_ignore_ascii_case(name) {
                p.val = v.clamp(p.min, p.max);
                return true;
            }
        }
    }
    false
}

pub fn print_options() {
    unsafe {
        for p in (*addr_of!(PARAMS)).iter() {
            println!("option name {} type spin default {} min {} max {}", p.name, p.val, p.min, p.max);
        }
    }
}

/// SPSA parameter list in OpenBench's input format: name, int, default, min, max, c_end, r_end.
pub fn print_spec() {
    unsafe {
        for p in (*addr_of!(PARAMS)).iter().filter(|p| p.step > 0) {
            println!("{}, int, {}, {}, {}, {}, 0.002", p.name, p.val, p.min, p.max, p.step);
        }
    }
}
