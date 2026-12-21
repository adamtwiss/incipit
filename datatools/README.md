# Incipit datatools

Converts Incipit's training data to [viriformat](https://github.com/cosmobobak/viriformat), the format used for NNUE training, and trained networks to Incipit's network format ([docs/net-format.md](../docs/net-format.md)).

```
cargo build --release
datatools pgn <out.vf> <in.pgn | -> ...     # OpenBench datagen PGNs
datatools bin <out_dir> <in.bin> ...        # the engine's old datagen .bin files
datatools stats <file.vf> ...               # count games and positions
datatools net <bullet|raw> <in> <out_dir> --hidden N [options]   # network -> Incipit format
datatools net-info <file.nnue> ...          # show a network's header
```

`datatools net` reads Bullet's `quantised.bin` (`bullet`) or the engine's old headerless nets (`raw`) and writes `<out_dir>/net-XXXXXXXX.nnue`, named by its SHA-256 as usual. Options: `--king-buckets` (32 or 64 comma-separated entries), `--mirror`, `--output-buckets N` (default 8), `--activation screlu|crelu|pairwise`, `--qa`/`--qb`/`--scale` (default 255/64/400; with `--l1`, QB is the hidden layer's int8 weight scale and defaults to 128, the only scale the trainer saves), and `--description` to record the training run. Hidden-layer nets (Bullet source only): `--l1 N` (8 or 16 neurons), `--l1-shared`, `--l2 N` (a second, f32 layer), `--l1-dual` (the second layer takes SCReLU and CReLU of the first; needs `--l2`), `--l1-skip` (last neuron linear to the output; needs `--l2`), `--l1-lin N` (pre-activation readout of the first N neurons), `--l1-shift S` (input shift, default the smallest that fits 0..127), `--permute FILE` (feature-transformer neuron order from the engine's `l1perm`). See `docs/net-format.md` in the engine repo for the layouts.

OpenBench PGN archives hold bzip2-compressed shards, so pipe them in, one `bzcat` per shard (given several files, it stops at the first damaged one and drops the rest):
`tar xf 1234.pgn.tar && for f in *.pgn.bz2; do bzcat "$f" || echo "damaged: $f" >&2; echo; done | datatools pgn 1234.vf -`

* **PGNs**: each game becomes one viriformat game. Games that ended by accident (`Termination` abandoned, time forfeit, illegal move or unterminated) or whose result tag and final token disagree are skipped and counted. Scores are converted to white-relative centipawns; mate scores and unscored moves are written as 32767 so trainers' eval filters drop them.
* **Old `.bin` files** only stored positions that weren't in check and whose best move was quiet, without the moves between them. Games are rebuilt by searching for the missing moves (up to 7 plies); positions in between get the 32767 "don't train" score. About 98.8% of records are kept; the rest are the last records of chains that couldn't be continued.

The board code is the engine's own (`engine/src/attacks.rs` and `position.rs`, included directly), so the tool needs no other crates; the bundled Fathom tablebase code needs a C compiler. The `viriformat` crate is used only in tests, to check our output against the reference reader:

```
cargo test --release
DATATOOLS_CHECK=file.vf cargo test --release -- --ignored                   # decode a real file
DATATOOLS_BIN=x.bin DATATOOLS_VF=x.vf cargo test --release -- --ignored     # check a .bin conversion
```
