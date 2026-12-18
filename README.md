# Dodo

Dodo is a UCI chess engine written from scratch in C++. It has its own search, its own NNUE evaluation and its own trainer. The network is trained on Dodo's own self-play games plus Leela Chess Zero training data (see *Data* below). The engine contains no code from Stockfish or other engines, except the Fathom library for Syzygy tablebases (MIT).

## Strength

Gauntlet against Stockfish 19 at `UCI_LimitStrength=true`, `UCI_Elo=3100`, 20s+0.2s, 8-move openings, both colours.

| Version | Games | Result | Elo vs SF@3100 |
|---|---|---|---|
| 1.8 | 600 | +254 −134 =212 (60.0%) | **+70 ± 22** |
| 1.5 | 600 | +188 −188 =224 (50.0%) | **0 ± 21** |
| 1.4 | 300 | +101 −102 =97 (49.8%) | −1 ± 32 |

So on the Stockfish `UCI_Elo` scale Dodo 1.8 plays at about **3170**. This scale is not the same as CCRL ratings.

## Features

- **Board.** Bitboards with magic attacks.
- **Search:**
  - PVS with aspiration windows and a transposition table.
  - Null move, reverse futility, razoring and futility pruning.
  - Late move pruning and LMR.
  - SEE pruning.
  - Singular extensions with multicut.
  - Internal iterative reduction.
  - Killer, counter, history, continuation and capture history.
  - Correction history.
  - ProbCut, quiet-move SEE pruning, cutoff-count reductions.
  - Lazy SMP (`Threads`).
- **Evaluation.** NNUE `(768 → 512) × 2 → SCReLU → 8 output buckets`, AVX2. The network is embedded in the binary.
- **Tuning.** Search parameters were tuned with SPSA (24,000 games); see `src/search_params_tuned.h`.
- **Endgames.** Syzygy tablebase probing at the root and in search (`SyzygyPath`).

## Building

You need g++ with C++17 support (MinGW-w64 on Windows) and a CPU with AVX2.

```
make                               # Windows: mingw32-make
make EXE=dodo                      # Linux
make EXE=dodo EVALFILE=other.nnue  # embed another network
```

## Bench

`dodo bench [depth]` (or `bench` at the UCI prompt) searches 8 fixed positions to depth 17 on one thread. The last line is `<nodes> nodes <nps> nps`, the format OpenBench reads. The node count is a signature of the search: any change to it means the search changed.

## UCI options

| Option | Default | Notes |
|---|---|---|
| Hash | 64 | MB |
| Threads | 1 | |
| Ponder | false | |
| EvalFile | `<embedded>` | path to another `.nnue` file, or `none` |
| SyzygyPath | `<empty>` | folder with Syzygy tablebase files |

## Data

Since version 1.8 the network is also trained on positions converted from the [Leela Chess Zero](https://lczero.org) test80 training data (storage.lczero.org), which is made available under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/).

## License

Dodo is released under the GNU General Public License v3.0 (see `LICENSE`). Fathom (`third_party/Fathom`) is under the MIT license; see its own `LICENSE` file.
