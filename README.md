# Dodo

Dodo is a UCI chess engine written from scratch in C++. It has its own search, its own NNUE evaluation and its own trainer. The network was trained only on Dodo's own self-play games. The engine contains no code from Stockfish or other engines, except the Fathom library for Syzygy tablebases (MIT).

## Strength

Gauntlet against Stockfish 19 at `UCI_LimitStrength=true`, `UCI_Elo=3100`, 20s+0.2s, 8-move openings, both colours.

| Version | Games | Result | Elo vs SF@3100 |
|---|---|---|---|
| 1.5 | 600 | +188 −188 =224 (50.0%) | **0 ± 21** |
| 1.4 | 300 | +101 −102 =97 (49.8%) | −1 ± 32 |

So on the Stockfish `UCI_Elo` scale Dodo 1.5 plays at about **3100**. This scale is not the same as CCRL ratings.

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
  - Lazy SMP (`Threads`).
- **Evaluation.** NNUE `(768 → 256) × 2 → SCReLU → 8 output buckets`, AVX2. The network is embedded in the binary.
- **Tuning.** Search parameters were tuned with SPSA (24,000 games); see `src/search_params.h`.
- **Endgames.** Syzygy tablebase probing at the root and in search (`SyzygyPath`).

## Building

You need g++ with C++17 support (MinGW-w64 on Windows) and a CPU with AVX2.

```
make            # Windows: mingw32-make
make EXE=dodo   # Linux
```

## UCI options

| Option | Default | Notes |
|---|---|---|
| Hash | 64 | MB |
| Threads | 1 | |
| Ponder | false | |
| EvalFile | `<embedded>` | path to another `.nnue` file, or `none` |
| SyzygyPath | `<empty>` | folder with Syzygy tablebase files |

## License

Dodo is released under the GNU General Public License v3.0 (see `LICENSE`). Fathom (`third_party/Fathom`) is under the MIT license; see its own `LICENSE` file.
