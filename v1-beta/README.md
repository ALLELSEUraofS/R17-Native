# R17 1.0 beta

Clean rewrite of the current state (v0.9 direction), in Rust, std only.
No extra files, no external crates.

Direction kept:
- Subject / placement / chain / adjudication are the base.
- Meaning is placement, connection and chain movement, not the word.
- Learning is carving meaning links through interaction.
- Unknown concepts get a provisional place (formal = false), near names
  are coined by small changes, existing words can be marked shifted.
- Same notation arriving by a different path is separated by the board
  match history (direction / centroid / row transitions).
- Symbols are kept as nodes. CPU is the base; GPU is an optional
  accelerator hook (`--features gpu`), never exclusive.

## Run

```sh
cargo run --release -- --once "hello !"
cargo run --release -- --auto --epochs 1
cargo run --release -- --auto --start 1003
```

State: `state/foundation.json` (v0.9 state is read and converted).
Documents: `documents/` (UTF-8 text, recursive).
