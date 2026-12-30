# Native core preparation

Goal: keep the design, make carving/tracing fast in a compiled language.
Python stays as the entrance (name entry, documents, menu); the core
that carves and traces moves to C or Rust.

## What moves
- link storage: word id -> adjacency list (neighbor id, strength)
- carve: relative strength update over pairs
- trace: candidates from adjacency of input tokens, ranked
- tendency window co-activation

## What stays in Python
- name anchor / name entry registration
- documents loading, tokenizing with symbols
- DSG cycle, adjudication, dialogue procedure
- state file reading/writing (foundation.json for now)

## Data shape for the core
- words: id table, string <-> id, symbols included as words
- links: sorted adjacency, strength as float
- input: token ids; output: ranked candidate ids

## Steps when it works
1. adjacency index in Python first, measure reply trace time
2. same interface in C (single file, no dependencies) or Rust
3. binary state format beside foundation.json
4. automatic learning and dialogue call the core
