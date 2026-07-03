This document describes ongoing PhD work (as of 2026-07) on an adaptive tokenisation
scheme for byte-level language models. The research is unpublished and still in
progress — this is a snapshot of the idea and where it currently stands, not a final
result. It's included here to give a concrete sense of the systems/ML work behind my
applications, alongside `byte_patcher.py` and `entropy.py` in this folder.

# Case Study: Iso-Information Tokenisation — Adaptive Byte Patching for Byte-Level LMs

**The problem.** Standard subword tokenisers (BPE) spend a roughly fixed number of
tokens per chunk of text regardless of how much information that chunk actually
carries — "the" and "defenestration" cost tokens in proportion to their typographic
length, not their surprisal. That mismatch caps how much a fixed-size token embedding
or a fixed-size compressed representation can usefully hold: some tokens are padded
with redundancy, others are overloaded. For a longer-term goal — shrinking sequence
length (and so KV-cache size) by patching text into much longer units before a
downstream model ever sees them — a length-based or typographic patching rule doesn't
work, because a run of predictable bytes and a run of surprising bytes need very
different patch lengths to carry a *comparable* amount of information.

**The approach.** Rather than patching on a fixed byte count or a hand-tuned heuristic,
I train a small byte-level language model (`EntropyModel` — a Mamba-2 backbone reading
raw UTF-8 bytes) whose per-byte loss is a direct, model-internal measure of how
surprising each byte is. A patcher (`segment_bytes` in `byte_patcher.py`) then walks
the resulting entropy stream and accumulates a running information budget per patch:
each candidate cut point is scored as

```
score(t) = entropy_at_cut(t) × σ((cumulative_surprisal(t) + x0 − max_surprise) / w)
```

— entropy at the candidate boundary, gated by a sigmoid that turns on as the patch's
running surprisal approaches a target budget (`max_surprise`, e.g. 16 or 32 bits). The
`x0`/`w` pair sets how far below the budget the gate starts opening and how sharply;
these were chosen via a Pareto sweep over patch-statistic trade-offs (information-content
variance vs. entropy-at-cut) computed directly from the trained entropy model, with no
downstream training required to pick them. The result is a patcher that produces much
longer patches over predictable text and shorter ones over surprising text, each
carrying roughly the same amount of information — "iso-information" patches, in place
of fixed-length tokens.

Those variable-length, information-matched patches are then compressed by an
autoencoder (bidirectional Mamba-2 encoder → FSQ quantisation bottleneck → Mamba-2
decoder, not included in this folder) into a fixed-size code — the actual mechanism by
which a longer patch translates into a shorter downstream sequence.

**Where it stands.** The entropy model (100M parameters, trained on Isambard) reaches
about 0.96 bits-per-byte on held-out educational web text. The most ambitious
autoencoder tested compresses patches carrying roughly 28 bits of information into a
single latent code — against the roughly 4.5 bits a typical BPE token carries — a
substantially higher information density per unit. The current phase of the project is
built around a NeurIPS-workshop-scale set of experiments isolating *why* the longer
patches work: in particular, a matched-length control patcher (same mean patch length,
but without the information-budget regularisation) to check the gain comes from
matching information content rather than from patch length alone.

**What this demonstrates:** framing a systems problem (sequence-length reduction) in
terms of an information-theoretic quantity rather than a typographic one; building the
supporting infrastructure end to end (byte-level LM, a numba-accelerated patcher,
FSQ autoencoder) rather than depending on an existing tokeniser; and choosing
patcher hyperparameters from a principled, training-free sweep instead of manual
tuning.
