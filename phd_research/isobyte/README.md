Example code and a write-up from **isobyte**, my current PhD research project: an
adaptive, entropy-driven tokenisation scheme for byte-level language models. See the
case study below for the full picture — this is a small, hand-picked excerpt from a
much larger, private, in-progress research codebase.

- [Case Study: Iso-Information Tokenisation — Adaptive Byte Patching for Byte-Level LMs](case_study_iso_information_tokenisation.md)
  Why fixed-rate BPE tokens are a poor match for information content, and how an
  entropy model + budget-gated patcher produce longer, information-matched patches
  instead.

- [`entropy.py`](entropy.py) — the byte-level Mamba-2 entropy model. Its per-byte loss
  is the surprisal signal the patcher below scores cut points against. Not
  standalone-runnable (see its header note); included to show the model architecture
  and the document-boundary loss masking.

- [`byte_patcher.py`](byte_patcher.py) — the patcher itself: a numba-accelerated
  algorithm that walks the entropy stream and cuts patches once each has accumulated
  a target information budget. Standalone-runnable (numpy + numba only) — the
  `__main__` block at the bottom demonstrates it on a short string.
