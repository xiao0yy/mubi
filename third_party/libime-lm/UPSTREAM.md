# libime word language model

- Publisher: Fcitx / CSSlayer.
- Copyright: 2022–2026 CSSlayer <wengxt@gmail.com>.
- Resource license: LGPL-2.1-or-later, preserved in `LICENSE`.
- Upstream resource declaration: https://github.com/fcitx/libime/blob/master/REUSE.toml
- Upstream build recipe: https://github.com/fcitx/libime/blob/master/data/CMakeLists.txt
- Original source: https://download.fcitx-im.org/data/lm_sc.arpa-20260629.tar.zst
- Archive SHA-256: `06808333b9173e5374cf2cb5afc12d08f5625bf9abb536489cac376fc05f2e7f`.

The archive contains the original ARPA probabilities and backoff weights.
Mubi converts the source to a sorted, little-endian binary index using its own Rust converter;
the probabilities are not retrained or altered. The resulting `word-model.bin` is a separate
LGPL-2.1-or-later model resource. Mubi's decoder does not incorporate or link libime or KenLM code.

Reproduce from the complete original source using `build/prepare-resources` and
`build/compile-word-model.rs`. No evaluation answers or private user feedback enter this conversion.
Upstream does not enumerate all training corpora in this archive; do not claim known provenance
for every sentence in its original training data, or claim the model is an input-log frequency count.
