# Word-decoder correction weights

`models/word-ranker.json` is trained by Mubi's Rust `quality::upgrade` using:

- The first 30 source sentences of `tests/fixtures/tiny-validation.jsonl`, including their three encodings;
- The six development correction cases in `tests/fixtures/candidate-regressions.jsonl`.

The first fixture derives from the GPL-3.0 evaluation data of chinese-ime-lm.
Its original source and attribution are in `tests/fixtures/NOTICE`; the GPL-3.0 license is
preserved here. These derived correction weights are distributed as a separate
GPL-3.0 model resource; Mubi's Rust implementation is licensed under MIT.
No private feedback file or document context is used to produce this resource.

Complete training/validation reconstruction is provided by `build/prepare-word-ranker.rs`
and `build/prepare-resources`. Source fixtures accompany the open-source repository.
Validation excludes training texts across every encoding, includes unrelated public
sentences, new domain sentences and commerce counterexamples, and checks recall and latency.
The source model, code table and mixture settings are fingerprint-bound.

The two user regression sentences becoming first candidates is a training result,
not independent proof. The separately reported 198-input validation is the generalization check.
