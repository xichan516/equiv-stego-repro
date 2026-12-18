# Reproduction package

Equivalence-substitution text steganography with keyed synchronization and an
auditable decision rule (major-revision version, Computers & Security).

## Layout

| Path | Content |
|---|---|
| `code/` | codec, CLI (`cli.py`), manifest |
| `prototype/` | experiment scripts (fixed seeds), `tds/` library, `results/` (35 result files: every table number in the paper traces back here) |
| `corpus/`, `corpus_ja_ru/`, `corpus_zim_defr/` | public-domain corpora (EPUB, JA/RU books, DE/FR ZIM snapshots) |
| `neural_lm/` | neural-LM and generative-baseline studies (E28/E29) |
| `paper/en/paper.tex` | submitted manuscript source (elsarticle, 12 tables), traced by `cli.py check` |

## Setup

```
pip install -r prototype/requirements.txt
```

## Reproduce

```
python code/cli.py selftest   # six real-text instances of Table 5
python code/cli.py export     # rebuild result tables and figures
python code/cli.py verify     # re-run E1-E20 and check result-file hashes
python code/cli.py check      # trace every table number to its experiment output
python prototype/run_detector_study.py   # trained steganalysis (E31, Table 10 of the manuscript)
python prototype/audit_multilingual_study.py
```

### Selftest semantics

`cli.py selftest` re-runs the six Table-5 instances on the bundled public
corpora. Each runnable case must round-trip (`decode=ok`, tag `OK` or
`RT-OK`). The counts of Table 5 were recorded on the author's corpora and are
archived in `prototype/results/`, so count equality (tag `OK`) holds there.
The two Chinese long-message cases need the extended equivalence classes
(4205 slots); on the six basic function-word pairs (307 slots) they are
reported `[SKIP]` by design.

## Neural-LM studies (optional, needs a GPU)

```
set LLAMA_BIN=<llama.cpp build directory>
set SPARK_GGUF=<Spark-X2.6-4B Q4_K_M .gguf>
python neural_lm/run_neural_lm_llamacpp.py
```

## Large corpus not included

The 109 MB world-literature ZIM is not committed; download it from the
publisher and verify:

```
sha256 = b17e9059b01048ab1c9a056fe614b6dcecd84037344675c10e3448add0895a5b
```

## Notes

Packaging: no absolute local paths and no personal model-cache references;
all scripts locate the repository root from their own file path. The
manuscript source under `paper/en/` and the repository are public, matching
the single-anonymized review of Computers & Security; the author list is
retained in `paper/en/paper.tex`.
