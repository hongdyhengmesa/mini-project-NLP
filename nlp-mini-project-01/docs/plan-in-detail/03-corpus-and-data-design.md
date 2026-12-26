# Corpus and data design

**Status:** Approved & Verified | **Sprint:** 24--30 December 2026 | **Submission:** 31 December 2026 | **Version:** 1.4

### MediaWiki API snapshot acquisition

Instead of downloading a 20+ GB compressed XML dump, `src/data/collector.py` collects **1,000** unique English Wikipedia articles deterministically via the official MediaWiki API (`https://en.wikipedia.org/w/api.php`):

- Query `generator=allpages` in namespace `0`, `gapfilterredir=nonredirects`, `gapminsize=4000`, `prop=extracts|revisions`, `explaintext=1`, `exintro=1`, `exsectionformat=plain`, `rvprop=ids|timestamp`, `gaplimit=20` across **20 deterministic alphabetical prefixes** (`A`–`P`, `R`, `S`, `T`, `W`; 50-article quota per prefix).
- Filter out disambiguation pages, `"List of ..."` titles, and texts with fewer than `min_chars=500` normalized characters.
- Deduplicate by numeric page ID and by SHA-256 of normalized text (Unicode NFC, whitespace collapsed, UTF-8).
- Sort the 1,000 eligible unique articles by numeric page ID and save each raw UTF-8 extract to `data/raw/<page_id>.txt` alongside `data/raw/manifest.json`.
- **Sampling disclosure:** Using `exintro=1` (lead-section prose) and `gapminsize=4000` across alphabetical prefixes yields clean, markup-free encyclopedic prose within ~4.5 minutes, while producing shorter per-article extracts than full article bodies; this limitation is disclosed in the final report.

### Frozen corpus archive structure and licensing

To guarantee **100% offline, byte-identical reproducibility** on fresh clones without committing 1,000 loose `.txt` files to Git, the verified raw text files are packaged into a versioned deterministic archive:

- **Archive:** `data/snapshots/corpus-v1.zip` (`637,971` bytes / `0.608 MB`, well under GitHub's 50 MB soft warning and 100 MB hard limit; allowlisted in `.gitignore` via `!data/snapshots/corpus-v1.zip`).
- **Archive checksum:** `data/snapshots/corpus-v1.zip.sha256` (`9658c1b089f26bf28bec8b0f6a4ff55f246f5214b5d3754ccd0119ec1a407e65`).
- **Deterministic construction:** Fixed UTC timestamp `(2026, 12, 25, 9, 20, 0)`, Unix permissions `0644`, `ZIP_DEFLATED` level 9, sorted member ordering (`ATTRIBUTION.txt` + 1,000 `<page_id>.txt` files).
- **Wikipedia licensing & attribution (CC BY-SA 4.0):** `ATTRIBUTION.txt` inside the archive documents the English Wikipedia source, Creative Commons Attribution-ShareAlike 4.0 International License (`https://creativecommons.org/licenses/by-sa/4.0/`), lead-prose extraction modification notice (`explaintext=1, exintro=1`), and points to `data/raw/manifest.json` for every article's page ID, title, revision ID, and permanent `https://en.wikipedia.org/w/index.php?oldid=<revision_id>` URL. The CC BY-SA 4.0 license applies to the corpus text snapshot independently of project code.

### Strict byte-identical restoration vs. revision-level network recovery

Two distinct restoration workflows are supported in `src/data/collector.py` and `main.py`:

1. **Byte-Identical Frozen Archive Recovery (DEFAULT — strict offline mode):**
   - Triggered automatically by `python main.py prepare` and `python main.py all`.
   - **Pass 1 (Existing local files):** Every existing `data/raw/<page_id>.txt` is checked strictly against `manifest.json` `raw_sha256`. Valid files are preserved without rewriting; corrupted files or previously reconstructed non-identical files (even with a sidecar file) raise `ValueError`.
   - **Pass 2 (Missing files):** Requires `data/snapshots/corpus-v1.zip` and `data/snapshots/corpus-v1.zip.sha256`. Verifies archive SHA-256, rejects corrupted ZIP bytes, duplicate entries, symlinks, absolute/nested/traversal paths, unexpected entries, missing required members, invalid UTF-8, and any member `raw_sha256` mismatch **before** writing to disk. Restores missing files atomically via temporary staging files and `os.replace`.
   - **Strict enforcement:** Never silently contacts Wikipedia or accepts non-byte-identical text. On a clean offline clone, this reproduces **1,000/1,000** `raw_sha256` checksums, `Vocab = 7,887`, `Test N = 38,803`, `R04 Val PP = 181.356468`, `LM1 Test PP = 135.185268`, and `LM2 Test PP = 168.494092` (exact numerical diff `0.0`).
2. **Revision-Level Network Recovery (EXPLICIT OPT-IN — `--allow-network-recovery`):**
   - Only runs when the frozen archive is absent **and** the operator explicitly passes `--allow-network-recovery`.
   - Queries MediaWiki by exact recorded `revision_id` (`revids=...`). Uses `prop=extracts` only if `lastrevid == revision_id` and `raw_sha256` matches; for pages edited after snapshot creation, refuses the newer extract and parses the exact historical revision via `action=parse&oldid=<revision_id>&section=0` (verifying `parse.revid == revision_id`).
   - **Measured difference vs. byte-identical baseline:** In a Dec 26 fresh-clone test where 14/1,000 pages had been edited since Dec 25, historical `oldid` HTML parsing introduced slight whitespace/template differences versus original `TextExtracts` output: Vocabulary `7,887 → 7,894` (`+0.0888%`), Test `N` `38,803 → 38,853` (`+0.1289%`), Val PP `181.356468 → 181.4239` (`+0.0372%`), LM1 Test PP `135.185268 → 134.6045` (`-0.4296%`), LM2 Test PP `168.494092 → 168.3488` (`-0.0862%`). The frozen ZIP archive eliminates this drift completely.

```mermaid
flowchart TD
    MAN["manifest.json (1,000 entries)"] --> CHK{"All raw/*.txt exist locally?"}
    CHK -- "Yes" --> VER["Strict raw_sha256 check (preserve valid; fail on mismatch)"]
    CHK -- "No" --> ARC{"Frozen corpus-v1.zip exists?"}
    ARC -- "Yes (Default Strict Offline)" --> SHA["Verify corpus-v1.zip.sha256"]
    SHA --> VAL["Validate ZIP safety, no duplicates, all member raw_sha256"]
    VAL --> STG["Atomic staged restore (0 network calls)"]
    ARC -- "No" --> OPT{"--allow-network-recovery passed?"}
    OPT -- "No (Strict Default)" --> ERR["Fail explicitly (FileNotFoundError)"]
    OPT -- "Yes (Optional Revision-Level Opt-In)" --> NET["Fetch exact revids / historical oldid (never latest)"]
    VER --> BASE["Strict Byte-Identical Baseline (1000/1000 SHA-256 -> Vocab 7,887, N=38,803, LM1 135.185268, LM2 168.494092)"]
    STG --> BASE
    NET --> REVOUT["Revision-Level Corpus (may differ slightly on edited pages; NOT guaranteed byte-identical)"]
```

### Article splitting, tokenization, and vocabulary

- **Deterministic 70/10/20 split:** Shuffle the 1,000 sorted articles with `random.Random(42)` → `700` train / `100` validation / `200` test. Assert strict disjointness of article IDs before vocabulary fitting.
- **Tokenization:** Segment sentences with NLTK English Punkt (`punkt_tab`) and tokenize with `TreebankWordTokenizer` (lowercased, punctuation retained, literal reserved spellings escaped). Both corpus preprocessing (`tokenize_text`) and prompt preprocessing (`tokenize_prompt`) share this exact pipeline so multi-sentence prompts split punctuation consistently with training sentences.
- **Training-only vocabulary:** Fit lexical counts on training only (`min_freq=2`, cap `9,998` lexical slots + `<UNK>` + `</s>`; `<s>` is context-only), yielding `|V| = 7,887` prediction tokens and `9,508` training `<UNK>` occurrences (`7.32%`).
- **Unpadded export:** Export unpadded mapped sentences to `data/processed/{train,validation,test}.json`, prediction tokens to `data/vocabulary.json`, and statistics + artifact SHA-256 digests to `results/corpus_statistics.json`.

### Verified environment and remaining limitations

- **Verified environment (strict offline fresh clone):** `macOS-26.4.1-arm64`, `Python 3.15.3`, `nltk 3.10.4` (`punkt_tab`), `pytest 9.2.0`, `requests 2.34.2`, `streamlit 1.69.0`, `split_seed = 42`, `generation_seed = 42`.
- **Remaining limitations:**
  1. Strict byte-identical reproduction was verified on macOS arm64; cross-platform reproduction on Linux/Windows has not yet been independently executed.
  2. `requirements.txt` uses minimum version ranges (`>=`) for Streamlit Cloud Python compatibility; future major NLTK tokenizer changes could alter token counts unless pinned to `nltk==3.10.4`.
  3. LM1 provisional normalization remains pending instructor confirmation (unchanged in code).

## Revision history

- 2026-12-26 · v1.4 · Added versioned frozen corpus archive (`data/snapshots/corpus-v1.zip`), SHA-256 strict offline atomic restoration, explicit `--allow-network-recovery` distinction, CC BY-SA 4.0 attribution, corrected revision-level percentage deltas, and environment/limitation disclosures.
- 2026-12-26 · v1.3 · Replaced outdated 20+ GB XML dump plan with the MediaWiki API snapshot and revision-locked recovery workflow; documented shared prompt/training tokenization.
- 2026-12-24 · v1.2 · Specified selection, snapshot schema, tokenizer and reproducible UNK policy.
