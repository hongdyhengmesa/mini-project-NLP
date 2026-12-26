# Step-by-Step Testing & Verification Guide

**Project:** Statistical Text Generation Using 4-gram Language Models (I5GIC — NLP Mini Project 1)  
**Purpose:** A practical, step-by-step guide to running every automated test, verifying the full 1,000-article Wikipedia pipeline, and handling live testing during teacher evaluation.

---

## 0. Environment Check (Do This First)

Open a terminal and navigate to the project root:

```bash
cd /Users/dyhengmesa/Documents/project-year5/mini-project-NLP/nlp-mini-project-01
source .venv/bin/activate
```

Verify Python, `pytest`, and NLTK are ready:

```bash
python --version
python -m pytest --version
python -c "from src.data.preprocessing import ensure_nltk_punkt; ensure_nltk_punkt(); print('NLTK punkt_tab OK')"
```

**Expected output:**
- `Python 3.15.3`
- `pytest 9.2.0`
- `NLTK punkt_tab OK`

*(If running on a brand-new machine without `.venv`, create it first:)*
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader -d .venv/nltk_data punkt_tab
```

---

## 1. Part 1 — Automated Test Suite (`pytest`)

The project includes **29 automated tests** across 6 test files (plus shared mathematical fixtures in `tests/conftest.py`).

### Run Everything at Once
```bash
python -m pytest -v
```
**Expected result:** `29 passed` (runs in under 0.3 seconds).

---

### Run & Understand Each Test Module Step by Step

#### Test 1A: Preprocessing, Splitting & Leakage Prevention (`R02`, `R03`)
```bash
python -m pytest tests/test_preprocessing.py -v
```
**What it tests and why it matters:**
- `test_split_articles_disjoint_and_deterministic` — Verifies the 70/10/20 split produces **zero overlapping article IDs** across train/validation/test and gives the exact same split every time with `seed=42`.
- `test_split_articles_deduplicates_id_and_text` — Verifies duplicate article IDs or duplicate normalized texts are removed *before* splitting so the same content cannot leak across splits.
- `test_vocabulary_training_only_and_positive_unk` — Injects a word that appears **only in the test split** and proves it never enters the vocabulary (it maps to `<UNK>`), `<s>` is never in the prediction vocabulary, and training has `<UNK>` count `> 0`.
- `test_build_vocabulary_forces_unk_when_all_frequent` — Even if every training word has frequency $\ge 2$, the lowest-ranked type is withheld so `<UNK>` still receives positive training count.
- `test_escape_reserved_literal_tokens` — Ensures literal text containing `<s>`, `</s>`, or `<UNK>` is escaped before mapping so it cannot corrupt control markers.
- `test_tokenize_prompt_maps_oov_to_unk` & `test_empty_corpus_raises` — Verifies prompt tokenization, OOV mapping to `<UNK>`, and error handling on empty input.

---

#### Test 1B: Shared 1–4 Gram Counts & MLE (`R04`)
```bash
python -m pytest tests/test_ngram.py -v
```
Uses the hand-calculated toy corpus from `docs/mathematics/02-mathematical-test-cases.md`:
`i am sam`, `sam i am`, `sam i like`, `sam i do like`, `do i like sam`.

**What it tests:**
- `test_sam_fixture_hand_counts_and_mle` — Verifies exact counts and MLEs:
  - $C(\text{sam}) = 5$, $C(\text{sam}, \text{i}) = 3$, $C(\text{i}, \text{am}) = 2$, $C(\text{</s>}) = 5$, total targets $= 22$.
  - $P_{\text{MLE}}(\text{i} \mid \text{sam}) = 3/5$, $P_{\text{MLE}}(\text{am} \mid \text{i}) = 2/5$.
- `test_no_cross_sentence_ngrams_and_no_bos_targets` — Sentence 1 ends with `sam` and sentence 2 starts with `sam`, yet $C(\text{sam}, \text{sam}) = 0$ (no cross-sentence bleeding). Also verifies `<s>` is never counted as a target and sentence starts use 3 `<s>` context tokens.
- `test_unseen_context_mle_is_zero` & `test_invalid_inputs_raise` — Unseen contexts return `0.0` (never divide by zero); invalid inputs raise `ValueError`.

---

#### Test 1C: LM1 Unsmoothed Backoff (`R05`)
```bash
python -m pytest tests/test_backoff.py -v
```
**What it tests:**
- `test_lm1_worked_example_provisional_normalization` — Trains on the single sentence `a b` (prediction vocabulary `a, b, </s>`). At context `(<s>, <s>, a)`:
  - Raw backoff scores: $s(b)=1$, $s(a)=1/3$, $s(\text{</s>})=1/3$, total raw mass $Z = 5/3$.
  - Provisional normalized probabilities: $(a, b, \text{</s>}) = (1/5,\ 3/5,\ 1/5)$ within `1e-9` through both `probability()` and `distribution()`.
- `test_lm1_zero_count_candidate_has_zero_mass_and_infinite_perplexity` — Adds a zero-count candidate `z` to the vocabulary and proves LM1 assigns it probability `0.0` (no add-$k$ smoothing enters LM1) and scoring a sentence with `z` yields `inf` perplexity.
- `test_lm1_raw_mode_flag` — Verifies `BackoffLM(counts, normalized=False)` returns raw scores `(1/3, 1.0, 1/3)` summing to `5/3`.
- `test_lm1_sparse_normalizer_matches_brute_force` — Proves our fast sparse $Z(h)$ normalizer matches brute-force summation over the entire vocabulary within `1e-12` and every distribution sums to `1.0`.

---

#### Test 1D: LM2 Add-$k$ Smoothing, 4-Order Interpolation & Grid Search (`R06`, `R07`)
```bash
python -m pytest tests/test_interpolation.py -v
```
**What it tests:**
- `test_add_k_hand_calculated_fixtures` — Verifies exact hand-checked add-one formulas:
  - On `sam` corpus ($|V|=6, k=1$): $P_1(\text{i} \mid \text{sam}) = (3+1)/(5+6) = 4/11$; unseen context $= 1/6$ for every token.
  - On `a b`, `a c` ($|V|=4, k=1$): $P_1(b \mid a) = (1+1)/(2+4) = 2/6$.
- `test_lm2_interpolation_exact_formula_and_normalization` — Confirms `probability(w, ctx)` equals the exact 4-order weighted sum $\sum_{j=1}^4 \lambda_j P_{j,k}(w \mid h_j)$, matches `distribution(ctx)[w]`, stays strictly positive, and sums to `1.0` within `1e-9`.
- `test_lm2_positive_mass_for_zero_count_vocab_item` — Even an unseen vocabulary item `z` receives strictly positive probability mass under add-$k$.
- `test_lm2_invalid_hyperparameters_raise` — Rejects $k \le 0$, negative weights, wrong weight count, or weights not summing to 1.
- `test_validation_grid_runner_logs_csv_and_picks_best` — Runs the tuning grid on a toy split, verifies CSV logging, and confirms deterministic best-run selection.

---

#### Test 1E: Perplexity Engine (`R08`)
```bash
python -m pytest tests/test_perplexity.py -v
```
**What it tests:**
- `test_perplexity_from_known_probabilities` — Confirms probabilities `[0.5, 0.25]` produce $\sqrt{8} \approx 2.828427125$, and any `0.0` probability yields `float('inf')`.
- `test_perplexity_matches_manual_calculation` — Matches manual $\exp(-\frac{1}{N}\sum \ln P)$ on `a b` including `</s>`.
- `test_identical_target_counts_for_lm1_and_lm2` — Verifies LM1 and LM2 evaluate on the exact same number of targets ($N=22$ on `sam`).
- `test_empty_evaluation_raises` — Raises `ValueError` on empty evaluation input.

---

#### Test 1F: Text Generator & End-to-End Integration (`R09`)
```bash
python -m pytest tests/test_generator.py -v
```
**What it tests:**
- `test_seeded_repeatability_for_both_models` — Same prompt + same seed produces byte-for-byte identical output for both LM1 and LM2.
- `test_empty_prompt_oov_and_stopping_rules` — Verifies empty prompt support, OOV prompt mapping to `<UNK>`, hiding `<s>`/`</s>` in display text, and stopping at `</s>` or `max_tokens`.
- `test_zero_mass_token_never_sampled_by_lm1` — Confirms a zero-count token `z` is never sampled across 25 seeds.
- `test_end_to_end_mini_pipeline_integration` — Runs the complete pipeline (`prepare` → `NGramCounts.fit` → `BackoffLM` & `InterpolatedLM` → `run_validation_grid` → `evaluate_perplexity` → `generate`) on synthetic articles from start to finish.

---

## 2. Part 2 — Step-by-Step Pipeline Verification (Real Wikipedia Data)

Run each stage of `main.py` in order to verify all reported numbers on the real 1,000-article English Wikipedia corpus (`enwiki-api-1000-v1`).

### Step 1: Verify Data Preparation & Checksums (`prepare`)
```bash
python main.py prepare
```
**What happens:** Reloads the frozen 1,000 Wikipedia articles from `data/raw/manifest.json`, verifies every raw file's SHA-256 checksum, splits 70/10/20 with `seed=42`, fits the training-only vocabulary, and exports `data/processed/{train,validation,test}.json`, `data/vocabulary.json`, and `results/corpus_statistics.json`.

**Expected numbers:**
- `Vocab size: 7887`
- `train`: `700` articles (`70.00%`), `5,366` sents, `129,956` words (`69.80%`), `UNK=9,508` (`7.32%`)
- `validation`: `100` articles (`10.00%`), `774` sents, `18,966` words (`10.19%`), `UNK=2,665` (`14.05%`)
- `test`: `200` articles (`20.00%`), `1,541` sents, `37,262` words (`20.01%`), `UNK=5,547` (`14.89%`)

*(Note: Do **not** pass `--force` unless you intentionally want to re-download 1,000 fresh articles from Wikipedia, which takes ~4 minutes and creates a new snapshot.)*

---

### Step 2: Fit Shared 1–4 Gram Counts (`train`)
```bash
python main.py train
```
**What happens:** Fits sparse 1–4 gram counts on `data/processed/train.json` ONLY, saves `data/counts.pkl`, and runs a smoke check of both models on 50 training sentences.

**Expected numbers:**
- `sentences: 5,366` | `total_targets: 135,322` | `vocab_size: 7,887`
- `distinct_1grams: 7,887` | `distinct_2grams: 58,202` | `distinct_3grams: 97,506` | `distinct_4grams: 114,588`

---

### Step 3: Run 25-Config Validation Tuning (`tune`)
```bash
python main.py tune
```
**What happens:** Evaluates all $5 \times 5 = 25$ combinations of $k \in \{0.01, 0.05, 0.1, 0.5, 1.0\}$ and $\lambda \in \{A, B, C, D, E\}$ on the validation split (`19,740` targets), writes `results/validation_results.csv`, and freezes the winner into `configs/config.json`.

**Expected winner:**
- `Best validation run: R04 | k=0.01 | lambda_D=(0.4, 0.3, 0.2, 0.1) | val_tokens=19,740 | val_PP=181.3565`

---

### Step 4: Final Held-Out Test Evaluation (`evaluate`)
```bash
python main.py evaluate
```
**What happens:** Evaluates LM1 and frozen LM2 on the exact same held-out test set (`data/processed/test.json`), asserts identical target counts, and writes `results/test_results.json`.

**Expected numbers:**
- `Identical test targets (N): 38,803`
- `LM1 (provisional_normalized_backoff) Test PP: 135.1853`
- `LM2 (k=0.01, lambdas=[0.4, 0.3, 0.2, 0.1]) Test PP: 168.4941`

---

### Step 5: Paired Text Generation (`generate`)
```bash
python main.py generate --save-samples
```
**What happens:** Runs LM1 and LM2 on the 5 configured prompts using paired deterministic seeds (`42`–`46`) and `max_tokens=50`, saving `results/generated_samples.txt`.

*(Shortcut: `python main.py all` runs Steps 1 through 5 sequentially in one command.)*

---

## 3. Part 3 — Live Teacher Testing Playbook

Use these commands during a live grading session or oral defense when your teacher tests your system interactively.

### A. Teacher Gives a Custom Prompt for Text Generation
```bash
python main.py generate --model both --prompt "TYPE TEACHER PROMPT HERE" --seed 42 --max-tokens 50
```
- Single model only: `--model lm1` or `--model lm2`.
- Empty prompt: `--prompt ""`.
- **Prove reproducibility:** Run the exact same command twice—both runs produce identical text.

### B. Teacher Gives a Custom Test Sentence or `.txt` File for Perplexity
- **Single sentence or paragraph:**
  ```bash
  python main.py evaluate --text "The United States is a country in North America."
  ```
- **Plain-text file provided by the teacher:**
  ```bash
  python main.py evaluate --text-file /path/to/teacher_test.txt
  ```
- **What to point out to the teacher:** The output displays the NLTK-tokenized & `<UNK>`-mapped tokens, the exact target count $N$ (word tokens + 1 `</s>` per sentence), and both LM1 and LM2 perplexities computed on identical tokens.

### C. Teacher Asks About Raw vs. Normalized LM1 Backoff
```bash
python main.py evaluate --text "The United States is a country in North America." --lm1-raw
```
- **Explanation:** Under raw unsmoothed backoff, fallback scores across all $v \in V$ sum to $> 1$ (improper probability distribution), making raw "perplexity" artificially low (`62.70` on the test set). Dividing by $Z(h) = \sum_{v \in V} s(v \mid h)$ restores a valid distribution summing to `1.0` (`135.19` on the test set), which is required for mathematically valid perplexity and sampling.

---

## 4. Quick Defense Q&A (What Teachers Commonly Ask)

1. **Why did LM1 (`135.19`) get lower test perplexity than LM2 (`168.49`)?**  
   Every token in $V$ (including `<UNK>` and `</s>`) appeared in training, so LM1 had `0` zero-probability tokens and kept sharp higher-order MLE ratios whenever contexts matched. In LM2, add-$k$ smoothing adds $k|V|$ pseudocounts to every denominator; with $|V|=7{,}887$, even $k=0.01$ adds `78.87` pseudocounts to sparse 3-gram/4-gram contexts (which often have real counts of 1–5), flattening them toward uniform $1/|V|$.
2. **Why did validation choose `k=0.01` and `lambda_D = (0.4, 0.3, 0.2, 0.1)`?**  
   Smaller $k$ reduces over-smoothing across the 7,887-word vocabulary, and putting more weight on unigrams/bigrams reduces the penalty from heavily smoothed, sparse 3-gram/4-gram contexts.
3. **How do you guarantee there is no test/validation data leakage?**  
   Articles are deduplicated and split **before** vocabulary fitting (`src/data/preprocessing.py`); the vocabulary and shared n-gram counts are fitted on `train.json` only; hyperparameters are tuned on `validation.json` only and frozen before `test.json` is scored; and `tests/test_preprocessing.py` explicitly tests that a test-only word never enters the vocabulary.
4. **Why is `<s>` excluded from the vocabulary while `</s>` is included?**  
   `<s>` is only a left-side context marker and is never predicted as a next token. `</s>` *is* predicted to model sentence endings and stop generation, so it is included in $V$ and counted in $N$ for perplexity.

---

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `command not found: pytest` or `ModuleNotFoundError: nltk` | `.venv` is not activated | Run `source .venv/bin/activate` (or call `.venv/bin/python ...`) |
| `LookupError: NLTK Punkt sentence tokenizer data not found` | Missing `punkt_tab` resource | Run `python -m nltk.downloader -d .venv/nltk_data punkt_tab` |
| `FileNotFoundError: data/processed/train.json` | Data preparation not run yet | Run `python main.py prepare` |
| `ValueError: Cannot evaluate perplexity on an empty sentence corpus` | Blank `--text ""` passed to `evaluate` | Pass at least one non-empty sentence |
