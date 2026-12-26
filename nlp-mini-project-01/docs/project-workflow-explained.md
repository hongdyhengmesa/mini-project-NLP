# Complete Project Workflow & How Everything Works

**Project:** Statistical Text Generation Using 4-gram Language Models (I5GIC — NLP Mini Project 1)  
**Purpose:** A clear, end-to-end explanation of the architecture, data flow, mathematics, and code modules so you can understand every part of the project and explain it confidently.

---

## 1. Big Picture: What Does This Project Do?

A **language model** predicts the probability of the next word $w_i$ given the previous words (its history/context).  
In a **4-gram language model** (Markov assumption of order 3), the model looks at the **last 3 tokens** $(w_{i-3}, w_{i-2}, w_{i-1})$ to predict $w_i$:

$$P(w_1, w_2, \dots, w_N) \approx \prod_{i=1}^{N} P(w_i \mid w_{i-3}, w_{i-2}, w_{i-1})$$

This project builds, evaluates, and compares **two** statistical 4-gram models trained on **1,000 English Wikipedia articles**:

1. **LM1 (Unsmoothed Backoff):** Uses exact observed frequencies (MLE) from the longest matching history (4-gram $\to$ 3-gram $\to$ 2-gram $\to$ unigram), normalized across the vocabulary (`provisional_normalized_backoff`).
2. **LM2 (Add-$k$ + 4-Order Linear Interpolation):** Smooths every order (1-gram through 4-gram) with add-$k$ pseudocounts and blends all four distributions using weights $(\lambda_1, \lambda_2, \lambda_3, \lambda_4)$ tuned strictly on a validation split.

Both models are compared fairly using **held-out test perplexity** on the exact same test tokens and by **generating text** from identical prompts and random seeds.

---

## 2. End-to-End Visual Workflow

```mermaid
flowchart TD
    A["1. Wikipedia MediaWiki API (src/data/collector.py)"] --> B["Frozen Snapshot: manifest.json + data/snapshots/corpus-v1.zip (.sha256)"]
    B --> CHK{"Strict Offline Restore (default)"}
    CHK --> C["2. Deduplicate & Split by Article (seed=42 -> 70/10/20)"]

    C --> T["Train Split (700 articles, 129,956 words)"]
    C --> V["Validation Split (100 articles, 18,966 words)"]
    C --> E["Test Split (200 articles, 37,262 words)"]

    T --> TOK_T["NLTK Punkt + Treebank Tokenize"]
    V --> TOK_V["NLTK Punkt + Treebank Tokenize"]
    E --> TOK_E["NLTK Punkt + Treebank Tokenize"]

    TOK_T --> VOC["Fit Vocabulary (Train ONLY: |V| = 7,887 incl. UNK & EOS)"]

    TOK_T --> MAP_T["Map Train -> data/processed/train.json"]
    VOC --> MAP_T
    TOK_V --> MAP_V["Map Validation -> data/processed/validation.json"]
    VOC --> MAP_V
    TOK_E --> MAP_E["Map Test -> data/processed/test.json"]
    VOC --> MAP_E

    MAP_T --> CNT["3. Shared 1-4 Gram Sparse Counts (135,322 targets -> counts.pkl)"]

    CNT --> LM1["4. LM1: Unsmoothed Backoff (src/models/backoff.py)"]
    CNT --> LM2["5. LM2: Add-k Interpolation (src/models/interpolation.py)"]

    LM2 --> TUNE["6a. Validation Grid Search (25 runs on 19,740 targets)"]
    MAP_V --> TUNE
    TUNE --> FREEZE["Freeze Best LM2 (Run R04: k=0.01, lambda_D, Val PP 181.36)"]

    LM1 --> EVAL["6b. Final Test Perplexity (Identical 38,803 test targets)"]
    FREEZE --> EVAL
    MAP_E --> EVAL
    EVAL --> RES["results/test_results.json (LM1 135.19 vs LM2 168.49)"]

    LM1 --> GEN["7. Shared Seeded Generator (Punkt + Treebank prompt parity)"]
    FREEZE --> GEN
    GEN --> SAMP["results/generated_samples.txt (5 paired prompts)"]
```

**Golden Rule of the Entire Pipeline (Zero Data Leakage):**
- **Training split** is the *only* data used to build the vocabulary and count n-grams.
- **Validation split** is the *only* data used to pick LM2's $(k, \lambda_1, \lambda_2, \lambda_3, \lambda_4)$.
- **Test split** is opened *only once at the very end* after everything is frozen.

---

## 3. Stage-by-Stage Explanation (How Each Module Works)

### Stage 1: Corpus Collection — `src/data/collector.py`
**Command:** `python main.py prepare`

1. **Fetching from Wikipedia:** Calls the official MediaWiki API (`https://en.wikipedia.org/w/api.php`) across 20 deterministic alphabetical prefixes (`A`–`W`, 50 articles per prefix = 1,000 articles).
   - Filters to real encyclopedic articles: `gapnamespace=0` (main articles), `gapfilterredir=nonredirects` (no redirect pages), `gapminsize=4000` (skips tiny stubs), `exintro=1` + `explaintext=1` (clean plain-text introductory prose with zero wiki markup).
   - Rejects disambiguation pages, `"List of ..."` pages, and texts shorter than `500` characters.
2. **Deduplication & Checksums:**
   - Computes two SHA-256 hashes per article: `raw_sha256` (exact UTF-8 text) and `normalized_sha256` (Unicode NFC + collapsed whitespace) to guarantee zero duplicate articles.
   - Saves each article to `data/raw/<page_id>.txt` and writes `data/raw/manifest.json` containing page ID, title, permanent revision URL (`?oldid=<revid>`), UTC timestamp, and checksums.
3. **Strict Offline Reproducibility Cache:** On existing workspaces, `python main.py prepare` verifies all 1,000 `data/raw/*.txt` files against `manifest.json` `raw_sha256` with zero network calls. On fresh clones (where `data/raw/*.txt` are absent), it atomically restores all 1,000 byte-identical files offline from `data/snapshots/corpus-v1.zip` after verifying `data/snapshots/corpus-v1.zip.sha256` and every member's `raw_sha256`. Revision-level MediaWiki API recovery is available only via explicit opt-in (`--allow-network-recovery`).

---

### Stage 2: Cleaning, Splitting & Vocabulary — `src/data/preprocessing.py`
**Command:** `python main.py prepare`

1. **Deterministic 70 / 10 / 20 Article Split (`split_articles`):**
   - Sorts all 1,000 unique articles by numeric page ID, then shuffles with an isolated `random.Random(42)`.
   - First `700` articles $\to$ **train**, next `100` $\to$ **validation**, last `200` $\to$ **test**.
   - Asserts strict disjointness: no article ID can ever appear in more than one split.
2. **Sentence Segmentation & Tokenization (`tokenize_text`):**
   - Normalizes Unicode (NFC), splits text into sentences using **NLTK English Punkt** (`punkt_tab`), and splits each sentence into tokens using **NLTK `TreebankWordTokenizer`**.
   - Converts all tokens to lowercase and keeps punctuation (e.g., `.`, `,`, `)`).
   - Escapes any literal text spelling of `<s>`, `</s>`, or `<UNK>` (prefixing `__lit__`) so real article text can never collide with control markers.
3. **Training-Only Vocabulary (`build_vocabulary`):**
   - Counts word frequencies on **training sentences only**.
   - Ranks words by descending frequency (ties broken alphabetically) and keeps words with frequency $\ge 2$ up to `9,998` lexical slots, reserving 2 slots for `<UNK>` and `</s>`.
   - On our 700 training articles, `7,885` words have frequency $\ge 2$, giving a prediction vocabulary of **$|V| = 7{,}887$** tokens (`7,885` lexical + `<UNK>` + `</s>`).
   - **Important:** `<s>` (start-of-sentence) is **context-only** and is **never** in the prediction vocabulary $V$.
   - **Positive `<UNK>` guarantee:** Words with frequency 1 in training (plus any word unseen in training) map to `<UNK>`. In our training set, `9,508` tokens (`7.32%`) map to `<UNK>`, so both models learn real probabilities for `<UNK>`.
4. **Exporting Unpadded Splits (`export_prepared_bundle`):**
   - Maps all three splits using the same frozen training vocabulary and writes `data/processed/{train,validation,test}.json`, `data/vocabulary.json`, and `results/corpus_statistics.json`.
   - Sentences are stored **unpadded** so padding is performed cleanly in one place (Stages 3 and 6) and never accidentally doubled.

---

### Stage 3: Shared 1–4 Gram Count Engine — `src/models/ngram.py`
**Command:** `python main.py train`

Both LM1 and LM2 read from the exact same immutable `NGramCounts` object saved in `data/counts.pkl`.

1. **How Sentence Padding Works:**
   For each unpadded training sentence like `["i", "am", "sam"]`, `NGramCounts.fit()` pads it once with 3 `<s>` tokens on the left and 1 `</s>` token on the right:
   ```text
   <s>  <s>  <s>  i  am  sam  </s>
   ```
   Then, for every **target token** (each word + `</s>`, never `<s>`), it increments counts for all 4 suffix orders (1-gram, 2-gram, 3-gram, 4-gram):

   | Target $w$ | 1-gram ctx `()` | 2-gram ctx | 3-gram ctx | 4-gram ctx |
   |---|---|---|---|---|
   | `i` | `()` | `("<s>",)` | `("<s>", "<s>")` | `("<s>", "<s>", "<s>")` |
   | `am` | `()` | `("i",)` | `("<s>", "i")` | `("<s>", "<s>", "i")` |
   | `sam` | `()` | `("am",)` | `("i", "am")` | `("<s>", "i", "am")` |
   | `</s>` | `()` | `("sam",)` | `("am", "sam")` | `("i", "am", "sam")` |

   - Because each sentence is padded independently, **no n-gram ever crosses from the end of one sentence into the start of the next**.
2. **Sparse Storage:**
   - Instead of an impossible $|V|^4 \approx 3.8 \times 10^{15}$ dense matrix, `NGramCounts` stores only **observed** `(context, target)` pairs in `dict[tuple[str, ...], Counter[str]]` plus cached context denominators `dict[tuple[str, ...], int]`.
   - On our 700 training articles (`5,366` sentences, `135,322` prediction targets):
     - `7,887` distinct 1-grams, `58,202` distinct 2-grams, `97,506` distinct 3-grams, `114,588` distinct 4-grams.
   - Computes MLE as $P_{\text{MLE}}(w \mid h) = C(h, w) / C(h)$ (returning `0.0` if $C(h) = 0$).

---

### Stage 4: LM1 — Unsmoothed 4-gram Backoff — `src/models/backoff.py`
**Class:** `BackoffLM(counts, normalized=True)`

1. **Recursive Suffix Fallback (`raw_score`):**
   Given a 3-token context $h = (w_{i-3}, w_{i-2}, w_{i-1})$ and a candidate word $w \in V$:
   - Check 4-gram context $(w_{i-3}, w_{i-2}, w_{i-1})$: if $C(h_4, w) > 0$, return $C(h_4, w) / C(h_4)$.
   - Else back off to 3-gram $(w_{i-2}, w_{i-1})$: if $C(h_3, w) > 0$, return $C(h_3, w) / C(h_3)$.
   - Else back off to 2-gram $(w_{i-1},)$: if $C(h_2, w) > 0$, return $C(h_2, w) / C(h_2)$.
   - Else back off to unigram $()$: if $C(w) > 0$, return $C(w) / N_{\text{train}}$.
   - Else (word never seen in training): return `0.0` (no add-$k$ smoothing).

2. **Why Provisional Normalization Is Needed:**
   Suppose the corpus is just `"a b"` ($V = \{\text{a}, \text{b}, \text{</s>}\}$). At context `(<s>, <s>, a)`:
   - `b` is observed after `a` $\implies$ raw score $s(b) = 1/1 = 1.0$.
   - `a` and `</s>` are unseen after `a`, so both fall back to unigram $\implies s(a) = 1/3,\ s(\text{</s>}) = 1/3$.
   - Raw sum $Z = 1 + 1/3 + 1/3 = 5/3 \ne 1$! That is **not** a valid probability distribution.
   - **Provisional Normalized Backoff** divides by $Z(h) = \sum_{v \in V} s(v \mid h)$:
     $$P_{\text{LM1}}(w \mid h) = \frac{s(w \mid h)}{Z(h)} \implies \left(\frac{1}{5},\ \frac{3}{5},\ \frac{1}{5}\right)$$
   - We also support `normalized=False` (via `--lm1-raw`) for transparency/comparison if needed.

3. **Fast Exact Sparse Normalizer (`normalizer`):**
   Naively summing $s(v \mid h)$ over all $7{,}887$ words for `38,803` test tokens would take ~300 million lookups. Instead, we exploit the identity:
   $$Z(h) = 1 + \sum_{v \in F_4 \cup F_3 \cup F_2} \Big( s_{\text{higher}}(v \mid h) - P_{\text{MLE}}(v \mid ()) \Big)$$
   where $F_4 \cup F_3 \cup F_2$ is only the tiny set of words actually observed after $h_4, h_3,$ or $h_2$, and we cache $Z(h)$ per context. This is **mathematically exact** (tested against brute force to `1e-12`) and evaluates the entire test set in **~1.7 seconds**.

---

### Stage 5: LM2 — Add-$k$ Smoothing + 4-Order Interpolation — `src/models/interpolation.py`
**Class:** `InterpolatedLM(counts, k, lambdas)`

1. **Add-$k$ Smoothing at Every Order ($j \in \{1, 2, 3, 4\}$):**
   $$P_{j,k}(w \mid h_j) = \frac{C(h_j, w) + k}{C(h_j) + k|V|}, \quad k > 0$$
   - Every token in $V$ gets strictly positive probability (`> 0`), even if unseen.
   - If a context $h_j$ was never seen in training ($C(h_j) = 0$), the formula cleanly simplifies to $\frac{k}{k|V|} = \frac{1}{|V|}$ (uniform distribution).
2. **4-Order Linear Interpolation:**
   Combines all four add-$k$ distributions with weights $\lambda_j \ge 0,\ \sum_{j=1}^4 \lambda_j = 1$ (ordered unigram $\to$ 4-gram):
   $$P_{\text{LM2}}(w \mid h) = \lambda_1 P_{1,k}(w) + \lambda_2 P_{2,k}(w \mid h_2) + \lambda_3 P_{3,k}(w \mid h_3) + \lambda_4 P_{4,k}(w \mid h_4)$$
   - Because each $P_{j,k}$ is a valid distribution summing to 1 and $\sum \lambda_j = 1$, $P_{\text{LM2}}(\cdot \mid h)$ automatically sums to `1.0` without extra normalization!
3. **Fast Evaluation & Sampling:**
   - `probability(w, h)` runs in $O(1)$ (just 4 dictionary lookups), evaluating all `38,803` test tokens in **0.06 seconds**.
   - `distribution(h)` precomputes the constant `+k` base mass once and adds only sparse observed count increments.

---

### Stage 6: Perplexity Evaluation & Validation Tuning — `src/evaluation/`
**Commands:** `python main.py tune` and `python main.py evaluate`

1. **What Perplexity Measures (`perplexity.py`):**
   $$PP = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \ln P(w_i \mid h_i)\right)$$
   - **Intuition:** Perplexity is the model's *average effective branching factor*—how many equally likely words the model is "choosing between" at each token. **Lower is better** (perfect prediction gives $PP = 1$; random guessing over $|V|=7{,}887$ gives $PP = 7{,}887$).
   - **Why log space?** Multiplying 38,803 probabilities directly underflows to `0.0` in floating-point arithmetic; summing $\ln P$ stays numerically stable.
   - Includes `</s>` in $N$, excludes `<s>`, and returns `inf` if any target has probability `0`.

2. **Validation Grid Search (`experiments.py`):**
   - Tests all $5 \times 5 = 25$ combinations of $k \in \{0.01, 0.05, 0.1, 0.5, 1.0\}$ and 5 weight vectors (`A`–`E`) on the `19,740` validation targets (`results/validation_results.csv`, runs in **0.79s**).
   - **Winner:** **Run R04** ($k = 0.01$, $\lambda_D = (0.4, 0.3, 0.2, 0.1)$) with validation perplexity **181.36**. Frozen into `configs/config.json`.

3. **Final Test Comparison (`results/test_results.json`):**
   Evaluated on the **exact same 38,803 test targets** (`identical_test_tokens_verified: true`):
   - **LM1 (provisional normalized backoff):** **135.19**
   - **LM2 (frozen $k=0.01, \lambda_D$):** **168.49**
   - **Why LM1 won:** Since all $7{,}887$ vocabulary tokens (including `<UNK>` and `</s>`) occurred in training, LM1 never hit a zero-probability token and preserved sharp higher-order MLEs. Meanwhile, add-$k$ adds $k|V| = 0.01 \times 7{,}887 = 78.87$ pseudocounts even at the smallest $k$, which heavily flattens sparse 3-gram and 4-gram distributions (where true counts are often 1–5).

---

### Stage 7: Shared Text Generator & CLI — `src/generation/generator.py`, `main.py`
**Command:** `python main.py generate --model both --prompt "The history of" --seed 43 --max-tokens 50`

1. **Prompt Mapping:** Tokenizes the input prompt with `TreebankWordTokenizer`, lowercases it, and maps any unknown word to `<UNK>` (e.g., `"Cambodia is"` $\to$ `["<UNK>", "is"]`).
2. **Initial Context Window:** Takes the last 3 mapped tokens; if shorter than 3, left-pads with `<s>` (e.g., `("<s>", "<UNK>", "is")`; empty prompt `""` $\to$ `("<s>", "<s>", "<s>")`).
3. **Iterative Seeded Sampling:** Uses an isolated `random.Random(seed)` so the same seed always generates the exact same text:
   - Calls `model.distribution(context)` (works identically for both LM1 and LM2!).
   - Samples one token proportional to its probability mass in deterministic vocabulary order.
   - If `</s>` is sampled $\to$ **stop** (`stop_reason = "eos"`).
   - Otherwise append the token, slide the 3-token context window right by 1, and repeat until `max_tokens` (50) is reached (`stop_reason = "max_tokens"`).
4. **Display Formatting:** Hides `<s>` and `</s>`, keeps `<UNK>` visible, and formats punctuation spacing cleanly.

---

## 4. Codebase Map (Where Everything Lives)

| File | Responsibility |
|---|---|
| `main.py` | CLI entry point (`prepare`, `train`, `tune`, `evaluate`, `generate`, `all`) |
| `configs/config.json` | All hyperparameters, paths, prompt list, and frozen LM2 settings |
| `src/data/collector.py` | Wikipedia MediaWiki API fetcher, deduplication, `data/raw/manifest.json` |
| `src/data/preprocessing.py` | 70/10/20 split, NLTK Punkt + Treebank tokenization, train-only vocab, JSON export |
| `src/models/ngram.py` | Shared sparse `NGramCounts` (orders 1–4), single-pass padding, MLE, pickle save/load |
| `src/models/backoff.py` | **LM1** (`BackoffLM`): longest-suffix unsmoothed backoff + fast cached normalizer |
| `src/models/interpolation.py` | **LM2** (`InterpolatedLM`): add-$k$ smoothing + 4-order linear interpolation |
| `src/evaluation/perplexity.py` | Log-space perplexity engine with identical target counting & zero-prob check |
| `src/evaluation/experiments.py` | 25-config validation grid runner, CSV logger, and config freezer |
| `src/generation/generator.py` | Shared deterministic text sampler supporting both LM1 and LM2 |
| `tests/*.py` | 29 unit & integration tests verifying every formula, contract, and leakage rule |
| `results/*` | Measured outputs (`corpus_statistics.json`, `validation_results.csv`, `test_results.json`, `generated_samples.txt`) |
| `notebooks/demonstration.ipynb` | Interactive walkthrough notebook of stats, tuning table, test metrics, and samples |
| `docs/report/01-final-report-template.md` | Completed 1–2 page academic report with all actual measured results |
| `docs/testing-guide.md` | Step-by-step testing commands and live teacher defense playbook |

---

## 5. Five Key Points to Remember When Explaining This Project

1. **Strict Separation of Splits:** Articles are deduplicated and split 70/10/20 *before* fitting the vocabulary or counts—guaranteeing zero data leakage from validation or test.
2. **One Shared Count Store, Two Models:** Both LM1 and LM2 share the exact same `NGramCounts` (`135,322` training targets, `7,887` vocab tokens) and expose the identical `probability()` / `distribution()` interface.
3. **Why LM1 Normalizes Scores:** Raw unsmoothed backoff scores sum to $> 1$ across the vocabulary (improper distribution, giving an artificially low raw score of `62.70`); provisional normalization divides by $Z(h)$ to form a valid probability distribution (`135.19` test PP).
4. **Why LM1 Beat LM2 on This Corpus:** Every token in $V$ appeared in training (`0` zero-probability test tokens for LM1), while add-$k$ smoothing adds $k|V| = 78.87$ pseudocounts even at $k=0.01$, over-smoothing sparse 3-gram and 4-gram contexts (`168.49` test PP).
5. **100% Reproducible & Verified:** Fixed seed (`42`), pinned dependencies (`requirements.txt`), Wikipedia revision URLs + SHA-256 checksums (`manifest.json`), and **29/29 passing automated tests**.
