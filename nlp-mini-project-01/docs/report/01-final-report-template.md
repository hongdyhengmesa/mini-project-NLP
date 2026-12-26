# Statistical Text Generation Using 4-gram Language Models

**I5GIC — NLP Mini Project 1**  
**Authors:** HENG Nguonhour, CHANTHA Mengkorng, BUN Sengleang, HONG Dyhengmesa, HAK Sengkea  
**Date:** 26 December 2026 | **Corpus Version:** `enwiki-api-1000-v1`  
**Repository:** https://github.com/hongdyhengmesa/mini-project-NLP | **Live Demo:** https://mini-project-nlp-euw6q687cbyve7vtkfdjpz.streamlit.app

---

## 1. Corpus and Methodology

### Corpus Acquisition and Preprocessing
We collected **1,000** unique English Wikipedia articles via the official MediaWiki API (`en.wikipedia.org/w/api.php`, namespace 0, non-redirect, `gapminsize=4000`, `exintro=1`) across 20 deterministic alphabetical prefixes (`A`–`W`), discarding disambiguation/list pages and deduplicating by both page ID and normalized-text SHA-256. Every article's page ID, revision ID (`oldid` URL), UTC retrieval timestamp, and SHA-256 checksums are recorded in `data/raw/manifest.json` (CC BY-SA 4.0 attribution).

Articles were sorted by numeric page ID and split **before** vocabulary construction using `random.Random(42)` into disjoint 70% / 10% / 20% article splits. Sentences were segmented with NLTK English Punkt (`punkt_tab`, NLTK 3.10.4) and tokenized with `TreebankWordTokenizer` (lowercased, punctuation retained, literal reserved spellings escaped). The prediction vocabulary was fitted on **training data only**, keeping lexical tokens with frequency $\ge 2$ (up to 9,998 slots) plus `<UNK>` and `</s>`, yielding $|V| = 7{,}887$ prediction tokens (`<s>` is context-only). Each sentence is padded once by the count/evaluation engine with three `<s>` markers on the left and one `</s>` target on the right, preventing cross-sentence n-grams.

| Split | Articles | Article % | Sentences | Word Tokens | Token % | Targets (incl. `</s>`) | `<UNK>` Count | `<UNK>` Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 700 | 70.00% | 5,366 | 129,956 | 69.80% | 135,322 | 9,508 | 7.32% |
| Validation | 100 | 10.00% | 774 | 18,966 | 10.19% | 19,740 | 2,665 | 14.05% |
| Test | 200 | 20.00% | 1,541 | 37,262 | 20.01% | 38,803 | 5,547 | 14.89% |
| **Total** | **1,000** | **100.00%** | **7,681** | **186,184** | **100.00%** | **193,865** | **17,720** | **9.52%** |

### Language Models and Evaluation
Both models share one immutable sparse count store fitted on training targets ($135{,}322$ targets; $7{,}887$ unigrams, $58{,}202$ bigrams, $97{,}506$ trigrams, and $114{,}588$ 4-grams):

- **LM1 (Unsmoothed 4-gram Backoff):** For each candidate $w \in V$, select the longest suffix $h_j$ with $C(h_j, w) > 0$ and assign raw score $s(w \mid h) = C(h_j, w) / C(h_j)$ (zero if all suffixes miss; no additive smoothing). Because raw backoff scores need not sum to 1 across $V$, we apply **provisional normalized backoff**: $P_{\text{LM1}}(w \mid h) = s(w \mid h) / \sum_{v \in V} s(v \mid h)$, caching exact sparse normalizers per context and using the same normalized distribution for both perplexity and sampling.
- **LM2 (Add-$k$ + 4-Order Linear Interpolation):** For each order $j \in \{1,2,3,4\}$ with suffix $h_j$ and $k > 0$, $P_{j,k}(w \mid h_j) = (C(h_j, w) + k) / (C(h_j) + k|V|)$, combined via $P_{\text{LM2}}(w \mid h) = \sum_{j=1}^4 \lambda_j P_{j,k}(w \mid h_j)$ with $\lambda_j \ge 0$ and $\sum_{j=1}^4 \lambda_j = 1$.
- **Perplexity & Generation:** Evaluated in log space as $PP = \exp\left(-\frac{1}{N}\sum_{i=1}^N \ln P(w_i \mid h_i)\right)$ over identical test targets ($N = 38{,}803$). Text generation maps prompts using the training vocabulary, left-pads short histories with `<s>`, samples deterministically with `random.Random(seed)`, stops at `</s>` or 50 tokens, hides `<s>`/`</s>`, and retains `<UNK>` visibly.

---

## 2. Experiments and Results

### LM2 Validation Tuning (25 Configurations)
We evaluated all $5 \times 5 = 25$ combinations of $k \in \{0.01, 0.05, 0.1, 0.5, 1.0\}$ and five weight vectors $(\lambda_1, \lambda_2, \lambda_3, \lambda_4)$ on the **19,740** validation targets (`results/validation_results.csv`):

| $k$ | A `(0.25,0.25,0.25,0.25)` | B `(0.10,0.20,0.30,0.40)` | C `(0.05,0.10,0.25,0.60)` | D `(0.40,0.30,0.20,0.10)` | E `(0.15,0.35,0.35,0.15)` |
|---:|---:|---:|---:|---:|---:|
| **0.01** | 203.43 | 250.94 | 345.24 | **181.36 (R04)** | 198.75 |
| **0.05** | 264.73 | 343.95 | 486.72 | 227.60 | 265.28 |
| **0.10** | 299.59 | 399.38 | 571.02 | 253.38 | 305.49 |
| **0.50** | 407.43 | 577.92 | 838.04 | 332.22 | 439.07 |
| **1.00** | 469.34 | 683.81 | 992.42 | 377.20 | 521.26 |

Validation perplexity decreased monotonically as $k$ decreased and as weight shifted toward lower orders. **Run R04** ($k = 0.01$, $\lambda_D = (0.40, 0.30, 0.20, 0.10)$, validation $PP = 181.36$) was frozen in `configs/config.json` before evaluating on the test split.

### Final Held-Out Test Perplexity
Both models were evaluated on the exact same **38,803** held-out test targets (`results/test_results.json`, 0 zero-probability tokens for both models):

| Model | Settings / Convention | Test Targets ($N$) | Avg. $-\ln P$ | Test Perplexity |
|---|---|---:|---:|---:|
| **LM1** | Provisional normalized unsmoothed backoff | 38,803 | 4.9066 | **135.19** |
| **LM2** | Frozen add-$k$ interpolation ($k=0.01, \lambda=[0.4, 0.3, 0.2, 0.1]$) | 38,803 | 5.1269 | **168.49** |

*(Reference check: non-normalized raw LM1 backoff scores give $\exp(-\text{avg }\ln s) = 62.70$, which is artificially lower because raw scores sum to $> 1$ and do not form a valid probability distribution.)*

---

## 3. Generated Text Examples

Representative paired outputs generated with identical prompts, identical seeds, and `max_tokens=50` (`results/generated_samples.txt`):

- **Prompt:** `"The history of"` (seed 43)
  - **LM1 (50 tokens, `max_tokens`):** *the history of the 1982. `<UNK>` promotion became known for the uk singles achieved widespread fame through to 2.6 jones ') is at forward between chicago by between the and `<UNK>` interpolation of farmstead's its discontinuation (`<UNK>` cells, fields earlier `<UNK>` by arm billion and liver diseases.*
  - **LM2 (50 tokens, `max_tokens`):** *the history of the arising it c'est dar contacted conference hutchinson the l draft jean-jacques ridge 8,000 failed & déjà gill must a roughly outsourcing baillargeon lynn rio donegal attack. and `<UNK>` fifa via sailboats dispute to j'aime francophone tackling hope in 1947 catalyses raduga certain galois n-1 his homologues cathepsin.*
- **Prompt:** `"In science ,"` (seed 44)
  - **LM1 (10 tokens, `eos`):** *in science, and engineering challenges, who, in the united states*
  - **LM2 (10 tokens, `eos`):** *in science, nation airport maak their later, and the its variants*
- **Prompt:** `"Cambodia is"` (seed 42; note `"cambodia"` is OOV and maps to `<UNK>`)
  - **LM1 (50 tokens, `max_tokens`):** *`<UNK>` is $the after a french-language students learning, and the who michigan the '' now owned and operated primarily the molecular `<UNK>` during the helm of the of inishowen a scheibe aggregate after `<UNK>` released are supposed to `<UNK>` its need, was released in october to be defensive studio*
  - **LM2 (50 tokens, `max_tokens`):** *`<UNK>` is mi, one in symbols harris protocol of vehicles, it 2013, is collection finishing while fiddle efficacy the angles membranes firm it `<UNK>`: and of introductory n'ssi displaces trophy larry `<UNK>` some crossing giacomo thunder magnitude distributing muskegon, with an of on the band caused usa*

---

## 4. Discussion and Conclusion

1. **Why LM1 outperformed LM2 on perplexity and local fluency:** Because every token in $V$ (including `<UNK>` at 7.32% and `</s>`) was observed in training, LM1 suffered zero unseen-unigram failures (`zero_prob_tokens = 0`) and retained sharp higher-order MLEs whenever contexts matched. By contrast, add-$k$ smoothing adds $k|V|$ pseudocounts to every denominator; with $|V| = 7{,}887$, even $k = 0.01$ adds $78.87$ pseudocounts to sparse 3-gram and 4-gram contexts (whose true counts are often 1–5), heavily flattening higher-order distributions toward uniform $1/|V|$. This explains both why validation preferred $k = 0.01$ with lower-order-heavy weights ($\lambda_D$) and why LM2's sampled text contains more unrelated rare vocabulary tokens than LM1's locally coherent phrases (e.g., *"became known for the uk singles achieved widespread fame"*).
2. **Backoff convention disclosure:** Under provisional normalized backoff, summing raw fallback scores across $V$ exceeds 1 and scales down observed MLEs; conversely, raw unnormalized scores inflate probabilities above 1 and produce an invalid perplexity of 62.70. Both modes are implemented in `src/models/backoff.py`, with provisional normalization as the documented default.
3. **Limitations and reproducibility:** Introductory Wikipedia extracts sampled alphabetically via `gapminsize=4000` produce a relatively small training set (~130K word tokens) with ~14.9% test `<UNK>` rate, limiting 4-gram coverage. All 29 automated tests pass (`python -m pytest -v`), all seeds (`42`), dependency versions (`requirements.txt`), and artifact SHA-256 checksums are frozen for full reproducibility.
