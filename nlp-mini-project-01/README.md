# Statistical Text Generation Using 4-gram Language Models

**I5GIC — NLP Mini Project 1** | **Live Demo:** https://mini-project-nlp-euw6q687cbyve7vtkfdjpz.streamlit.app  
Reproducible Python implementation comparing two statistical 4-gram language models trained on English Wikipedia prose:

- **LM1 (`BackoffLM`)**: Unsmoothed 4-gram recursive backoff (default: provisional normalized backoff; optional raw-score flag supported).
- **LM2 (`InterpolatedLM`)**: Add-$k$ smoothed 4-order linear interpolation (unigram through 4-gram), with $k$ and $(\lambda_1, \lambda_2, \lambda_3, \lambda_4)$ tuned strictly on the validation split.

**Quick Links:** [Final Report (2-Page PDF)](docs/report/final-report.pdf) · [Workflow Explained](docs/project-workflow-explained.md) · [Testing Guide](docs/testing-guide.md) · [Deployment Plan](docs/plan-in-detail/10-deployment-plan.md) · [Demo Notebook](notebooks/demonstration.ipynb)

---

## Measured Results Summary

- **Corpus (`enwiki-api-1000-v1`)**: 1,000 deduplicated English Wikipedia articles (MediaWiki API, namespace 0, non-redirect, `gapminsize=4000`, `exintro=1`), split deterministically by article (`seed=42`) into **700 train / 100 validation / 200 test**.
- **Vocabulary**: **7,887** prediction tokens fitted on training only (`min_freq=2`, cap `10,000`, including `<UNK>` and `</s>`; `<s>` is context-only).
- **Validation Tuning (25 runs on 19,740 validation targets)**: Best LM2 configuration is **Run R04** with $k = 0.01$ and $\lambda_D = (0.40, 0.30, 0.20, 0.10)$, achieving validation perplexity **181.36**.
- **Final Held-Out Test Evaluation (identical 38,803 test targets including `</s>`, 0 zero-probability tokens)**:

| Model | Configuration / Convention | Test Targets ($N$) | Test Perplexity |
|---|---|---:|---:|
| **LM1** | Provisional normalized unsmoothed backoff | 38,803 | **135.19** |
| **LM2** | Frozen add-$k$ interpolation ($k=0.01$, $\lambda=[0.4, 0.3, 0.2, 0.1]$) | 38,803 | **168.49** |

*(For transparency, non-normalized raw LM1 backoff scores are also logged separately in `results/test_results.json` as a reference metric and are not treated as standard perplexity.)*

---

## Project Structure

```text
configs/config.json                  # Pipeline settings & frozen LM2 hyperparameters
data/
  raw/manifest.json                  # Snapshot provenance, revision URLs & SHA-256 checksums
  snapshots/corpus-v1.zip            # Frozen 1,000-article raw corpus archive (0.61 MB, CC BY-SA 4.0)
  snapshots/corpus-v1.zip.sha256     # SHA-256 checksum for strict offline verification
  processed/{train,validation,test}.json
  vocabulary.json                    # Training-only prediction vocabulary (7,887 tokens)
src/
  data/{collector,preprocessing}.py  # MediaWiki API collector, 70/10/20 split, NLTK tokenizer
  models/{ngram,backoff,interpolation}.py
  evaluation/{perplexity,experiments}.py
  generation/generator.py            # Shared seeded sampler for LM1 & LM2
tests/                               # 29 unit & end-to-end integration tests
results/
  corpus_statistics.json             # Split counts, UNK rates, artifact SHA-256 digests
  validation_results.csv             # All 25 validation grid runs
  test_results.json                  # Paired final test perplexity metrics
  generated_samples.txt              # Paired LM1 vs LM2 samples across 5 prompts
notebooks/demonstration.ipynb        # Executed interactive walkthrough notebook
docs/report/final-report.pdf         # Submission-ready 2-page academic report PDF
docs/report/01-final-report-template.md  # Markdown source of the academic report
docs/project-workflow-explained.md   # End-to-end architecture & math walkthrough
docs/testing-guide.md                # Step-by-step testing & live defense playbook
app.py                               # Streamlit web UI (local & Streamlit Cloud)
main.py                              # CLI orchestrator
requirements.txt                     # Pinned Python dependencies
```

---

## Setup & Reproducibility

Tested with **Python 3.15.3**, **NLTK 3.10.4**, **pytest 9.2.0**, and **requests 2.34.2**.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader -d .venv/nltk_data punkt_tab
```

### Run Automated Tests

```bash
python -m pytest -v
```

### CLI Commands

```bash
# 1. Strictly verify existing raw files or restore byte-identically offline from data/snapshots/corpus-v1.zip
python main.py prepare
#    (Optional fallback if frozen archive is absent: python main.py prepare --allow-network-recovery)

# 2. Fit shared sparse 1-4 gram counts on training split & run smoke check
python main.py train

# 3. Run 25-config validation grid search for LM2 & freeze best settings
python main.py tune

# 4. Evaluate LM1 and frozen LM2 on identical held-out test targets
python main.py evaluate

# 5. Generate text from LM1, LM2, or both
python main.py generate --model lm1 --prompt "The history of" --seed 43 --max-tokens 50
python main.py generate --model lm2 --prompt "The history of" --seed 43 --max-tokens 50
python main.py generate --save-samples

# Or run the entire pipeline end-to-end:
python main.py all
```

### Launch Streamlit Web UI (Local or Cloud)

- **Live Public App:** https://mini-project-nlp-euw6q687cbyve7vtkfdjpz.streamlit.app
- **Run Locally:**
```bash
streamlit run app.py
```
Opens a 5-tab interface (`http://localhost:8501`) with interactive text generation (LM1, LM2, or side-by-side), a live custom-sentence perplexity tester, a Top-$K$ next-word probability inspector, validation tuning charts, and corpus statistics.

---

## Data Attribution & License

Corpus text was retrieved from English Wikipedia via the official MediaWiki API (`https://en.wikipedia.org/w/api.php`) and is subject to the **Creative Commons Attribution-ShareAlike 4.0 License (CC BY-SA 4.0)**. Exact article IDs, revision URLs (`oldid`), UTC retrieval timestamps, and SHA-256 checksums are recorded in [data/raw/manifest.json](data/raw/manifest.json).
