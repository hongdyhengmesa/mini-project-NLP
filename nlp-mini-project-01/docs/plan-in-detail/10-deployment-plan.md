# Deployment Plan — Streamlit Community Cloud (Optional P10 / T23)

**Status:** Ready for deployment | **Platform:** Streamlit Community Cloud (\$0 free tier) | **Date:** 2026-12-26

## 1. Purpose & Scope
Cloud deployment provides a shareable public URL so the instructor can test **LM1** and **LM2** in a browser without installing Python or NLTK. Deployment is an **optional bonus deliverable (`P10` / `T23`)** on top of the verified local CLI, test suite, frozen results, and 2-page PDF report (`docs/report/final-report.pdf`).

## 2. Cloud Architecture & Artifacts
- **Entry point:** `nlp-mini-project-01/app.py` (or `app.py` if deployed from a standalone repo).
- **Dependencies:** `requirements.txt` (`nltk>=3.9.1`, `pytest>=8.3.0`, `requests>=2.32.0`, `streamlit>=1.40.0`).
- **Frozen data loaded from Git (~2 MB total):**
  - `configs/config.json` (frozen LM2 winner `R04`: `k=0.01`, `lambdas=[0.4, 0.3, 0.2, 0.1]`)
  - `data/processed/train.json` (`1.1 MB`) + `data/vocabulary.json` (`100 KB`)
  - `results/{corpus_statistics.json,validation_results.csv,test_results.json}` (`16 KB`)
- **Startup behavior:** `data/counts.pkl` is intentionally excluded from Git (`.gitignore`). On cold start, `@st.cache_resource` fits `NGramCounts` from `train.json` in ~0.35s, auto-downloads NLTK `punkt_tab` if absent, and caches both models in memory for all subsequent requests.
- **No external services required:** No database, no Docker, no AWS, no API keys, and zero live Wikipedia requests during serving.

## 3. Step-by-Step Deployment Guide
1. **Push to GitHub:** Ensure your latest commit is pushed to a public GitHub repository.
2. **Sign in to Streamlit Community Cloud:** Visit https://share.streamlit.io and sign in with GitHub.
3. **Create App:** Click **Create app** → **Deploy a public app from GitHub** and set:
   - **Repository:** your GitHub repo
   - **Branch:** `main` (or your feature branch)
   - **Main file path:** `nlp-mini-project-01/app.py` *(or `app.py` if `nlp-mini-project-01` is the repo root)*
   - **Python version (Advanced settings):** Python `3.12` or `3.13`
4. **Click Deploy:** Wait 1–2 minutes for dependency installation and cold start.

## 4. Post-Deployment Smoke Test Checklist
- [ ] App opens cleanly with no tracebacks; sidebar shows `enwiki-api-1000-v1`, `7,887` vocab, `135,322` training targets.
- [ ] **Tab 1 (`Text Generation`):** Clicking **Generate Text** with `"The United States"` (seed `42`) outputs side-by-side LM1 and LM2 text.
- [ ] **Tab 2 (`Live Perplexity Tester`):** Clicking **Evaluate Perplexity** on `"Cambodia is a country in Southeast Asia"` maps `"cambodia"` to `<UNK>` and outputs `N = 8`, `LM1 = 129.6093`, `LM2 = 187.2901`.
- [ ] **Tab 3 (`Validation & Test Results`):** Displays `38,803` test targets, `135.19` vs. `168.49`, the 5-line validation chart, and all 25 runs.
- [ ] **Tab 4 (`Corpus & N-gram Stats`):** Displays `700 / 100 / 200` splits and `7,887` / `58,202` / `97,506` / `114,588` n-gram counts.
