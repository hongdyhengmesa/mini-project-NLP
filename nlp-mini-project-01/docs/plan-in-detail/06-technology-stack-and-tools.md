# Technology stack and tools

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026

Python, NLTK, re, collections.Counter, math, random, json, csv, pytest; optional pandas/matplotlib. Local VS Code or Colab. Pin tested dependency versions in requirements.txt and record Python version. Use a virtual environment.

``` bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

Document required NLTK resources. Git feature branches and reviewed pull requests; proposed Telegram and GitHub Projects. Ignore virtual environments, caches and large generated data; retain source manifest and reproducibility instructions. Streamlit only after mandatory work.
