# Text generation interface

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026

CLI first. Proposed commands (implement before claiming support): `python main.py prepare`, `train`, `tune`, `evaluate`, `generate --model lm1 --prompt "Cambodia is" --seed 42 --max-tokens 50` (same options for lm2). Prompt may be empty. Map tokens, keep last three context tokens, sample from model distribution, append and repeat until EOS or limit. Hide BOS/EOS in display; retain UNK visibly or document display policy. Save model, prompt, seed, settings and output. Compare identical prompts for both models. Optional Streamlit: model selector, prompt, seed, max length and output; no network service required.
