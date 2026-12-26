"""Local Streamlit Web UI (P10 Optional Enhancement) for I5GIC NLP Mini Project 1.

Run locally with:
    source .venv/bin/activate
    streamlit run app.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import altair as alt
import nltk
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import (
    ensure_nltk_punkt,
    load_sentences_from_split,
    load_vocabulary,
    map_sentences,
    tokenize_prompt,
    tokenize_text,
)
from src.evaluation.perplexity import evaluate_perplexity
from src.generation.generator import generate_detailed
from src.models.backoff import BackoffLM
from src.models.interpolation import InterpolatedLM
from src.models.ngram import NGramCounts

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.json"

st.set_page_config(
    page_title="4-gram Language Model Demo — I5GIC NLP",
    page_icon="📝",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading frozen 4-gram counts and language models...")
def load_assets() -> dict[str, Any]:
    # Ensure NLTK Punkt tokenizer data is available on fresh cloud containers.
    try:
        ensure_nltk_punkt()
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    paths = config["paths"]
    tok_cfg = config["tokens"]

    counts_path = PROJECT_ROOT / paths["counts_path"]
    if counts_path.exists():
        counts = NGramCounts.load(counts_path)
    else:
        train_sents = load_sentences_from_split(
            PROJECT_ROOT / paths["processed_dir"] / "train.json"
        )
        vocab = load_vocabulary(PROJECT_ROOT / paths["vocabulary_path"])
        counts = NGramCounts.fit(
            sentences=train_sents,
            vocabulary=vocab,
            order=int(config["model"]["order"]),
            bos_token=tok_cfg["bos"],
            eos_token=tok_cfg["eos"],
        )

    lm1_norm = BackoffLM(counts=counts, normalized=True)
    lm1_raw = BackoffLM(counts=counts, normalized=False)
    lm2_cfg = config["model"]["lm2"]
    lm2 = InterpolatedLM(
        counts=counts,
        k=float(lm2_cfg["k"]),
        lambdas=lm2_cfg["lambdas"],
    )

    corpus_stats = json.loads(
        (PROJECT_ROOT / paths["results_dir"] / "corpus_statistics.json").read_text(
            encoding="utf-8"
        )
    )
    test_results = json.loads(
        (PROJECT_ROOT / paths["results_dir"] / "test_results.json").read_text(
            encoding="utf-8"
        )
    )
    with (PROJECT_ROOT / paths["results_dir"] / "validation_results.csv").open(
        encoding="utf-8"
    ) as fh:
        val_rows = list(csv.DictReader(fh))

    return {
        "config": config,
        "counts": counts,
        "lm1_norm": lm1_norm,
        "lm1_raw": lm1_raw,
        "lm2": lm2,
        "corpus_stats": corpus_stats,
        "test_results": test_results,
        "val_rows": val_rows,
    }


assets = load_assets()
config = assets["config"]
counts: NGramCounts = assets["counts"]
lm1_norm: BackoffLM = assets["lm1_norm"]
lm1_raw: BackoffLM = assets["lm1_raw"]
lm2: InterpolatedLM = assets["lm2"]
corpus_stats = assets["corpus_stats"]
test_results = assets["test_results"]
val_rows = assets["val_rows"]
tok_cfg = config["tokens"]

# --- Sidebar ---
st.sidebar.title("4-gram LM Controls")
st.sidebar.markdown(
    f"**Corpus:** `{corpus_stats['corpus_version']}`  \n"
    f"**Articles:** `{corpus_stats['total_articles']:,}` (70/10/20)  \n"
    f"**Vocabulary:** `{counts.vocab_size:,}` tokens  \n"
    f"**Training targets:** `{counts.total_targets:,}`"
)
st.sidebar.divider()
st.sidebar.subheader("Model Settings")
lm1_mode = st.sidebar.radio(
    "LM1 Backoff Convention",
    options=["Provisional Normalized (Default)", "Raw Unnormalized (Reference)"],
    index=0,
    help="Provisional normalized divides raw backoff scores by their sum over V so probabilities sum to 1.",
)
active_lm1 = lm1_norm if lm1_mode.startswith("Provisional") else lm1_raw

st.sidebar.markdown(
    f"**LM2 Frozen Settings (Run `{config['model']['lm2'].get('selected_run_id')}`)**  \n"
    f"- `k = {lm2.k}`  \n"
    f"- `lambdas = {list(lm2.lambdas)}`  \n"
    f"- Val PP = `{config['model']['lm2'].get('validation_perplexity'):.2f}`"
)
st.sidebar.divider()
report_pdf_path = PROJECT_ROOT / "docs" / "report" / "final-report.pdf"
if report_pdf_path.exists():
    st.sidebar.download_button(
        label="Download 2-Page Report (PDF)",
        data=report_pdf_path.read_bytes(),
        file_name="I5GIC-NLP-MiniProject-01-Report.pdf",
        mime="application/pdf",
        width="stretch",
    )
st.sidebar.caption("I5GIC NLP Mini Project 1 · Statistical 4-gram LM Demo")

# --- Main Header ---
st.title("Statistical Text Generation Using 4-gram Language Models")
st.caption(
    "Compare LM1 (Unsmoothed 4-gram Backoff) and LM2 (Add-k + 4-Order Linear Interpolation) "
    "trained on 1,000 English Wikipedia articles."
)

tab_gen, tab_eval, tab_inspect, tab_results, tab_corpus = st.tabs(
    [
        "Text Generation",
        "Live Perplexity Tester",
        "Next-Word Inspector",
        "Validation & Test Results",
        "Corpus & N-gram Stats",
    ]
)

# ==============================================================================
# TAB 1: TEXT GENERATION
# ==============================================================================
with tab_gen:
    st.subheader("Interactive Seeded Text Generation")

    preset_col1, preset_col2, preset_col3, preset_col4, preset_col5 = st.columns(5)
    if "prompt_input" not in st.session_state:
        st.session_state["prompt_input"] = "The United States"
    if preset_col1.button("United States", width="stretch"):
        st.session_state["prompt_input"] = "The United States"
    if preset_col2.button("History of", width="stretch"):
        st.session_state["prompt_input"] = "The history of"
    if preset_col3.button("In science", width="stretch"):
        st.session_state["prompt_input"] = "In science ,"
    if preset_col4.button("Cambodia (OOV)", width="stretch"):
        st.session_state["prompt_input"] = "Cambodia is"
    if preset_col5.button("Empty", width="stretch"):
        st.session_state["prompt_input"] = ""

    c1, c2, c3 = st.columns([3, 1, 1])
    prompt = c1.text_input("Prompt (may be empty)", key="prompt_input")
    model_choice = c2.selectbox(
        "Model", ["Both (Side-by-Side)", "LM1 (Backoff)", "LM2 (Interpolation)"]
    )
    seed = int(c3.number_input("Seed", min_value=0, max_value=999999, value=45, step=1))
    max_tokens = st.slider("Max Generated Tokens", min_value=5, max_value=100, value=40)

    if st.button("Generate Text", type="primary"):
        if model_choice == "Both (Side-by-Side)":
            col_a, col_b = st.columns(2)
            res1 = generate_detailed(
                active_lm1,
                prompt=prompt,
                max_tokens=max_tokens,
                seed=seed,
                unk_token=tok_cfg["unk"],
            )
            res2 = generate_detailed(
                lm2,
                prompt=prompt,
                max_tokens=max_tokens,
                seed=seed,
                unk_token=tok_cfg["unk"],
            )
            with col_a:
                st.markdown(f"#### LM1 — Unsmoothed Backoff (`{active_lm1.convention}`)")
                st.info(res1["text"] or "(empty output)")
                st.caption(
                    f"Generated: `{res1['num_generated']}` tokens · Stop reason: `{res1['stop_reason']}` · Seed: `{seed}`"
                )
            with col_b:
                st.markdown(f"#### LM2 — Add-k Interpolation (`k={lm2.k}`)")
                st.success(res2["text"] or "(empty output)")
                st.caption(
                    f"Generated: `{res2['num_generated']}` tokens · Stop reason: `{res2['stop_reason']}` · Seed: `{seed}`"
                )
            st.caption(
                f"Mapped prompt tokens: `{res1['mapped_prompt_tokens']}` "
                "(OOV words map to `<UNK>`; `<s>`/`</s>` hidden in display)"
            )
        else:
            target_model = active_lm1 if model_choice.startswith("LM1") else lm2
            res = generate_detailed(
                target_model,
                prompt=prompt,
                max_tokens=max_tokens,
                seed=seed,
                unk_token=tok_cfg["unk"],
            )
            st.markdown(f"#### {model_choice}")
            st.info(res["text"] or "(empty output)")
            st.caption(
                f"Mapped prompt: `{res['mapped_prompt_tokens']}` · "
                f"Generated: `{res['num_generated']}` tokens · "
                f"Stop reason: `{res['stop_reason']}` · Seed: `{seed}`"
            )

# ==============================================================================
# TAB 2: LIVE PERPLEXITY TESTER
# ==============================================================================
with tab_eval:
    st.subheader("Live Perplexity Evaluator (Custom Text / Teacher Test)")
    st.write(
        "Enter any English sentence or paragraph below. It will be tokenized with NLTK, "
        "mapped using the **training-only** vocabulary (`|V| = 7,887`), and scored on "
        "identical targets by both LM1 and LM2."
    )
    sample_text = st.text_area(
        "Test text",
        value="The United States is a country in North America.",
        height=110,
    )

    if st.button("Evaluate Perplexity", type="primary"):
        raw_sents = tokenize_text(
            sample_text,
            bos_token=tok_cfg["bos"],
            eos_token=tok_cfg["eos"],
            unk_token=tok_cfg["unk"],
        )
        if not raw_sents:
            st.error("Please enter at least one non-empty sentence.")
        else:
            mapped_sents = map_sentences(
                raw_sents,
                counts.vocabulary,
                unk_token=tok_cfg["unk"],
                eos_token=tok_cfg["eos"],
                bos_token=tok_cfg["bos"],
            )
            m1 = evaluate_perplexity(active_lm1, mapped_sents)
            m2 = evaluate_perplexity(lm2, mapped_sents)

            k1, k2, k3 = st.columns(3)
            k1.metric("Identical Targets (N incl. </s>)", f"{m1['target_tokens']:,}")
            k2.metric(f"LM1 Perplexity ({active_lm1.convention})", f"{m1['perplexity']:.4f}")
            k3.metric(f"LM2 Perplexity (k={lm2.k})", f"{m2['perplexity']:.4f}")

            st.markdown("**Mapped sentences (unpadded):**")
            st.code(json.dumps(mapped_sents, indent=2), language="json")

            if not active_lm1.normalized:
                st.warning(
                    "Raw unnormalized LM1 scores do not sum to 1 over the vocabulary; "
                    "use Provisional Normalized mode for standard perplexity comparison."
                )

# ==============================================================================
# TAB 3: NEXT-WORD PROBABILITY INSPECTOR
# ==============================================================================
with tab_inspect:
    st.subheader("Top-K Next-Word Probability Inspector (LM1 vs. LM2)")
    st.write(
        "Inspect the exact next-token probability distribution over the 7,887-word vocabulary "
        "for any 1–3 word context, and verify probability normalization (`sum = 1.0`) live."
    )

    ic1, ic2 = st.columns([3, 1])
    ctx_input = ic1.text_input(
        "Context words (uses last 3 mapped tokens; leave empty for start-of-sentence)",
        value="the united states",
        key="inspect_ctx",
    )
    top_k = int(ic2.number_input("Top K", min_value=5, max_value=25, value=10, step=1))

    if st.button("Inspect Probabilities", type="primary"):
        mapped_ctx = tokenize_prompt(
            ctx_input,
            vocabulary=counts.vocabulary,
            bos_token=tok_cfg["bos"],
            eos_token=tok_cfg["eos"],
            unk_token=tok_cfg["unk"],
        )
        pad_len = counts.order - 1
        if len(mapped_ctx) >= pad_len:
            ctx_tuple = tuple(mapped_ctx[-pad_len:])
        else:
            ctx_tuple = (tok_cfg["bos"],) * (pad_len - len(mapped_ctx)) + tuple(mapped_ctx)

        dist1 = active_lm1.distribution(ctx_tuple)
        dist2 = lm2.distribution(ctx_tuple)
        sum1 = sum(dist1.values())
        sum2 = sum(dist2.values())

        st.markdown(f"**3-token model context:** `{ctx_tuple}`")
        s1, s2 = st.columns(2)
        s1.metric(f"Sum of LM1 distribution ({active_lm1.convention})", f"{sum1:.9f}")
        s2.metric(f"Sum of LM2 distribution (k={lm2.k})", f"{sum2:.9f}")

        if not active_lm1.normalized and abs(sum1 - 1.0) > 1e-6:
            st.warning(
                f"Notice: raw LM1 backoff scores sum to {sum1:.4f} (≠ 1.0), demonstrating why "
                "provisional normalization is needed for standard probability & perplexity."
            )

        top1 = sorted(dist1.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        top2 = sorted(dist2.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]

        t1_col, t2_col = st.columns(2)
        with t1_col:
            st.markdown(f"#### Top-{top_k} Next Tokens — LM1")
            rows1 = [{"Token": w, "Probability": round(p, 6)} for w, p in top1]
            df1 = pd.DataFrame(rows1)
            chart1 = (
                alt.Chart(df1)
                .mark_bar(color="#3b82f6")
                .encode(
                    x=alt.X("Token:N", sort="-y", title="Token"),
                    y=alt.Y("Probability:Q", title="Probability"),
                    tooltip=["Token", "Probability"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart1, width="stretch")
            st.dataframe(rows1, width="stretch", hide_index=True)
        with t2_col:
            st.markdown(f"#### Top-{top_k} Next Tokens — LM2")
            rows2 = [{"Token": w, "Probability": round(p, 6)} for w, p in top2]
            df2 = pd.DataFrame(rows2)
            chart2 = (
                alt.Chart(df2)
                .mark_bar(color="#22c55e")
                .encode(
                    x=alt.X("Token:N", sort="-y", title="Token"),
                    y=alt.Y("Probability:Q", title="Probability"),
                    tooltip=["Token", "Probability"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart2, width="stretch")
            st.dataframe(rows2, width="stretch", hide_index=True)

# ==============================================================================
# TAB 4: VALIDATION & TEST RESULTS
# ==============================================================================
with tab_results:
    st.subheader("Final Held-Out Test Evaluation")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric(
        "Identical Test Targets (N)",
        f"{test_results['test_target_tokens_with_eos']:,}",
    )
    m_col2.metric(
        "LM1 Test Perplexity",
        f"{test_results['lm1']['test_perplexity']:.2f}",
        delta="Winner (lower is better)",
        delta_color="normal",
    )
    m_col3.metric(
        "LM2 Test Perplexity",
        f"{test_results['lm2']['test_perplexity']:.2f}",
        delta=f"+{test_results['lm2']['test_perplexity'] - test_results['lm1']['test_perplexity']:.2f} vs LM1",
        delta_color="inverse",
    )
    m_col4.metric(
        "Best Validation Run",
        f"{test_results['lm2']['selected_run_id']} ({test_results['lm2']['validation_perplexity']:.2f})",
    )

    st.divider()
    st.subheader("LM2 Validation Grid Search (25 Runs on 19,740 Validation Targets)")

    # Build pivot dict {k: {lambda_id: perplexity}} for built-in Streamlit line chart
    k_values_ordered = sorted({float(r["k"]) for r in val_rows})
    chart_data: dict[str, list[float]] = {
        "A (0.25,0.25,0.25,0.25)": [],
        "B (0.10,0.20,0.30,0.40)": [],
        "C (0.05,0.10,0.25,0.60)": [],
        "D (0.40,0.30,0.20,0.10)": [],
        "E (0.15,0.35,0.35,0.15)": [],
    }
    label_map = {
        "A": "A (0.25,0.25,0.25,0.25)",
        "B": "B (0.10,0.20,0.30,0.40)",
        "C": "C (0.05,0.10,0.25,0.60)",
        "D": "D (0.40,0.30,0.20,0.10)",
        "E": "E (0.15,0.35,0.35,0.15)",
    }
    lookup = {(float(r["k"]), r["lambda_id"]): float(r["perplexity"]) for r in val_rows}
    pivot_rows = []
    for k_val in k_values_ordered:
        row_obj: dict[str, Any] = {"k": str(k_val)}
        for lid, full_label in label_map.items():
            pp = lookup[(k_val, lid)]
            chart_data[full_label].append(pp)
            row_obj[full_label] = round(pp, 2)
        pivot_rows.append(row_obj)

    st.caption("Validation Perplexity across k values by Lambda Weight Vector (lower is better):")
    st.line_chart(pivot_rows, x="k")

    with st.expander("View All 25 Validation Runs Table (`results/validation_results.csv`)"):
        st.dataframe(val_rows, width="stretch", hide_index=True)

# ==============================================================================
# TAB 4: CORPUS & N-GRAM STATS
# ==============================================================================
with tab_corpus:
    st.subheader("Corpus Split Statistics (70 / 10 / 20 Disjoint Articles)")
    split_table = []
    for name in ("train", "validation", "test"):
        s = corpus_stats["splits"][name]
        split_table.append(
            {
                "Split": name.capitalize(),
                "Articles": s["articles"],
                "Article %": f"{s['article_pct']:.2f}%",
                "Sentences": s["sentences"],
                "Word Tokens": s["word_tokens"],
                "Token %": f"{s['token_pct']:.2f}%",
                "Targets (incl. </s>)": s["target_tokens_with_eos"],
                "<UNK> Count": s["unk_tokens"],
                "<UNK> Rate": f"{s['unk_rate']*100:.2f}%",
            }
        )
    st.dataframe(split_table, width="stretch", hide_index=True)

    st.subheader("Shared Training N-gram Counts")
    summary = counts.summary()
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Distinct 1-grams", f"{summary['distinct_1grams']:,}")
    n2.metric("Distinct 2-grams", f"{summary['distinct_2grams']:,}")
    n3.metric("Distinct 3-grams", f"{summary['distinct_3grams']:,}")
    n4.metric("Distinct 4-grams", f"{summary['distinct_4grams']:,}")

    st.caption(
        "Source: English Wikipedia via official MediaWiki API (CC BY-SA 4.0). "
        "All article revision IDs and SHA-256 checksums are frozen in `data/raw/manifest.json`."
    )
