# Project Scope — Statistical Text Generation Using 4-gram Language Models

**Version 1.2 · 24 December 2026 · Draft for team review**

The teacher’s *Mini Project 1 – Text Generation* assignment defines the academic deliverables. The five-member team plans to build them in Python during the 24–30 December sprint. **Submission is due 31 December 2026.**

## In Scope

| Assignment deliverable | Acceptance evidence |
|---|---|
| Prepare a corpus | Use the team's chosen English Wikipedia corpus. Split articles into 70% training, 10% validation and 20% testing. Record article and token totals for each split. |
| Tokenize and limit the vocabulary | The assignment permits Python string splitting or NLTK. The team plans to use NLTK. Fit the capped vocabulary on training data and map excluded tokens to `<UNK>` consistently across all three splits. |
| Build LM1 | Train a 4-gram model with unsmoothed backoff. Use shorter histories when the requested n-gram is unseen. Record the convention used for evaluation and generation. Normalizing the raw backoff scores is provisional pending instructor clarification. |
| Build LM2 | Train a 4-gram model that interpolates the unigram through 4-gram terms. Apply add-k smoothing to each term. Use validation perplexity to select the interpolation weights and k, and record the settings. |
| Evaluate both models | Freeze settings after validation and report each model’s perplexity on the same held-out test targets. |
| Generate text with each model | Run the generator with LM1 and with LM2 and retain examples from both. A shared generator with a model selector satisfies this requirement. |
| Report experiments and results | Submit a one-to-two-page report describing the experiments and measured outcomes. |

## Out of Scope

- Production infrastructure, cloud deployment, containers and orchestration, distributed training, production monitoring and maintenance.
- Databases, REST APIs, client-server services, authentication and authorization.
- Complex frontends, production web or mobile applications, and standalone dashboards.
- Deep learning, Transformers, external AI APIs, and additional language models or smoothing methods.
- Multilingual generation, live corpus ingestion, BPE, stemming, lemmatization, stop-word removal and additional model evaluation metrics.

## Optional Enhancements

P10 allows a small local Streamlit demonstration, a chart comparing existing validation results, or polish to the demonstration notebook. These can reuse the generator and saved experiment outputs once P01–P09 meet their acceptance criteria and the submission package is ready. Skip P10 if it would delay submission.

## Scope Boundaries

- **Delivery.** The local Python CLI, shared training counts, tests and reproducible corpus snapshot support the team's implementation. CLI generation and the recorded validation comparison are sufficient for the generator and experiment deliverables.
- **Experiment size.** The proposed 1,000 articles, 10,000-token vocabulary cap, seed 42, 50-token generation limit and 25 validation configurations are team choices. Adjust corpus size before freezing the data, and settle the experiment grid before evaluation. Training alone supplies vocabulary and counts.
- **Sprint commitment.** R01–R10 map the academic requirements to P01–P09 and their supporting tasks. T01–T22 cover the planned work through packaging on 30 December. The central and individual backlogs define task ownership. P10 has no assigned sprint task. See the [requirements traceability table](07-requirements-traceability.md), [Product Backlog](../planning/01-product-backlog.md) and [Sprint Backlog](../planning/02-sprint-01-backlog.md).

## Scope Change Control

1. Record the requested change, the assignment requirement or optional item it serves, and the affected task IDs.
2. The Product Owner and affected developers review academic relevance, effort, dependencies and the effect on the 31 December deadline. Seek instructor clarification for any proposed change to an academic requirement.
3. Record the decision and rationale. For accepted changes, update this scope, traceability and affected central and individual backlog entries together. Retain existing IDs and responsibilities unless the decision explicitly justifies a change.
4. If capacity falls short, defer optional work first. Preserve both models, validation, final test evaluation, generation and the report.

**Revision history.** Version 1.2 consolidates the scope lists, distinguishes the assignment from team defaults, and ties optional work and change decisions to the existing backlogs.
