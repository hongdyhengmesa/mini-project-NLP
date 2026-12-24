# Experiment Plan

**Status:** Draft for team review | **Version:** 1.1 | **Date:** 2026-12-24

Use validation only to compare k = 0.01, 0.05, 0.1, 0.5, 1.0 and lambda vectors (unigram to 4-gram):

| A | B | C | D | E |
|---|---|---|---|---|
| .25,.25,.25,.25 | .1,.2,.3,.4 | .05,.1,.25,.6 | .4,.3,.2,.1 | .15,.35,.35,.15 |

25 proposed runs. Record run ID, k, four weights, validation token count, perplexity, runtime and status. Choose lowest validation perplexity; break ties by configuration ID. Freeze before final test. If capacity is limited, document reduced grid before evaluation. No results yet.
