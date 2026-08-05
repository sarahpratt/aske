# Ask-E Rebuttal Viewer

Self-contained package: the Ask-E eval dashboards (5 main t=5 runs) plus the
answer-key robustness analyses from the rebuttal.

## Run

    ./serve.sh          # http://localhost:8000
    ./serve.sh 9000     # custom port

(`python3 -m http.server` under the hood; file:// won't work — fetch() needs http.)

## Pages

- `index.html` — model comparison. Difficulty distribution uses the
  3-Gemini-consensus + LLM-equivalence-check grading with five components:
  Too Easy / Calibrated / Too Hard / No Final Question / Answer Keys Disagree.
- `eval.html?model=<run>` — per-model detail: pairwise heatmaps (accuracy,
  difficulty, No Final Question, Answer Keys Disagree) and the conversation
  explorer (click any heatmap cell).
- `rebuttal.html` — outcome distributions under 4 gradings, 3-Gemini-key
  agreement table, per-rollout grading browser, and the rebuttal figures.

## Data

- `eval_results_clean/` — index + per-model summaries and conversations.
- `rebuttal_data/` — per-rollout gradings (`gradings_<run>.json`) and
  `gradings_summary.json` (per-grading counts, key-agreement summaries,
  regrade/equiv pass summaries).
- `plots/` — the rebuttal figures (PNG).
