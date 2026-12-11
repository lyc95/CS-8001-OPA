#!/usr/bin/env bash
# Copy the generated figures and tables into report/ (Overleaf needs them inside the project).
# Run from the repository root after scripts/analyze.py, scripts/plot_results.py and scripts/analyze_supplement.py.
set -euo pipefail
for f in curve outcomes seed_variance overfitting success_vs_steps val_l1_vs_success efficiency_fit \
         threshold_sensitivity start_state_difficulty qualitative train_loss; do
  cp "outputs/figures/$f.pdf" report/figures/
done
cp outputs/supplement_80k/figures/steps_n196.pdf report/figures/supplement_steps_n196.pdf
cp outputs/summary.tex report/tables/summary.tex
echo "assets synced"
