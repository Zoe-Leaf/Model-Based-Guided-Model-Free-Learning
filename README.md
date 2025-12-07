MB-guided two-step analysis
===========================

Requirements
------------
- Python 3.10+
- numpy, pandas, matplotlib, scipy, scikit-learn, tqdm

Data layout
-----------
- Place raw files under `magic_carpet/choices/` and `spaceship/choices/` at the project root (each CSV per subject).

Usage
-----
- Run all experiments: `python experiment/run_all.py`
- Or run one module:
  - Behavior signatures: `python experiment/experiment_1_behavior.py`
  - Parameter fitting: `python experiment/experiment_2_fitting.py`
  - Bayesian selection: `python experiment/experiment_3_bayesian_model_selection.py`

Outputs
-------
- Results and figures are saved to `experiment/results/`.
