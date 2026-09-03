# Predicting Remaining Useful Life of EV Batteries Using Deep Learning

> Design of an Intelligent System for Predicting the Remaining Useful Life of Electric Vehicle Batteries Using Deep Learning

## Overview

This project frames battery Remaining Useful Life (RUL) prediction as a **survival analysis** problem rather than a simple point-estimate regression. Instead of predicting a single number for "cycles until failure," the models estimate a full survival function over time, which better captures the uncertainty and censored nature of real battery degradation data.

Deep learning architectures (GRU, LSTM, and Transformer, combined in different configurations) are used as feature extractors to learn latent temporal patterns from battery charge/discharge cycles. Their outputs feed into a **Multi-Task Logistic Regression (MTLR)** survival head, which converts the learned representations into event probabilities over discrete time intervals and produces the final survival/risk estimates.

## Motivation

Accurately predicting when a lithium-ion battery will reach end-of-life is critical for electric vehicle battery management, maintenance scheduling, warranty policies, and reducing replacement costs. Battery degradation is highly nonlinear and depends on operating conditions such as temperature, current rate, and charge/discharge patterns — conditions that traditional and purely statistical models struggle to capture. This project explores whether combining deep feature extraction with a survival-analysis output layer can outperform classical survival models on real battery cycling data.

## Dataset

The data comes from a **Toyota lithium-ion battery cycling dataset**:
- 373 cells originally, reduced to **362 cells** after removing noisy/mislabeled samples
- Nominal capacity: 1.1 Ah, nominal voltage: 3.3 V
- Cycling performed at 30°C, discharge following a CC–CV protocol
- Cells grouped into 4 production-batch groups (G1–G4); G1 and G4 were cycled to full failure (80% capacity fade), while G2 and G3 were stopped at 120 cycles, producing **censored data** — a key reason survival analysis fits this problem well
- Failure time range across the dataset: ~101 to 2235 cycles

Separate feature sets and models were built for the **charge** phase and the **discharge** phase.

## Models

| Data phase | Proposed architecture | File |
|---|---|---|
| Charge | GRU-LSTM Hybrid (Concatenation) | `GRU_LSTM_Hybrid_Charge.py` |
| Discharge | GRU-LSTM Hybrid (Sequential) | `GRU_LSTM_Hybrid_Discharge.py` |
| Charge | LSTM-Transformer | `LSTM_Transformer_Charge.py` |
| Discharge | LSTM-Transformer | `LSTM_Transformer_Discharge.py` |

All architectures share the same MTLR survival head, so the comparison isolates the effect of the feature-extraction backbone (recurrent-only vs. recurrent+attention vs. recurrent+Transformer).

**Baselines compared against:** CoxPH, CoxTime, DeepHit, and MTLR (with hand-crafted features, from prior literature).

## Training Setup

- Optimizer: Adam, learning rate selected via learning-rate search (final: 0.01)
- Framework: `torchtuples` (PyCox ecosystem)
- Time discretization: 10 intervals (`num_durations=10`)
- Batch size: 256, up to 300 epochs, with early stopping on validation performance
- Each experiment repeated **30 times** (`n_exp=30`) and results reported as mean ± standard deviation for statistical reliability

## Evaluation Metrics

- **T-AUC** — time-dependent Area Under the Curve
- **C-Index** — concordance index (ranking quality of risk predictions)
- **IBS** — Integrated Brier Score (calibration/error of the predicted survival probabilities over time)

## Results

### Charge phase

| Model | T-AUC ↑ | C-Index ↑ | IBS ↓ |
|---|---|---|---|
| CoxTime | 0.919 ± 0.027 | 0.832 ± 0.033 | 0.028 ± 0.006 |
| CoxPH | 0.889 ± 0.060 | 0.798 ± 0.015 | 0.035 ± 0.001 |
| DeepHit | 0.730 ± 0.076 | 0.823 ± 0.044 | 0.085 ± 0.012 |
| MTLR | 0.809 ± 0.058 | 0.844 ± 0.024 | 0.040 ± 0.007 |
| **GRU-LSTM-Hybrid (Concatenation)** | **0.989 ± 0.006** | **0.914 ± 0.015** | 0.028 ± 0.005 |
| **GRU-LSTM-Hybrid (Attention)** | 0.985 ± 0.008 | 0.914 ± 0.018 | **0.028 ± 0.004** |

### Discharge phase

| Model | T-AUC ↑ | C-Index ↑ | IBS ↓ |
|---|---|---|---|
| CoxTime | 0.929 ± 0.018 | 0.853 ± 0.021 | 0.051 ± 0.009 |
| CoxPH | 0.896 ± 0.037 | 0.826 ± 0.020 | 0.056 ± 0.012 |
| DeepHit | 0.866 ± 0.059 | 0.816 ± 0.046 | 0.076 ± 0.020 |
| MTLR | 0.922 ± 0.029 | 0.835 ± 0.025 | 0.051 ± 0.009 |
| **LSTM-Transformer** | **0.983 ± 0.007** | 0.904 ± 0.021 | **0.029 ± 0.004** |
| **GRU-LSTM-Hybrid (Sequential)** | 0.979 ± 0.016 | **0.912 ± 0.025** | 0.033 ± 0.008 |

The proposed deep-learning-backed survival models consistently outperform the classical/reference baselines across all three metrics, in both the charge and discharge scenarios.

## Key Takeaways

- Modeling battery degradation as **time-to-event** (rather than a single RUL number) better reflects real-world uncertainty and handles censored cycling data naturally.
- Combining recurrent architectures (GRU/LSTM) with attention or Transformer components improves the model's ability to capture complex temporal degradation patterns.
- Keeping the survival head (MTLR) fixed while varying the feature-extraction backbone allows for a fair, controlled architecture comparison.

## Limitations & Future Work

- Model generalization is sensitive to the quality/diversity of real battery data (noise, limited operating conditions).
- The dataset covers a specific chemistry and cycling protocol; broader coverage of fast/slow charging patterns and environmental conditions would improve generalizability.
- Time is discretized for the survival output; interpolation is used for smoothing, which may need finer tuning for some applications.
- Suggested future directions include transfer learning/domain adaptation to other battery chemistries and operating profiles.

## Repository Structure

```
.
├── GRU_LSTM_Hybrid_Charge.py       # GRU-LSTM hybrid model (charge data)
├── GRU_LSTM_Hybrid_Discharge.py    # GRU-LSTM hybrid model (discharge data)
├── LSTM_Transformer_Charge.py      # LSTM-Transformer model (charge data)
├── LSTM_Transformer_Discharge.py   # LSTM-Transformer model (discharge data)
└── README.md
```
## References
The baseline models (CoxPH, CoxTime, DeepHit, MTLR) used for comparison in this work, along with their reported performance figures, are drawn from the following sources. All credit for these baseline results belongs to the original authors — they are cited here for context and comparison, not reproduced.
- J. Xue, L. Wei, D. Jiang, F. Sheng, R. Greiner, and J. Zhang, "Survival Analysis with Machine Learning for Predicting Li-ion Battery Remaining Useful Life," arXiv preprint arXiv:2503.13558, 2025.

## Keywords

Deep Learning, Survival Analysis, Battery RUL Prediction, Multi-Task Logistic Regression, Electric Vehicles, Remaining Useful Life

## License

No license has been added yet. Consider adding an MIT License if you want others to freely use and build on this work.
