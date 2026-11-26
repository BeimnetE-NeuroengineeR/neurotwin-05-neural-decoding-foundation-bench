# Neural Decoding & Foundation Benchmark (`neurotwin-05-neural-decoding-foundation-bench`)

Benchmark a linear time-domain baseline decoder against a multi-scale spectral-spatial foundation representation with lightweight target adaptation across observation noise and channel-drift regimes in **Python**.

![Neural Decoding & Foundation Benchmark Results](figures/main_result.png)

## Scientific Motivation & Overview

Neural decoders deployed across sessions, subjects, or recording hardware face observation noise and spatial/phase drift that degrade zero-shot performance. Combining frequency-band and spatial-correlation features with lightweight target adaptation helps recover decoding accuracy under moderate shifts.

This project implements:

1. A synthetic 4-class multi-channel oscillatory neural generator (`src/neural_decoding_bench.py`) modeling clean source trials and target trials with channel gain/phase drift (`domain_shift = 0.45`) and configurable observation noise (`Noise_Level`).
2. A comparison between a zero-shot ridge decoder on basic per-channel mean/variance features (`Baseline_Acc`) and a ridge decoder on multi-scale FFT band power, RMS, and off-diagonal spatial correlation blended with few-shot target adaptation (`Adapted_Acc`).
3. A sanity verification gate (`tests/verify_gate.py`) and a noise sweep (`scripts/run_noise_sweep.py`) across `Noise_Level` values from `0.10` to `1.10`.

## Repository Structure

- `src/neural_decoding_bench.py`: Synthetic multi-channel dataset generator, baseline/foundation feature extractors, ridge classifier, target adaptation blend, and CSV exporter.
- `scripts/run_noise_sweep.py`: Sweeps `Noise_Level` across `[0.10, 0.30, 0.50, 0.80, 1.10]`, saves `results/noise_sweep.csv` and `results/eval_noise0.50.csv`, and generates `figures/main_result.png`.
- `tests/verify_gate.py`: Verification gate confirming CLI execution, 240-trial test evaluation CSV output, `[0, 1]` accuracy bounds, and `Gain` consistency.
- `results/`: Generated sweep and per-trial evaluation CSV outputs (`noise_sweep.csv`, `eval_noise0.50.csv`).
- `figures/main_result.png`: Two-panel summary figure comparing `Baseline_Acc` and `Adapted_Acc` alongside adaptation `Gain` across noise levels.
- `data/.gitkeep`: Placeholder directory for external or benchmark datasets.

## Sweep Results (320 trials, 240 test trials, `domain_shift = 0.45`)

| Noise Level | Baseline Acc | Adapted Acc | Gain |
| :--- | :--- | :--- | :--- |
| `0.1` | `0.4958` | `0.7500` | `+0.2542` |
| `0.3` | `0.4917` | `0.7500` | `+0.2583` |
| `0.5` | `0.4333` | `0.7875` | `+0.3542` |
| `0.8` | `0.3667` | `0.5958` | `+0.2292` |
| `1.1` | `0.3292` | `0.3542` | `+0.0250` |

## Key Findings & Conclusions

- **Substantial gains across low-to-moderate noise:** `Adapted_Acc` reaches `0.7500` at `Noise_Level = 0.1` and `0.3` and peaks at `0.7875` (`Gain = +0.3542`) at `Noise_Level = 0.5`, outperforming the zero-shot baseline (`0.4333`).
- **Graceful degradation up to `0.8` noise:** At `Noise_Level = 0.8`, the adapted decoder maintains `0.5958` accuracy (`+0.2292` over `0.3667`).
- **High-noise saturation floor:** At `Noise_Level = 1.1`, heavy additive noise overwhelms both feature sets (`0.3542` vs. `0.3292`, `Gain = +0.0250`).

## Next Steps for Future Researchers & Collaborators

1. **Ablate representation vs. adaptation:** Separate the accuracy contribution of multi-scale spectral/spatial features from the source/target weight blend ratio and adaptation sample count.
2. **Non-linear and pre-trained sequence encoders:** Benchmark temporal convolutional, transformer, or cross-subject foundation models against linear ridge readouts.
3. **Real-world biosignal datasets:** Validate on public EEG, ECoG, or spike-sorting benchmarks with genuine cross-session and cross-subject domain shifts.
4. **Closed-loop decoding integration:** Feed decoded state probabilities or confidence scores into adaptive stimulation controllers from earlier sprint modules.

## How to Run Locally

```bash
python3 tests/verify_gate.py
python3 scripts/run_noise_sweep.py
```
