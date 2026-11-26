import argparse
import csv
import os
import numpy as np


def generate_neural_dataset(
    n_trials: int,
    n_channels: int,
    n_samples: int,
    noise_level: float,
    domain_shift: float,
    seed: int,
):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    labels = rng.integers(0, 4, size=n_trials)

    # Class-specific oscillatory and spatial signatures
    freqs = np.array([8.0, 12.0, 18.0, 26.0])
    spatial_bases = rng.normal(0.0, 1.0, size=(4, n_channels))
    spatial_bases /= np.linalg.norm(spatial_bases, axis=1, keepdims=True) + 1e-8

    # Domain shift rotates/scales channel gains and shifts phase
    channel_drift = 1.0 + domain_shift * np.sin(np.linspace(0.0, np.pi, n_channels))
    phase_drift = domain_shift * 0.65

    X = np.zeros((n_trials, n_channels, n_samples), dtype=np.float64)
    for idx, y in enumerate(labels):
        freq = freqs[y]
        wave = np.sin(2.0 * np.pi * freq * t + phase_drift * (idx % 3)) + 0.45 * np.cos(
            2.0 * np.pi * (freq * 0.5) * t
        )
        signal = np.outer(spatial_bases[y] * channel_drift, wave)
        noise = rng.normal(0.0, noise_level, size=(n_channels, n_samples))
        X[idx] = signal + noise

    return X, labels


def extract_baseline_features(X: np.ndarray) -> np.ndarray:
    # Simple per-channel variance and mean across time
    mean_f = np.mean(X, axis=2)
    var_f = np.var(X, axis=2)
    return np.hstack([mean_f, var_f])


def extract_foundation_features(X: np.ndarray) -> np.ndarray:
    # Multi-scale spectral energy + spatial covariance summary ("foundation" representation)
    n_trials, n_channels, n_samples = X.shape
    fft_mag = np.abs(np.fft.rfft(X, axis=2)) / max(1, n_samples)
    band_low = np.mean(fft_mag[:, :, 1:6], axis=2)
    band_mid = np.mean(fft_mag[:, :, 6:14], axis=2)
    band_high = np.mean(fft_mag[:, :, 14:25], axis=2)
    rms_f = np.sqrt(np.mean(X**2, axis=2) + 1e-8)

    # Off-diagonal spatial correlation summary per trial
    corr_summary = np.zeros((n_trials, n_channels), dtype=np.float64)
    for i in range(n_trials):
        cmat = np.corrcoef(X[i])
        cmat = np.nan_to_num(cmat, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(cmat, 0.0)
        corr_summary[i] = np.mean(np.abs(cmat), axis=1)

    return np.hstack([rms_f, band_low, band_mid, band_high, corr_summary])


def fit_ridge_classifier(feats: np.ndarray, labels: np.ndarray, reg: float = 1e-2):
    n_samples, n_dim = feats.shape
    X_aug = np.hstack([feats, np.ones((n_samples, 1), dtype=np.float64)])
    Y_onehot = np.zeros((n_samples, 4), dtype=np.float64)
    Y_onehot[np.arange(n_samples), labels] = 1.0

    gram = X_aug.T @ X_aug + reg * np.eye(n_dim + 1, dtype=np.float64)
    W = np.linalg.solve(gram, X_aug.T @ Y_onehot)
    return W


def predict_classifier(W: np.ndarray, feats: np.ndarray) -> np.ndarray:
    X_aug = np.hstack([feats, np.ones((feats.shape[0], 1), dtype=np.float64)])
    scores = X_aug @ W
    return np.argmax(scores, axis=1)


def evaluate_decoding(
    noise_level: float,
    n_trials: int = 320,
    n_channels: int = 16,
    n_samples: int = 128,
    seed: int = 42,
):
    # Source (clean / low shift) training set + target (noisy / shifted) evaluation & few-shot adaptation split
    X_src, y_src = generate_neural_dataset(
        n_trials=n_trials,
        n_channels=n_channels,
        n_samples=n_samples,
        noise_level=0.15,
        domain_shift=0.0,
        seed=seed,
    )
    X_tgt, y_tgt = generate_neural_dataset(
        n_trials=n_trials,
        n_channels=n_channels,
        n_samples=n_samples,
        noise_level=noise_level,
        domain_shift=0.45,
        seed=seed + 100,
    )

    split = n_trials // 4
    X_adapt, y_adapt = X_tgt[:split], y_tgt[:split]
    X_test, y_test = X_tgt[split:], y_tgt[split:]

    # Baseline decoder trained on source features and tested zero-shot on target
    base_src_f = extract_baseline_features(X_src)
    base_test_f = extract_baseline_features(X_test)
    W_base = fit_ridge_classifier(base_src_f, y_src, reg=1e-2)
    base_acc = float(np.mean(predict_classifier(W_base, base_test_f) == y_test))

    # Foundation representation with lightweight target adaptation blend
    fnd_src_f = extract_foundation_features(X_src)
    fnd_adapt_f = extract_foundation_features(X_adapt)
    fnd_test_f = extract_foundation_features(X_test)

    W_fnd_src = fit_ridge_classifier(fnd_src_f, y_src, reg=1e-2)
    W_fnd_adapt = fit_ridge_classifier(fnd_adapt_f, y_adapt, reg=5e-2)
    W_fnd_merged = 0.65 * W_fnd_src + 0.35 * W_fnd_adapt
    adap_acc = float(np.mean(predict_classifier(W_fnd_merged, fnd_test_f) == y_test))

    gain = adap_acc - base_acc
    return base_acc, adap_acc, gain, y_test, predict_classifier(W_base, base_test_f), predict_classifier(W_fnd_merged, fnd_test_f)


def write_eval_csv(out_csv: str, y_true: np.ndarray, y_base: np.ndarray, y_adap: np.ndarray):
    out_dir = os.path.dirname(os.path.abspath(out_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Trial", "True_Label", "Baseline_Pred", "Adapted_Pred", "Baseline_Correct", "Adapted_Correct"])
        for idx in range(len(y_true)):
            t_lbl = int(y_true[idx])
            b_lbl = int(y_base[idx])
            a_lbl = int(y_adap[idx])
            writer.writerow([idx, t_lbl, b_lbl, a_lbl, int(b_lbl == t_lbl), int(a_lbl == t_lbl)])


def main():
    parser = argparse.ArgumentParser(description="Neural Decoding & Foundation Benchmark")
    parser.add_argument("--noise-level", type=float, default=0.50)
    parser.add_argument("--n-trials", type=int, default=320)
    parser.add_argument("--n-channels", type=int, default=16)
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv", type=str, default="")
    args = parser.parse_args()

    base_acc, adap_acc, gain, y_test, y_base, y_adap = evaluate_decoding(
        noise_level=args.noise_level,
        n_trials=args.n_trials,
        n_channels=args.n_channels,
        n_samples=args.n_samples,
        seed=args.seed,
    )

    print(
        f"Noise_Level={args.noise_level:.3f} Baseline_Acc={base_acc:.4f} Adapted_Acc={adap_acc:.4f} Gain={gain:+.4f}"
    )

    if args.out_csv:
        write_eval_csv(args.out_csv, y_test, y_base, y_adap)


if __name__ == "__main__":
    main()
