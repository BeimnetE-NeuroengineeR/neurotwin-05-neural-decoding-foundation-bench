import os
import re
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_line(line: str) -> dict:
    match = re.search(
        r"Noise_Level=([0-9.]+)\s+Baseline_Acc=([0-9.]+)\s+Adapted_Acc=([0-9.]+)\s+Gain=([+-]?[0-9.]+)",
        line,
    )
    if not match:
        raise ValueError(f"Could not parse benchmark summary line: {line}")
    return {
        "Noise_Level": float(match.group(1)),
        "Baseline_Acc": float(match.group(2)),
        "Adapted_Acc": float(match.group(3)),
        "Gain": float(match.group(4)),
    }


def main():
    print("Running Project 5: Neural Decoding Noise & Shift Sweep...")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    py_src = os.path.join(repo_root, "src/neural_decoding_bench.py")
    results_dir = os.path.join(repo_root, "results")
    figures_dir = os.path.join(repo_root, "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    noise_levels = [0.10, 0.30, 0.50, 0.80, 1.10]
    rows = []

    for nl in noise_levels:
        proc = subprocess.run(
            ["python3", py_src, "--noise-level", str(nl), "--n-trials", "320"],
            capture_output=True,
            text=True,
            check=True,
        )
        rows.append(parse_line(proc.stdout.strip()))

    df = pd.DataFrame(rows)
    sweep_csv = os.path.join(results_dir, "noise_sweep.csv")
    df.to_csv(sweep_csv, index=False)

    eval_csv = os.path.join(results_dir, "eval_noise0.50.csv")
    subprocess.run(
        ["python3", py_src, "--noise-level", "0.50", "--n-trials", "320", "--out-csv", eval_csv],
        capture_output=True,
        text=True,
        check=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    ax0 = axes[0]
    ax0.plot(df["Noise_Level"], df["Baseline_Acc"], marker="o", lw=1.8, label="Baseline Decoder")
    ax0.plot(df["Noise_Level"], df["Adapted_Acc"], marker="s", lw=1.8, linestyle="--", label="Adapted Foundation Decoder")
    ax0.set_title("Decoding Accuracy Across Observation Noise")
    ax0.set_xlabel("Noise Level")
    ax0.set_ylabel("Accuracy")
    ax0.set_ylim(0.0, 1.05)
    ax0.legend(loc="best")
    ax0.grid(True, linestyle=":", alpha=0.5)

    ax1 = axes[1]
    ax1.bar(df["Noise_Level"].astype(str), df["Gain"], width=0.5)
    ax1.axhline(0.0, lw=1.0, color="black")
    ax1.set_title("Adaptation Gain Across Noise Levels")
    ax1.set_xlabel("Noise Level")
    ax1.set_ylabel("Accuracy Gain (Adapted - Baseline)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_png = os.path.join(figures_dir, "main_result.png")
    plt.savefig(out_png)

    print("\nNeural Decoding Sweep Results:")
    print(df.to_string(index=False))
    print("\nSaved sweep to results/noise_sweep.csv and plot to figures/main_result.png!")


if __name__ == "__main__":
    main()
