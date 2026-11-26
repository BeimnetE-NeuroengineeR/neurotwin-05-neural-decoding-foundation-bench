import csv
import math
import os
import re
import subprocess


def test_neural_decoding_gate():
    print("Running Project 5 Sanity Check: Neural Decoding & Foundation Benchmark...")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    py_src = os.path.join(repo_root, "src/neural_decoding_bench.py")
    out_csv = os.path.join(repo_root, "results/gate_decoding.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    assert os.path.isfile(py_src), f"Missing Python source at {py_src}"

    proc = subprocess.run(
        [
            "python3",
            py_src,
            "--noise-level",
            "0.50",
            "--n-trials",
            "320",
            "--out-csv",
            out_csv,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    line = proc.stdout.strip()
    print(line)

    match = re.search(
        r"Noise_Level=([0-9.]+)\s+Baseline_Acc=([0-9.]+)\s+Adapted_Acc=([0-9.]+)\s+Gain=([+-]?[0-9.]+)",
        line,
    )
    assert match is not None, f"Could not parse benchmark line: {line}"

    base_acc = float(match.group(2))
    adap_acc = float(match.group(3))
    gain = float(match.group(4))

    assert 0.0 <= base_acc <= 1.0, f"Baseline_Acc out of bounds: {base_acc}"
    assert 0.0 <= adap_acc <= 1.0, f"Adapted_Acc out of bounds: {adap_acc}"
    assert math.isfinite(gain) and abs(gain - (adap_acc - base_acc)) < 1e-3, "Gain mismatch"

    assert os.path.isfile(out_csv), "Trial evaluation CSV was not created"
    with open(out_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 240, f"Expected 240 test rows, got {len(rows)}"
    for r in rows:
        assert int(r["Baseline_Correct"]) in (0, 1)
        assert int(r["Adapted_Correct"]) in (0, 1)

    os.remove(out_csv)
    print("Neural decoding benchmark gate passed! All 240 test trials valid.")


if __name__ == "__main__":
    test_neural_decoding_gate()
