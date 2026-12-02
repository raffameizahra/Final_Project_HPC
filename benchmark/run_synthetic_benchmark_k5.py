from pathlib import Path
import subprocess
import csv
import re
import os
import random
import statistics
import time

ROOT = Path(".")
DATASETS = [
    ROOT / "dataset/synthetic/customer_rfm_10000.csv",
    ROOT / "dataset/synthetic/customer_rfm_100000.csv",
    ROOT / "dataset/synthetic/customer_rfm_500000.csv",
    ROOT / "dataset/synthetic/customer_rfm_1000000.csv",
]

SEQ = ROOT / "src/cpp/kmeans/kmeans_sequential_k5.exe"
OMP = ROOT / "src/cpp/kmeans/kmeans_openmp_k5.exe"

REPEATS = 5
THREADS = [1, 2, 4, 8]
RAW_FILE = ROOT / "benchmark/synthetic_benchmark_k5_raw.csv"
SUMMARY_FILE = ROOT / "benchmark/synthetic_benchmark_k5_summary.csv"

def run_program(exe, dataset, mode, threads=1):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    start = time.perf_counter()
    result = subprocess.run(
        [str(exe), str(dataset)],
        capture_output=True,
        text=True,
        env=env
    )
    elapsed = (time.perf_counter() - start) * 1000

    if result.returncode != 0:
        raise RuntimeError(
            f"{mode} failed on {dataset}:\n{result.stdout}\n{result.stderr}"
        )

    output = result.stdout + "\n" + result.stderr

    match_time = re.search(
        r"Execution\s*Time\s*:\s*([\d.]+)\s*ms",
        output,
        re.IGNORECASE
    )
    match_iter = re.search(
        r"Iterations\s*:\s*(\d+)",
        output,
        re.IGNORECASE
    )

    if not match_time or not match_iter:
        raise RuntimeError(
            f"Cannot parse execution time/iterations:\n{output}"
        )

    return float(match_time.group(1)), int(match_iter.group(1))


def main():
    if not SEQ.exists() or not OMP.exists():
        raise FileNotFoundError(
            "Sequential/OpenMP executable not found."
        )

    for dataset in DATASETS:
        if not dataset.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset}")

    jobs = []

    for dataset in DATASETS:
        n = int(re.search(r"(\d+)\.csv$", dataset.name).group(1))
        jobs.append((n, dataset, "Sequential", 1))

        for p in THREADS:
            jobs.append((n, dataset, "OpenMP", p))

    random.Random(42).shuffle(jobs)

    raw_rows = []

    total = len(jobs) * (REPEATS + 1)
    current = 0

    print("Starting synthetic benchmark...")
    print(f"Configurations: {len(jobs)}")
    print(f"Warm-up: 1 | Repeats: {REPEATS}")
    print(f"Total executions: {total}\n")

    for n, dataset, mode, p in jobs:
        exe = SEQ if mode == "Sequential" else OMP

        for run in range(REPEATS + 1):
            current += 1
            ms, iterations = run_program(
                exe, dataset, mode, p
            )

            if run == 0:
                print(
                    f"[{current}/{total}] Warm-up "
                    f"{mode} N={n} threads={p}"
                )
                continue

            raw_rows.append({
                "N": n,
                "mode": mode,
                "threads": p,
                "run": run,
                "execution_ms": ms,
                "iterations": iterations
            })

            print(
                f"[{current}/{total}] {mode} "
                f"N={n} threads={p} "
                f"run={run} time={ms:.4f} ms"
            )

    with RAW_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=raw_rows[0].keys())
        writer.writeheader()
        writer.writerows(raw_rows)

    summary = []

    for n in sorted(set(row["N"] for row in raw_rows)):
        seq_times = [
            row["execution_ms"] for row in raw_rows
            if row["N"] == n and row["mode"] == "Sequential"
        ]
        baseline = statistics.mean(seq_times)

        for mode, p in [("Sequential", 1)] + [
            ("OpenMP", t) for t in THREADS
        ]:
            rows = [
                row for row in raw_rows
                if row["N"] == n
                and row["mode"] == mode
                and row["threads"] == p
            ]
            values = [row["execution_ms"] for row in rows]

            mean = statistics.mean(values)
            speedup = baseline / mean
            efficiency = speedup / p * 100

            summary.append({
                "N": n,
                "mode": mode,
                "threads": p,
                "runs": len(values),
                "mean_ms": mean,
                "median_ms": statistics.median(values),
                "stddev_ms": statistics.stdev(values),
                "speedup": speedup,
                "efficiency_percent": efficiency,
                "overhead_ms": mean - baseline,
                "mean_iterations": statistics.mean(
                    row["iterations"] for row in rows
                )
            })

    with SUMMARY_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print("\n===== BENCHMARK COMPLETED =====")
    print(f"Raw results: {RAW_FILE}")
    print(f"Summary: {SUMMARY_FILE}")

    for row in summary:
        print(
            f"N={row['N']:>8} | {row['mode']:<10} "
            f"| threads={row['threads']} "
            f"| mean={row['mean_ms']:.4f} ms "
            f"| speedup={row['speedup']:.4f} "
            f"| efficiency={row['efficiency_percent']:.2f}%"
        )


if __name__ == "__main__":
    main()


