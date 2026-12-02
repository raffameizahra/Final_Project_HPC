import csv
from pathlib import Path
import matplotlib.pyplot as plt

source = Path("benchmark/synthetic_benchmark_k5_summary.csv")
output = Path("benchmark/graphs_k5")
output.mkdir(parents=True, exist_ok=True)

with source.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

datasets = sorted({int(r["N"]) for r in rows})
threads_list = [1, 2, 4, 8]

def get_row(n, mode, threads):
    for r in rows:
        if (int(r["N"]) == n and r["mode"] == mode
                and int(r["threads"]) == threads):
            return r
    return None

# GRAPH 1: Execution Time
plt.figure(figsize=(10, 6))

for n in datasets:
    sequential = get_row(n, "Sequential", 1)
    x = [0] + threads_list
    y = [float(sequential["mean_ms"])]
    for t in threads_list:
        r = get_row(n, "OpenMP", t)
        y.append(float(r["mean_ms"]))
    plt.plot(x, y, marker="o", label=f"N={n:,}")

plt.xticks([0, 1, 2, 4, 8], ["Sequential", "1", "2", "4", "8"])
plt.xlabel("Execution Configuration")
plt.ylabel("Execution Time (ms)")
plt.title("Sequential vs OpenMP Execution Time (K=5)")
plt.yscale("log")
plt.grid(True, alpha=0.3)
plt.legend(title="Dataset Size")
plt.tight_layout()
plt.savefig(output / "execution_time.png", dpi=300)
plt.close()

# GRAPH 2: Speedup
plt.figure(figsize=(10, 6))

for n in datasets:
    values = [
        float(get_row(n, "OpenMP", t)["speedup"])
        for t in threads_list
    ]
    plt.plot(threads_list, values, marker="o", label=f"N={n:,}")

plt.axhline(1, linestyle="--", label="Sequential baseline")
plt.xticks(threads_list)
plt.xlabel("Number of Threads")
plt.ylabel("Speedup")
plt.title("OpenMP Speedup Comparison (K=5)")
plt.grid(True, alpha=0.3)
plt.legend(title="Dataset Size")
plt.tight_layout()
plt.savefig(output / "speedup.png", dpi=300)
plt.close()

# GRAPH 3: Parallel Efficiency
plt.figure(figsize=(10, 6))

for n in datasets:
    values = [
        float(get_row(n, "OpenMP", t)["efficiency_percent"])
        for t in threads_list
    ]
    plt.plot(threads_list, values, marker="o", label=f"N={n:,}")

plt.axhline(100, linestyle="--", label="100% efficiency")
plt.xticks(threads_list)
plt.xlabel("Number of Threads")
plt.ylabel("Efficiency (%)")
plt.title("OpenMP Parallel Efficiency (K=5)")
plt.grid(True, alpha=0.3)
plt.legend(title="Dataset Size")
plt.tight_layout()
plt.savefig(output / "efficiency.png", dpi=300)
plt.close()

print("GRAPH GENERATION COMPLETED")
print("Output folder:", output)
for file in sorted(output.glob("*.png")):
    print(file)

