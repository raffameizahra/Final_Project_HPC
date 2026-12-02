import csv

with open("results/sequential_clusters.csv", newline="") as f:
    sequential = list(csv.DictReader(f))

with open("results/openmp_clusters.csv", newline="") as f:
    openmp = list(csv.DictReader(f))

print("Sequential rows:", len(sequential))
print("OpenMP rows:", len(openmp))

differences = []

for a, b in zip(sequential, openmp):
    if a["CustomerIndex"] != b["CustomerIndex"] or a["Cluster"] != b["Cluster"]:
        differences.append((a["CustomerIndex"], a["Cluster"], b["Cluster"]))

print("Different assignments:", len(differences))
print("Identical:", len(sequential) == len(openmp) and len(differences) == 0)
print("First differences:", differences[:10])