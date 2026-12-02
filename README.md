# Customer Segmentation using K-Means and OpenMP



## Project Overview



This project implements a customer segmentation system using the K-Means clustering algorithm and parallel computing with OpenMP.



The project uses the Online Retail dataset to perform customer segmentation based on Recency, Frequency, and Monetary (RFM) features. The main objective is to compare sequential and parallel implementations and analyze their performance.



## Dataset



- Dataset: Online Retail

- Number of customers after preprocessing: 4,338

- Features: Recency, Frequency, Monetary (RFM)

- Preprocessing: Data cleaning, RFM feature extraction, and feature scaling.



## Algorithm Configuration



| Parameter | Value |

|---|---|

| Algorithm | K-Means |

| Number of clusters (K) | 4 |

| Maximum iterations | 300 |

| Random seed | 42 |

| Convergence tolerance | 0.0001 |

| Distance metric | Euclidean |



## Implementations



1. Sequential K-Means using C++.

2. Parallel K-Means using OpenMP.



OpenMP configurations:

- 1 thread

- 2 threads

- 4 threads

- 8 threads



## Project Structure



```text

customer-segmentation-kmeans-openmp/

├── benchmark/

├── dataset/

│   ├── raw/

│   └── processed/

├── docs/

├── report/

│   └── graphs/

├── results/

├── screenshots/

├── src/

│   ├── cpp/

│   │   └── kmeans/

│   └── python/

├── compare_clusters.py

├── .gitignore

└── README.md

```



## Validation



Sequential and OpenMP implementations were compared using the same dataset and configuration.



Validation result:

- Sequential customers: 4,338

- OpenMP customers: 4,338

- Different cluster assignments: 0

- Identical assignments: True



## Performance Evaluation



Performance evaluation includes:

- Execution time

- Speedup

- Parallel efficiency

- CPU utilization

- Parallel overhead



Benchmark results and graphs are available in the `benchmark/` and `report/` directories.



## Tools and Technologies



- C++17

- OpenMP

- Python

- Pandas

- NumPy

- Matplotlib

- GCC / MSYS2 UCRT64



## How to Compile



Compile the Sequential implementation:



```bash

g++ -std=c++17 -O2 -Wall -Wextra -pedantic src/cpp/kmeans/kmeans_sequential.cpp -o src/cpp/kmeans/kmeans_sequential.exe

```



Compile the OpenMP implementation:



```bash

g++ -std=c++17 -O2 -fopenmp src/cpp/kmeans/kmeans_openmp.cpp -o src/cpp/kmeans/kmeans_openmp.exe

```



## How to Run



Run Sequential:



```bash

./src/cpp/kmeans/kmeans_sequential.exe

```



Run OpenMP:



```bash

./src/cpp/kmeans/kmeans_openmp.exe

```



## Academic Project



This repository contains the implementation, dataset processing scripts, benchmark results, and documentation for the project:



**Optimasi Kinerja Sistem Segmentasi Pelanggan Berbasis K-Means Menggunakan Parallel Computing OpenMP.**

