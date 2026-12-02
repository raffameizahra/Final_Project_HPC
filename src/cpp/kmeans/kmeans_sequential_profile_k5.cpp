
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <chrono>
#include <iomanip>
#include <algorithm>

using namespace std;

const int K = 5;
const int FEATURES = 3;
const int MAX_ITERATIONS = 300;
const double TOLERANCE = 0.0001;
const unsigned int RANDOM_SEED = 42;

using Point = vector<double>;
using Dataset = vector<Point>;

Dataset loadCSV(const string& filename) {
    Dataset data;
    ifstream file(filename);

    if (!file.is_open()) {
        cerr << "ERROR: Cannot open input file: "
             << filename << endl;
        return data;
    }

    string line;
    getline(file, line); // Skip CSV header

    int lineNumber = 1;

    while (getline(file, line)) {
        lineNumber++;

        if (line.empty()) {
            continue;
        }

        stringstream ss(line);
        string value;
        Point point;

        try {
            // Skip CustomerID
            if (!getline(ss, value, ',')) continue;

            // Read Recency, Frequency, Monetary
            for (int j = 0; j < FEATURES; j++) {
                if (!getline(ss, value, ',')) {
                    point.clear();
                    break;
                }

                point.push_back(stod(value));
            }

            if (point.size() == FEATURES) {
                data.push_back(point);
            } else {
                cerr << "WARNING: Invalid CSV row "
                     << lineNumber << endl;
            }
        }
        catch (const exception& e) {
            cerr << "WARNING: Invalid data at row "
                 << lineNumber << ": " << e.what() << endl;
        }
    }

    file.close();
    return data;
}

double euclideanDistance(const Point& a, const Point& b) {
    double sum = 0.0;

    for (int j = 0; j < FEATURES; j++) {
        double diff = a[j] - b[j];
        sum += diff * diff;
    }

    return sqrt(sum);
}

// Same initialization method as OpenMP implementation
Dataset initializeCentroids(const Dataset& data) {
    Dataset centroids;

    mt19937 generator(RANDOM_SEED);

    vector<int> indices(data.size());

    for (int i = 0; i < static_cast<int>(data.size()); i++) {
        indices[i] = i;
    }

    shuffle(indices.begin(), indices.end(), generator);

    for (int c = 0; c < K; c++) {
        centroids.push_back(data[indices[c]]);
    }

    return centroids;
}

int main(int argc, char* argv[]) {
    string inputFile =
        "dataset/processed/customer_rfm_scaled.csv";

    if (argc >= 2) {
        inputFile = argv[1];
    }

    Dataset data = loadCSV(inputFile);

    if (data.empty()) {
        cerr << "ERROR: Dataset is empty or invalid."
             << endl;
        return 1;
    }

    if (data.size() < K) {
        cerr << "ERROR: Dataset has fewer rows than K."
             << endl;
        return 1;
    }

    cout << "Dataset loaded: "
         << data.size() << " customers" << endl;

    auto initStart = chrono::steady_clock::now();
    Dataset centroids = initializeCentroids(data);
    auto initEnd = chrono::steady_clock::now();

    double initializationMs =
        chrono::duration<double, milli>(initEnd - initStart).count();

    double assignmentMs = 0.0;
    double updateMs = 0.0;
    double convergenceMs = 0.0;

    vector<int> labels(data.size(), -1);
    vector<int> clusterCounts(K, 0);

    int iterations = 0;
    bool converged = false;

    auto start = chrono::high_resolution_clock::now();

    for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
        auto assignmentStart = chrono::steady_clock::now();
        iterations = iter + 1;

        // STEP 1: Sequential cluster assignment
        for (int i = 0;
             i < static_cast<int>(data.size()); i++) {

            double minDistance = 1e100;
            int bestCluster = 0;

            for (int c = 0; c < K; c++) {
                double distance =
                    euclideanDistance(data[i], centroids[c]);

                if (distance < minDistance) {
                    minDistance = distance;
                    bestCluster = c;
                }
            }

            labels[i] = bestCluster;
        }

        auto assignmentEnd = chrono::steady_clock::now();
        assignmentMs += chrono::duration<double, milli>(
            assignmentEnd - assignmentStart
        ).count();

        auto updateStart = chrono::steady_clock::now();

        // STEP 2: Sequential accumulation
        Dataset newCentroids(
            K, Point(FEATURES, 0.0)
        );

        fill(
            clusterCounts.begin(),
            clusterCounts.end(),
            0
        );

        for (int i = 0;
             i < static_cast<int>(data.size()); i++) {

            int cluster = labels[i];

            clusterCounts[cluster]++;

            for (int j = 0; j < FEATURES; j++) {
                newCentroids[cluster][j] += data[i][j];
            }
        }

        // STEP 3: Update centroids
        for (int c = 0; c < K; c++) {
            if (clusterCounts[c] > 0) {
                for (int j = 0; j < FEATURES; j++) {
                    newCentroids[c][j] /=
                        clusterCounts[c];
                }
            } else {
                // Preserve old centroid for empty clusters
                newCentroids[c] = centroids[c];
            }
        }

        auto updateEnd = chrono::steady_clock::now();
        updateMs += chrono::duration<double, milli>(
            updateEnd - updateStart
        ).count();

        auto convergenceStart = chrono::steady_clock::now();

        // STEP 4: Check convergence
        double maxShift = 0.0;

        for (int c = 0; c < K; c++) {
            double shift =
                euclideanDistance(
                    centroids[c],
                    newCentroids[c]
                );

            maxShift = max(maxShift, shift);
        }

        auto convergenceEnd = chrono::steady_clock::now();
        convergenceMs += chrono::duration<double, milli>(
            convergenceEnd - convergenceStart
        ).count();

        centroids = newCentroids;

        if (maxShift < TOLERANCE) {
            converged = true;
            break;
        }
    }

    auto end = chrono::high_resolution_clock::now();

    double executionTime =
        chrono::duration<double, milli>(
            end - start
        ).count();

    // STEP 5: Display results
    cout << fixed << setprecision(6);

    cout << "\n===== K-MEANS SEQUENTIAL RESULTS ====="
         << endl;

    cout << "Dataset        : " << inputFile << endl;
    cout << "Customers      : " << data.size() << endl;
    cout << "Clusters       : " << K << endl;
    cout << "Iterations     : " << iterations << endl;

    cout << "Converged      : "
         << (converged ? "Yes" : "No") << endl;

    cout << "Execution mode : Sequential" << endl;
    cout << "Execution time : "
         << executionTime << " ms" << endl;

    cout << "\n===== SEQUENTIAL PROFILING =====" << endl;
    cout << "Initialization  : " << initializationMs << " ms" << endl;
    cout << "Assignment      : " << assignmentMs << " ms" << endl;
    cout << "Update          : " << updateMs << " ms" << endl;
    cout << "Convergence     : " << convergenceMs << " ms" << endl;
    cout << "Profile total   : "
         << initializationMs + assignmentMs + updateMs + convergenceMs
         << " ms" << endl;

    cout << "\nFinal centroids:" << endl;

    for (int c = 0; c < K; c++) {
        cout << "Cluster " << c << ": ";

        for (int j = 0; j < FEATURES; j++) {
            cout << centroids[c][j] << " ";
        }

        cout << "| Customers: "
             << clusterCounts[c] << endl;
    }

    // STEP 6: Save cluster assignments
    ofstream output("results/sequential_clusters.csv");

    if (!output.is_open()) {
        cerr << "ERROR: Cannot create output file."
             << endl;
        return 1;
    }

    output << "CustomerIndex,Cluster\n";

    for (int i = 0;
         i < static_cast<int>(labels.size()); i++) {

        output << i << "," << labels[i] << "\n";
    }

    output.close();

    cout << "\nCluster assignments saved to "
         << "results/sequential_clusters.csv"
         << endl;

    return 0;
}

