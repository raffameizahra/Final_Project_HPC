#include <iostream>
#include <omp.h>

int main() {
    double minDelta = 1.0;

    for (int i = 0; i < 100000; i++) {
        double start = omp_get_wtime();
        double end = omp_get_wtime();
        double delta = end - start;

        if (delta > 0.0 && delta < minDelta) {
            minDelta = delta;
        }
    }

    std::cout << "Minimum observed timer interval: "
              << minDelta * 1000000.0
              << " microseconds" << std::endl;

    return 0;
}
