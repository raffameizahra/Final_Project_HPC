#include <iostream>
#include <chrono>

int main() {
    using Clock = std::chrono::steady_clock;

    auto period = Clock::period::num * 1.0 /
                  Clock::period::den;

    auto minDelta = Clock::duration::max();

    for (int i = 0; i < 100000; i++) {
        auto start = Clock::now();
        auto end = Clock::now();

        auto delta = end - start;

        if (delta > Clock::duration::zero() &&
            delta < minDelta) {
            minDelta = delta;
        }
    }

    std::cout << "Clock period: "
              << period * 1e9 << " ns" << std::endl;

    std::cout << "Minimum observed interval: "
              << std::chrono::duration<double, std::micro>(
                     minDelta
                 ).count()
              << " microseconds" << std::endl;
}
