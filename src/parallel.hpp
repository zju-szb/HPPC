#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace hppc::detail {

template <class Work> void parallel_for(std::size_t count, int requested, const Work& work) {
    const std::size_t threads = std::min(count, static_cast<std::size_t>(std::max(requested, 1)));
    if (threads < 2) {
        for (std::size_t i = 0; i < count; ++i)
            work(i);
        return;
    }
    std::exception_ptr error;
    std::mutex error_mutex;
    auto block = [&](std::size_t thread) {
        try {
            for (std::size_t i = count * thread / threads; i < count * (thread + 1) / threads; ++i)
                work(i);
        } catch (...) {
            std::lock_guard<std::mutex> guard(error_mutex);
            if (!error)
                error = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    try {
        for (std::size_t thread = 1; thread < threads; ++thread)
            pool.emplace_back(block, thread);
    } catch (...) {
        for (auto& worker : pool)
            worker.join();
        throw;
    }
    block(0);
    for (auto& worker : pool)
        worker.join();
    if (error)
        std::rethrow_exception(error);
}

} // namespace hppc::detail
