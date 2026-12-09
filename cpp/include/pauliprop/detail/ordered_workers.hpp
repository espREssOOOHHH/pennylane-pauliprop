#ifndef PENNYLANE_PAULIPROP_DETAIL_ORDERED_WORKERS_HPP
#define PENNYLANE_PAULIPROP_DETAIL_ORDERED_WORKERS_HPP

#include <algorithm>
#include <cstddef>
#include <exception>
#include <memory_resource>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace pauliprop {
namespace worker_detail {

// Some supported libc++ builds lack jthread. Keep the join guarantee even if
// spawning a later worker fails.
class WorkerThreads {
  public:
    WorkerThreads(std::size_t count, std::pmr::memory_resource* memory) : threads_{memory} {
        threads_.reserve(count);
    }

    WorkerThreads(const WorkerThreads&) = delete;
    WorkerThreads& operator=(const WorkerThreads&) = delete;

    ~WorkerThreads() {
        for (auto& worker : threads_) {
            worker.join();
        }
    }

    template <typename Work> void launch(const Work& work, std::size_t index) {
        threads_.emplace_back(work, index);
    }

  private:
    std::pmr::vector<std::thread> threads_;
};

inline std::size_t partition_start(std::size_t count, std::size_t workers, std::size_t index) {
    return (index * (count / workers)) + std::min(count % workers, index);
}

} // namespace worker_detail

// Work must mutate only state owned by its index. Failures are rethrown in
// input order after all started workers finish.
template <typename Work>
void for_ordered_workers(std::size_t count, std::size_t threads, const Work& work,
                         std::pmr::memory_resource* memory = std::pmr::get_default_resource()) {
    if (threads == 0) {
        throw std::invalid_argument("threads must be a positive integer");
    }
    const auto workers = std::min(count, threads);
    if (workers <= 1) {
        for (std::size_t index = 0; index < count; ++index) {
            work(index);
        }
        return;
    }

    struct Failure {
        std::size_t index;
        std::exception_ptr error;
    };
    std::pmr::vector<Failure> failures(workers, Failure{count, {}}, memory);
    const auto work_range = [&](std::size_t worker) {
        const auto begin = worker_detail::partition_start(count, workers, worker);
        const auto end = worker_detail::partition_start(count, workers, worker + 1);
        for (auto index = begin; index < end; ++index) {
            try {
                work(index);
            } catch (...) {
                failures[worker] = {index, std::current_exception()};
                break;
            }
        }
    };
    {
        worker_detail::WorkerThreads background{workers - 1, memory};
        for (std::size_t worker = 1; worker < workers; ++worker) {
            background.launch(work_range, worker);
        }
        work_range(0);
    }
    const auto failure =
        std::min_element(failures.begin(), failures.end(),
                         [](const auto& lhs, const auto& rhs) { return lhs.index < rhs.index; });
    if (failure->error) {
        std::rethrow_exception(failure->error);
    }
}

namespace worker_detail {

// Keep a bounded set of owning results and consume them in input order.
template <typename Compute, typename Consume>
void compute_ordered_windows(std::size_t count, std::size_t threads,
                             std::pmr::memory_resource* memory, const Compute& compute,
                             const Consume& consume) {
    if (threads <= 1 || count <= 1) {
        for (std::size_t index = 0; index < count; ++index) {
            consume(index, compute(index));
        }
        return;
    }
    struct Row {
        std::optional<std::invoke_result_t<const Compute&, std::size_t>> result;
        std::exception_ptr error;
    };
    const auto width = std::min(count, threads);
    std::pmr::vector<Row> window(width, memory);
    for (std::size_t begin = 0; begin < count;) {
        const auto active = std::min(width, count - begin);
        pauliprop::for_ordered_workers(
            active, threads,
            [&](std::size_t offset) {
                auto& row = window[offset];
                try {
                    row.result.emplace(compute(begin + offset));
                } catch (...) {
                    row.error = std::current_exception();
                }
            },
            memory);
        for (std::size_t offset = 0; offset < active; ++offset) {
            auto& row = window[offset];
            if (!row.result) {
                std::rethrow_exception(row.error);
            }
            consume(begin + offset, *row.result);
            row.result.reset();
        }
        begin += active;
    }
}

} // namespace worker_detail
} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_DETAIL_ORDERED_WORKERS_HPP
