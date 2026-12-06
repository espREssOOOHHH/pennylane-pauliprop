#ifndef PENNYLANE_PAULIPROP_RUNTIME_ORDERED_WORKERS_HPP
#define PENNYLANE_PAULIPROP_RUNTIME_ORDERED_WORKERS_HPP

#include <algorithm>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>

namespace pauliprop {
namespace runtime_detail {

// Some supported libc++ builds lack jthread. Keep the join guarantee even if
// spawning a later worker fails.
class WorkerThreads {
  public:
    explicit WorkerThreads(std::size_t count) { threads_.reserve(count); }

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
    std::vector<std::thread> threads_;
};

} // namespace runtime_detail

// Work must mutate only state owned by its index. Failures are rethrown in
// input order after all started workers finish.
template <typename Work>
void for_ordered_workers(std::size_t count, std::size_t threads, const Work& work) {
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
    std::vector<Failure> failures(workers, Failure{count, {}});
    const auto work_range = [&](std::size_t worker) {
        const auto block = count / workers;
        const auto extra = count % workers;
        const auto begin = (worker * block) + std::min(extra, worker);
        const auto end = begin + block + static_cast<std::size_t>(worker < extra);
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
        runtime_detail::WorkerThreads background{workers - 1};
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

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_RUNTIME_ORDERED_WORKERS_HPP
