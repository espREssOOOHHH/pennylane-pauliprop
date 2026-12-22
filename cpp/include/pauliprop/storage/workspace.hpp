#ifndef PENNYLANE_PAULIPROP_STORAGE_WORKSPACE_HPP
#define PENNYLANE_PAULIPROP_STORAGE_WORKSPACE_HPP

#include <atomic>
#include <cstddef>
#include <limits>
#include <memory_resource>
#include <optional>
#include <stdexcept>
#include <string>

namespace pauliprop {

class ResourceLimitError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

// Counts requested live allocation bytes. Resources are scoped to one native
// call and destroyed after all workers and their scratch buffers have exited.
class WorkspaceResource final : public std::pmr::memory_resource {
  public:
    explicit WorkspaceResource(std::optional<std::size_t> limit = std::nullopt) noexcept
        : limit_{limit.value_or(std::numeric_limits<std::size_t>::max())} {}

    [[nodiscard]] std::size_t peak_bytes() const noexcept {
        return peak_.load(std::memory_order_relaxed);
    }

  private:
    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        auto before = live_.load(std::memory_order_relaxed);
        do {
            if (bytes > limit_ - before) {
                throw ResourceLimitError(
                    "Execution exceeded max_workspace_bytes: requested=" + std::to_string(bytes) +
                    " live=" + std::to_string(before) + " limit=" + std::to_string(limit_));
            }
        } while (!live_.compare_exchange_weak(before, before + bytes, std::memory_order_relaxed));

        void* result = nullptr;
        try {
            result = std::pmr::new_delete_resource()->allocate(bytes, alignment);
        } catch (...) {
            live_.fetch_sub(bytes, std::memory_order_relaxed);
            throw;
        }
        const auto total = before + bytes;
        auto peak = peak_.load(std::memory_order_relaxed);
        while (total > peak &&
               !peak_.compare_exchange_weak(peak, total, std::memory_order_relaxed)) {
        }
        return result;
    }

    void do_deallocate(void* address, std::size_t bytes, std::size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(address, bytes, alignment);
        live_.fetch_sub(bytes, std::memory_order_relaxed);
    }

    [[nodiscard]] bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }

    std::size_t limit_;
    std::atomic<std::size_t> live_{0};
    std::atomic<std::size_t> peak_{0};
};

} // namespace pauliprop

#endif // PENNYLANE_PAULIPROP_STORAGE_WORKSPACE_HPP
