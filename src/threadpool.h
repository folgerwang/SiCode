// Fixed-size hybrid spin/futex thread pool for low-latency parallel_for (hundreds of dispatches per token)
// without burning CPU cores during concurrent NVMe I/O or GPU waits.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <thread>
#include <vector>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#define QW_CPU_PAUSE() _mm_pause()
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define QW_CPU_PAUSE() _mm_pause()
#else
#define QW_CPU_PAUSE() ((void)0)
#endif

class ThreadPool {
public:
    explicit ThreadPool(int n = 0) {
        if (n <= 0) n = (int)std::thread::hardware_concurrency();
        n_ = n;
        for (int i = 1; i < n_; i++) workers_.emplace_back([this, i] { worker(i); });
    }
    ~ThreadPool() {
        stop_ = true;
        gen_.fetch_add(1, std::memory_order_seq_cst);
        gen_.notify_all();
        for (auto& t : workers_) t.join();
    }
    int size() const { return n_; }

    // Runs fn(begin, end) over [0, n) split into contiguous chunks, one per thread.
    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)>& fn, int64_t min_chunk = 1) {
        int nt = (int)std::min<int64_t>(n_, (n + min_chunk - 1) / min_chunk);
        if (nt <= 1) { if (n > 0) fn(0, n); return; }
        job_ = &fn;
        job_n_ = n;
        job_threads_ = nt;
        // Every worker acknowledges every dispatch (even without a chunk), so a late worker can never
        // observe the parameters of a newer dispatch.
        pending_.store(n_ - 1, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) gen_.notify_all();
        run_chunk(0);
        int spins = 0;
        while (pending_.load(std::memory_order_acquire) != 0) {
            if (++spins < 2000) QW_CPU_PAUSE();
            else std::this_thread::yield();
        }
    }

private:
    void run_chunk(int i) {
        int64_t b = job_n_ * i / job_threads_, e = job_n_ * (i + 1) / job_threads_;
        if (b < e) (*job_)(b, e);
    }
    void worker(int i) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                for (int spins = 0; spins < 8000; spins++) {
                    QW_CPU_PAUSE();
                    g = gen_.load(std::memory_order_acquire);
                    if (g != seen) break;
                }
                while (g == seen) {
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    g = gen_.load(std::memory_order_seq_cst);
                    if (g == seen) {
                        gen_.wait(seen, std::memory_order_acquire);
                        g = gen_.load(std::memory_order_acquire);
                    }
                    sleeping_.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
            seen = g;
            if (stop_) return;
            if (i < job_threads_) run_chunk(i);
            pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    int n_;
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int64_t, int64_t)>* job_ = nullptr;
    int64_t job_n_ = 0;
    int job_threads_ = 0;
};
