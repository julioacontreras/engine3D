#pragma once

// Job system (Phase 5): a fixed pool of worker threads that run small jobs, with
// priorities, counters to wait on, and a queue of callbacks for the main thread.
//
// Design:
// - Workers: one per core minus two (the main thread, which also renders, and one core
//   left free for the OS, audio and the GPU driver's threads). On the M3 Pro (11 cores)
//   that is 9. On Apple platforms workers run at the "user initiated" QoS class, one step
//   below the main thread. At most workers - 2 run Background jobs at once, so
//   frame-critical jobs always find a free worker and a long load leaves cores for the
//   main thread and the GPU driver.
// - Queues: one FIFO per priority, all behind one mutex. Workers always take the
//   highest priority first, so frame-critical jobs never wait behind loading. Jobs are
//   coarse (a file decode, a texture transcode, a batch of work), so one lock is not a
//   bottleneck at this core count; work stealing can come later if profiles ask for it.
// - No allocation per job: jobs live in a fixed pool (JobSystemDesc::job_capacity) and
//   their callables in inline storage (kJobCallableSize bytes; a bigger capture is a
//   compile error: capture a pointer instead). When every slot is taken, a worker that
//   submits runs a queued job itself, and any other thread waits for a free slot.
// - JobCounter: the caller owns it; submit() increments it, a finished job decrements
//   it. wait() blocks until it reaches zero and helps meanwhile: a worker runs any queued
//   job, other threads (the main thread) run only High-priority jobs, so the main thread
//   is never stuck inside a long background decode.
// - Main-thread queue: post_to_main() queues a callback (from any thread) that runs the
//   next time the main thread calls run_main_thread_tasks(), at a safe point of the
//   frame (Application: before the scene update). Fixed ring; if it ever fills, the
//   overflow goes to a vector (allocates, logged once) rather than blocking a worker.
// - Shutdown: stops accepting new work from outside, runs every job still queued
//   (including jobs those jobs submit), joins the workers. Callbacks still waiting for
//   the main thread are destroyed without running: their owners may be gone.
//   After shutdown (or without init), submit() runs the job inline on the caller.
//
// Thread safety: every member function may be called from any thread unless noted.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace engine {

enum class JobPriority : std::uint8_t {
    High = 0,        // frame-critical: work the current frame waits for
    Normal = 1,      // gameplay work that should finish within a few frames
    Background = 2,  // asset loading and decoding
};
inline constexpr std::size_t kJobPriorityCount = 3;

// A callable stored in place (no heap). Move-only. Capacity in bytes.
template <std::size_t Capacity>
class InlineFunction {
public:
    InlineFunction() = default;
    template <typename F, typename D = std::decay_t<F>,
              typename = std::enable_if_t<!std::is_same_v<D, InlineFunction>>>
    InlineFunction(F&& f) {  // NOLINT(google-explicit-constructor): used like std::function
        static_assert(sizeof(D) <= Capacity,
                      "job callable too large for inline storage: capture a pointer or a smaller state");
        static_assert(alignof(D) <= alignof(std::max_align_t), "job callable over-aligned");
        static_assert(std::is_nothrow_move_constructible_v<D>, "job callable must be nothrow movable");
        static_assert(std::is_invocable_v<D&>, "job callable must be callable without arguments");
        ::new (static_cast<void*>(storage_)) D(std::forward<F>(f));
        ops_ = &kOps<D>;
    }
    InlineFunction(InlineFunction&& other) noexcept { move_from(other); }
    InlineFunction& operator=(InlineFunction&& other) noexcept {
        if (this != &other) {
            reset();
            move_from(other);
        }
        return *this;
    }
    InlineFunction(const InlineFunction&) = delete;
    InlineFunction& operator=(const InlineFunction&) = delete;
    ~InlineFunction() { reset(); }

    explicit operator bool() const { return ops_ != nullptr; }
    void operator()() { ops_->invoke(storage_); }
    void reset() {
        if (ops_ != nullptr) {
            ops_->destroy(storage_);
            ops_ = nullptr;
        }
    }

private:
    struct Ops {
        void (*invoke)(void*);
        void (*destroy)(void*);
        void (*move)(void* dst, void* src);  // move-constructs into dst, destroys src
    };
    template <typename D>
    static constexpr Ops kOps{
        [](void* p) { (*static_cast<D*>(p))(); },
        [](void* p) { static_cast<D*>(p)->~D(); },
        [](void* dst, void* src) {
            ::new (dst) D(std::move(*static_cast<D*>(src)));
            static_cast<D*>(src)->~D();
        },
    };
    void move_from(InlineFunction& other) {
        if (other.ops_ != nullptr) {
            other.ops_->move(storage_, other.storage_);
            ops_ = std::exchange(other.ops_, nullptr);
        }
    }

    alignas(std::max_align_t) std::byte storage_[Capacity];
    const Ops* ops_ = nullptr;
};

inline constexpr std::size_t kJobCallableSize = 64;
using JobFunction = InlineFunction<kJobCallableSize>;

// Counts unfinished jobs. Owned by the caller; it must outlive the jobs that use it.
// Reusable: once it is back at zero, submit more jobs with it.
class JobCounter {
public:
    JobCounter() = default;
    JobCounter(const JobCounter&) = delete;
    JobCounter& operator=(const JobCounter&) = delete;

    bool done() const { return pending_.load(std::memory_order_acquire) == 0; }
    std::uint32_t pending() const { return pending_.load(std::memory_order_acquire); }

private:
    friend class JobSystem;
    std::atomic<std::uint32_t> pending_{0};
};

struct JobSystemDesc {
    std::uint32_t worker_count = 0;     // 0 = default_worker_count()
    std::uint32_t job_capacity = 4096;  // jobs queued or running at once
    std::uint32_t main_queue_capacity = 1024;
};

struct JobSystemStats {
    std::uint64_t jobs_run = 0;       // since init
    std::uint64_t jobs_run_inline = 0;  // by submit() (pool full on a worker, or no workers)
    std::uint32_t queued = 0;         // right now, all priorities
    std::uint32_t main_tasks_queued = 0;
};

class JobSystem {
public:
    JobSystem() = default;
    ~JobSystem() { shutdown(); }
    JobSystem(const JobSystem&) = delete;
    JobSystem& operator=(const JobSystem&) = delete;

    // Starts the workers. The calling thread becomes the main thread (run_main_thread_tasks).
    bool init(const JobSystemDesc& desc = {});
    // Runs every queued job, joins the workers and drops pending main-thread callbacks.
    void shutdown();
    bool running() const { return running_.load(std::memory_order_acquire); }

    // Cores minus two (main thread, one free), at least 1, at most 16.
    static std::uint32_t default_worker_count();
    std::uint32_t worker_count() const { return static_cast<std::uint32_t>(workers_.size()); }
    // True on one of this system's worker threads.
    bool is_worker_thread() const;
    bool is_main_thread() const { return std::this_thread::get_id() == main_thread_; }

    // Queues `job`. If `counter` is given it is incremented now and decremented when the
    // job has finished (after the callable is destroyed).
    void submit(JobFunction job, JobPriority priority = JobPriority::Normal, JobCounter* counter = nullptr);

    // Blocks until `counter` is zero, running queued jobs meanwhile (see the header comment).
    void wait(JobCounter& counter);

    // Runs body(i) for i in [0, count) on the workers and the calling thread; returns when
    // all are done. `body` must be safe to call concurrently. Allocation-free.
    template <typename Body>
    void parallel_for(std::uint32_t count, Body&& body, JobPriority priority = JobPriority::Normal) {
        if (count == 0) return;
        ParallelState<std::remove_reference_t<Body>> state{&body, count};
        JobCounter counter;
        // One job per worker at most; each claims indices until none are left.
        const std::uint32_t helpers = std::min<std::uint32_t>(count - 1, worker_count());
        for (std::uint32_t i = 0; i < helpers; ++i) {
            submit([&state] { state.run(); }, priority, &counter);
        }
        state.run();
        wait(counter);
    }

    // Queues `task` for the main thread (from any thread).
    void post_to_main(JobFunction task);
    // Main thread only: runs up to `max_tasks` queued callbacks in FIFO order. Callbacks
    // posted while running are left for the next call. Returns the number run.
    std::size_t run_main_thread_tasks(std::size_t max_tasks = ~std::size_t{0});

    JobSystemStats stats() const;

private:
    template <typename Body>
    struct ParallelState {
        Body* body;
        std::uint32_t count;
        std::atomic<std::uint32_t> next{0};
        void run() {
            for (std::uint32_t i = next.fetch_add(1, std::memory_order_relaxed); i < count;
                 i = next.fetch_add(1, std::memory_order_relaxed)) {
                (*body)(i);
            }
        }
    };

    struct Job {
        JobFunction fn;
        JobCounter* counter = nullptr;
        JobPriority priority = JobPriority::Normal;
    };

    // Fixed-capacity FIFO of job indices.
    struct Ring {
        std::vector<std::uint32_t> items;
        std::uint32_t head = 0, count = 0;
        void push(std::uint32_t v) {
            items[(head + count) % items.size()] = v;
            ++count;
        }
        std::uint32_t pop() {
            const std::uint32_t v = items[head];
            head = static_cast<std::uint32_t>((head + 1) % items.size());
            --count;
            return v;
        }
    };

    void worker_main(std::uint32_t index);
    // With mutex_ held: pops the best job of priority <= max_priority, or returns false.
    bool pop_locked(JobPriority max_priority, std::uint32_t& out, bool ignore_cap = false);
    bool runnable_locked() const;  // a queued job may start now (Background cap respected)
    void execute(std::uint32_t slot);  // runs and frees a popped job (lock not held)
    // Pops and runs one job if one of priority <= max_priority is queued.
    bool try_run_one(JobPriority max_priority, bool ignore_cap = false);
    void finish(JobCounter* counter);

    std::vector<std::thread> workers_;
    std::thread::id main_thread_{};

    mutable std::mutex mutex_;          // guards jobs_ allocation, free_, queues_, stopping_
    std::condition_variable work_cv_;   // workers sleep here
    std::condition_variable slot_cv_;   // non-workers wait here for a free job slot
    std::vector<Job> jobs_;
    std::vector<std::uint32_t> free_;   // stack of free job slots
    Ring queues_[kJobPriorityCount];
    std::uint32_t queued_ = 0;
    std::atomic<std::uint32_t> queued_by_priority_[kJobPriorityCount] = {};  // mirrors queues_ (lock-free reads)
    std::uint32_t running_jobs_ = 0;
    std::uint32_t running_background_ = 0;
    std::uint32_t max_background_ = 1;
    bool stopping_ = false;
    std::atomic<bool> running_{false};

    std::mutex wait_mutex_;  // counters reaching zero (and new jobs) wake waiters through this
    std::condition_variable wait_cv_;
    std::atomic<std::uint32_t> waiters_{0};

    mutable std::mutex main_mutex_;
    std::vector<JobFunction> main_ring_;
    std::size_t main_head_ = 0, main_count_ = 0;
    std::vector<JobFunction> main_overflow_;
    bool warned_main_overflow_ = false;

    std::atomic<std::uint64_t> jobs_run_{0};
    std::atomic<std::uint64_t> jobs_run_inline_{0};
};

}  // namespace engine
