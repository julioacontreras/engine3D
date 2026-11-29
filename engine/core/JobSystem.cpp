#include "core/JobSystem.h"

#include <format>
#include <string>

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

thread_local const JobSystem* t_worker_of = nullptr;  // the system whose worker this thread is
void name_this_thread(const std::string& name) {
#if defined(__APPLE__)
    pthread_setname_np(name.c_str());
    // One step below the main thread (user interactive). "utility" for Background jobs was
    // measured and rejected: under Low Power Mode it confined loads to efficiency cores
    // and a Sponza load took 0.65-5.8 s instead of 0.3-0.4 s.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    ENGINE_PROFILE_THREAD_NAME(name.c_str());
}

}  // namespace

std::uint32_t JobSystem::default_worker_count() {
    const unsigned cores = std::thread::hardware_concurrency();
    if (cores <= 2) return 1;
    return std::min(cores - 2, 16u);
}

bool JobSystem::init(const JobSystemDesc& desc) {
    if (running()) return true;
    main_thread_ = std::this_thread::get_id();
    const std::uint32_t capacity = std::max<std::uint32_t>(desc.job_capacity, 16);
    jobs_ = std::vector<Job>(capacity);
    free_.clear();
    free_.reserve(capacity);
    for (std::uint32_t i = capacity; i > 0; --i) free_.push_back(i - 1);
    for (auto& q : queues_) {
        q.items.assign(capacity, 0);
        q.head = q.count = 0;
    }
    for (auto& c : queued_by_priority_) c.store(0, std::memory_order_relaxed);
    queued_ = 0;
    running_jobs_ = 0;
    running_background_ = 0;
    stopping_ = false;
    main_ring_ = std::vector<JobFunction>(std::max<std::uint32_t>(desc.main_queue_capacity, 16));
    main_head_ = main_count_ = 0;
    main_overflow_.clear();
    jobs_run_ = 0;
    jobs_run_inline_ = 0;

    const std::uint32_t n = desc.worker_count > 0 ? desc.worker_count : default_worker_count();
    max_background_ = n > 2 ? n - 2 : 1;
    running_.store(true, std::memory_order_release);
    workers_.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) workers_.emplace_back([this, i] { worker_main(i); });
    ENGINE_LOG_INFO("Job system: {} worker threads ({} cores), at most {} on background jobs, {} job slots", n,
                    std::thread::hardware_concurrency(), max_background_, capacity);
    return true;
}

void JobSystem::shutdown() {
    if (!running()) return;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    work_cv_.notify_all();
    for (std::thread& t : workers_) t.join();
    workers_.clear();
    // Jobs submitted from outside after the workers left ran inline, so nothing is queued.
    running_.store(false, std::memory_order_release);
    std::size_t dropped = 0;
    {
        std::lock_guard lock(main_mutex_);
        for (; main_count_ > 0; --main_count_, main_head_ = (main_head_ + 1) % main_ring_.size()) {
            main_ring_[main_head_].reset();
            ++dropped;
        }
        dropped += main_overflow_.size();
        main_overflow_.clear();
    }
    ENGINE_LOG_DEBUG("Job system shut down: {} jobs run ({} inline){}", jobs_run_.load(), jobs_run_inline_.load(),
                     dropped > 0 ? std::format("; {} main-thread callbacks dropped", dropped) : std::string());
}

bool JobSystem::is_worker_thread() const { return t_worker_of == this; }

void JobSystem::worker_main(std::uint32_t index) {
    t_worker_of = this;
    name_this_thread(std::format("Job worker {}", index));
    for (;;) {
        std::uint32_t slot = 0;
        {
            std::unique_lock lock(mutex_);
            work_cv_.wait(lock, [&] { return runnable_locked() || (stopping_ && running_jobs_ == 0 && queued_ == 0); });
            if (!pop_locked(JobPriority::Background, slot)) {
                // stopping_, nothing queued and nothing running that could add more.
                work_cv_.notify_all();  // let the other workers see it too
                break;
            }
        }
        execute(slot);
    }
    t_worker_of = nullptr;
}

bool JobSystem::runnable_locked() const {
    return queues_[0].count > 0 || queues_[1].count > 0 ||
           (queues_[2].count > 0 && running_background_ < max_background_);
}

bool JobSystem::pop_locked(JobPriority max_priority, std::uint32_t& out, bool ignore_cap) {
    for (std::size_t p = 0; p <= static_cast<std::size_t>(max_priority); ++p) {
        if (queues_[p].count == 0) continue;
        if (p == static_cast<std::size_t>(JobPriority::Background) && !ignore_cap &&
            running_background_ >= max_background_) {
            continue;
        }
        out = queues_[p].pop();
        if (p == static_cast<std::size_t>(JobPriority::Background)) ++running_background_;
        queued_by_priority_[p].fetch_sub(1, std::memory_order_relaxed);
        --queued_;
        ++running_jobs_;
        return true;
    }
    return false;
}

void JobSystem::execute(std::uint32_t slot) {
    Job& job = jobs_[slot];
    {
        ENGINE_PROFILE_SCOPE("Job");
        job.fn();
    }
    job.fn.reset();  // captured state goes before the counter says "done"
    JobCounter* counter = std::exchange(job.counter, nullptr);
    const bool background = job.priority == JobPriority::Background;  // read before the slot is freed
    bool wake_stoppers = false;
    {
        std::lock_guard lock(mutex_);
        free_.push_back(slot);
        --running_jobs_;
        if (background) --running_background_;
        wake_stoppers = stopping_ && running_jobs_ == 0 && queued_ == 0;
    }
    slot_cv_.notify_one();
    if (wake_stoppers || background) work_cv_.notify_all();  // a capped Background job may start now
    jobs_run_.fetch_add(1, std::memory_order_relaxed);
    finish(counter);
}

void JobSystem::finish(JobCounter* counter) {
    if (counter == nullptr) return;
    if (counter->pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        // The owner may destroy the counter from here on: only touch our own members.
        { std::lock_guard lock(wait_mutex_); }
        wait_cv_.notify_all();
    }
}

bool JobSystem::try_run_one(JobPriority max_priority, bool ignore_cap) {
    std::uint32_t slot = 0;
    {
        std::lock_guard lock(mutex_);
        if (!pop_locked(max_priority, slot, ignore_cap)) return false;
    }
    execute(slot);
    return true;
}

void JobSystem::submit(JobFunction job, JobPriority priority, JobCounter* counter) {
    if (counter != nullptr) counter->pending_.fetch_add(1, std::memory_order_acq_rel);
    const bool worker = is_worker_thread();
    std::unique_lock lock(mutex_);
    for (;;) {
        if (!running() || (stopping_ && !worker)) {
            // No workers (not started, or shut down): run on the caller.
            lock.unlock();
            job();
            job.reset();
            jobs_run_inline_.fetch_add(1, std::memory_order_relaxed);
            jobs_run_.fetch_add(1, std::memory_order_relaxed);
            finish(counter);
            return;
        }
        if (!free_.empty()) break;
        if (worker) {
            // Pool full: make room by running queued work here (waiting could deadlock if
            // every worker did the same).
            std::uint32_t slot = 0;
            if (pop_locked(JobPriority::Background, slot, /*ignore_cap=*/true)) {  // on this thread
                lock.unlock();
                execute(slot);
                lock.lock();
            } else {
                lock.unlock();
                job();
                job.reset();
                jobs_run_inline_.fetch_add(1, std::memory_order_relaxed);
                jobs_run_.fetch_add(1, std::memory_order_relaxed);
                finish(counter);
                return;
            }
        } else {
            slot_cv_.wait(lock, [&] { return !free_.empty() || !running(); });
        }
    }
    const std::uint32_t slot = free_.back();
    free_.pop_back();
    jobs_[slot].fn = std::move(job);
    jobs_[slot].counter = counter;
    jobs_[slot].priority = priority;
    const auto p = static_cast<std::size_t>(priority);
    queues_[p].push(slot);
    queued_by_priority_[p].fetch_add(1, std::memory_order_relaxed);
    ++queued_;
    lock.unlock();
    work_cv_.notify_one();
    if (waiters_.load(std::memory_order_acquire) > 0) {
        { std::lock_guard wl(wait_mutex_); }
        wait_cv_.notify_all();  // a waiter may help with it
    }
}

void JobSystem::wait(JobCounter& counter) {
    const JobPriority help = is_worker_thread() ? JobPriority::Background : JobPriority::High;
    auto helpable = [&] {
        for (std::size_t p = 0; p <= static_cast<std::size_t>(help); ++p) {
            if (queued_by_priority_[p].load(std::memory_order_relaxed) > 0) return true;
        }
        return false;
    };
    while (!counter.done()) {
        // Helping runs the job on this (already busy) thread: no extra concurrency, so the
        // Background cap does not apply. Without this, workers waiting inside Background
        // jobs on capped children would deadlock.
        if (try_run_one(help, /*ignore_cap=*/true)) continue;
        waiters_.fetch_add(1, std::memory_order_acq_rel);
        {
            std::unique_lock lock(wait_mutex_);
            wait_cv_.wait(lock, [&] { return counter.done() || helpable(); });
        }
        waiters_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void JobSystem::post_to_main(JobFunction task) {
    std::lock_guard lock(main_mutex_);
    if (main_ring_.empty() || main_count_ == main_ring_.size()) {
        if (!warned_main_overflow_) {
            warned_main_overflow_ = true;
            ENGINE_LOG_WARN("Job system: more than {} main-thread callbacks queued; the overflow allocates",
                            main_ring_.size());
        }
        main_overflow_.push_back(std::move(task));
        return;
    }
    main_ring_[(main_head_ + main_count_) % main_ring_.size()] = std::move(task);
    ++main_count_;
}

std::size_t JobSystem::run_main_thread_tasks(std::size_t max_tasks) {
    std::size_t available = 0;
    {
        std::lock_guard lock(main_mutex_);
        available = main_count_ + main_overflow_.size();
    }
    const std::size_t n = std::min(available, max_tasks);
    for (std::size_t i = 0; i < n; ++i) {
        JobFunction task;
        {
            std::lock_guard lock(main_mutex_);
            if (main_count_ > 0) {
                task = std::move(main_ring_[main_head_]);
                main_head_ = (main_head_ + 1) % main_ring_.size();
                --main_count_;
                // Overflowed callbacks are newer than everything in the ring: move the oldest in.
                if (!main_overflow_.empty()) {
                    main_ring_[(main_head_ + main_count_) % main_ring_.size()] = std::move(main_overflow_.front());
                    main_overflow_.erase(main_overflow_.begin());
                    ++main_count_;
                }
            } else if (!main_overflow_.empty()) {
                task = std::move(main_overflow_.front());
                main_overflow_.erase(main_overflow_.begin());
            } else {
                return i;
            }
        }
        task();  // outside the lock: it may post more
    }
    return n;
}

JobSystemStats JobSystem::stats() const {
    JobSystemStats s;
    s.jobs_run = jobs_run_.load(std::memory_order_relaxed);
    s.jobs_run_inline = jobs_run_inline_.load(std::memory_order_relaxed);
    {
        std::lock_guard lock(mutex_);
        s.queued = queued_;
    }
    {
        std::lock_guard lock(main_mutex_);
        s.main_tasks_queued = static_cast<std::uint32_t>(main_count_ + main_overflow_.size());
    }
    return s;
}

}  // namespace engine
