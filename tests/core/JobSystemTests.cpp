#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/JobSystem.h"

using namespace engine;
using namespace std::chrono_literals;

TEST_CASE("InlineFunction stores, moves and destroys its callable", "[jobs]") {
    static int alive = 0;
    struct Probe {
        int* hits;
        Probe(int* h) : hits(h) { ++alive; }
        Probe(Probe&& o) noexcept : hits(o.hits) { ++alive; }
        ~Probe() { --alive; }
        void operator()() { ++*hits; }
    };
    int hits = 0;
    {
        JobFunction f{Probe(&hits)};
        REQUIRE(alive == 1);
        JobFunction g = std::move(f);
        REQUIRE(alive == 1);
        REQUIRE_FALSE(f);
        g();
        REQUIRE(hits == 1);
    }
    REQUIRE(alive == 0);
}

TEST_CASE("Jobs from many threads all run once and counters reach zero", "[jobs]") {
    JobSystem js;
    js.init({.worker_count = 4, .job_capacity = 64});
    constexpr int kThreads = 6, kPerThread = 2000;
    std::atomic<int> sum{0};
    JobCounter counter;
    std::vector<std::thread> producers;
    for (int t = 0; t < kThreads; ++t) {
        producers.emplace_back([&] {
            // 64 slots for 12000 jobs: submitters regularly wait for free slots.
            for (int i = 0; i < kPerThread; ++i) {
                js.submit([&sum] { sum.fetch_add(1, std::memory_order_relaxed); },
                          static_cast<JobPriority>(i % 3), &counter);
            }
        });
    }
    for (auto& p : producers) p.join();
    js.wait(counter);
    REQUIRE(counter.done());
    REQUIRE(sum.load() == kThreads * kPerThread);
    js.shutdown();
}

TEST_CASE("Jobs that submit and wait on jobs (nested) do not deadlock", "[jobs]") {
    JobSystem js;
    js.init({.worker_count = 3, .job_capacity = 32});
    std::atomic<int> leaves{0};
    JobCounter outer;
    for (int i = 0; i < 20; ++i) {
        js.submit(
            [&] {
                JobCounter inner;
                for (int k = 0; k < 40; ++k) js.submit([&leaves] { leaves.fetch_add(1); }, JobPriority::Background, &inner);
                js.wait(inner);  // a worker helps with any queued job meanwhile
            },
            JobPriority::Background, &outer);
    }
    js.wait(outer);
    REQUIRE(leaves.load() == 20 * 40);
}

TEST_CASE("parallel_for visits every index exactly once", "[jobs]") {
    JobSystem js;
    js.init({.worker_count = 4});
    std::vector<std::atomic<int>> visits(1000);
    js.parallel_for(1000, [&](std::uint32_t i) { visits[i].fetch_add(1); }, JobPriority::High);
    for (auto& v : visits) REQUIRE(v.load() == 1);
}

TEST_CASE("High-priority jobs run before queued background jobs", "[jobs]") {
    JobSystem js;
    js.init({.worker_count = 1});
    std::atomic<bool> release{false};
    JobCounter blocker;
    js.submit([&] { while (!release.load()) std::this_thread::sleep_for(1ms); }, JobPriority::Background, &blocker);
    std::this_thread::sleep_for(20ms);  // the single worker is busy now
    std::vector<int> order;
    std::mutex m;
    JobCounter all;
    for (int i = 0; i < 3; ++i) {
        js.submit([&] { std::lock_guard l(m); order.push_back(2); }, JobPriority::Background, &all);
    }
    js.submit([&] { std::lock_guard l(m); order.push_back(0); }, JobPriority::High, &all);
    release = true;
    js.wait(all);
    REQUIRE(order.size() == 4);
    REQUIRE(order.front() == 0);
}

TEST_CASE("The main thread waiting runs only high-priority jobs itself", "[jobs]") {
    JobSystem js;
    js.init({.worker_count = 1});
    std::atomic<bool> release{false};
    js.submit([&] { while (!release.load()) std::this_thread::sleep_for(1ms); }, JobPriority::Background);
    std::this_thread::sleep_for(20ms);
    const auto main_id = std::this_thread::get_id();
    std::atomic<bool> bg_on_main{false}, high_on_main{false};
    JobCounter c;
    js.submit([&] { bg_on_main = std::this_thread::get_id() == main_id; }, JobPriority::Background, &c);
    js.submit([&] { high_on_main = std::this_thread::get_id() == main_id; }, JobPriority::High, &c);
    std::thread releaser([&] {
        std::this_thread::sleep_for(50ms);
        release = true;
    });
    js.wait(c);
    releaser.join();
    REQUIRE(high_on_main.load());
    REQUIRE_FALSE(bg_on_main.load());
}

TEST_CASE("Continuations posted by jobs run on the main thread at run_main_thread_tasks", "[jobs]") {
    JobSystem js;
    js.init({.worker_count = 2, .main_queue_capacity = 16});
    const auto main_id = std::this_thread::get_id();
    std::atomic<int> ran{0};
    std::atomic<bool> wrong_thread{false};
    JobCounter c;
    for (int i = 0; i < 40; ++i) {  // more than the ring holds: exercises the overflow
        js.submit(
            [&] {
                js.post_to_main([&] {
                    if (std::this_thread::get_id() != main_id) wrong_thread = true;
                    ++ran;
                });
            },
            JobPriority::Normal, &c);
    }
    js.wait(c);
    REQUIRE(ran.load() == 0);  // nothing runs until the main thread asks
    REQUIRE(js.run_main_thread_tasks(10) == 10);
    REQUIRE(ran.load() == 10);
    js.run_main_thread_tasks();
    REQUIRE(ran.load() == 40);
    REQUIRE_FALSE(wrong_thread.load());
    REQUIRE(js.stats().main_tasks_queued == 0);
}

TEST_CASE("Shutdown runs pending jobs, drops pending callbacks, then runs jobs inline", "[jobs]") {
    std::atomic<int> ran{0};
    std::atomic<int> callbacks{0};
    auto state = std::make_shared<int>(7);
    {
        JobSystem js;
        js.init({.worker_count = 2, .job_capacity = 256});
        JobCounter c;
        for (int i = 0; i < 200; ++i) {
            js.submit(
                [&, i] {
                    std::this_thread::sleep_for(100us);
                    ++ran;
                    if (i % 10 == 0) js.submit([&] { ++ran; }, JobPriority::Background);  // added during the drain
                },
                JobPriority::Background, &c);
        }
        js.post_to_main([state, &callbacks] { ++callbacks; });
        js.shutdown();  // no wait(): shutdown itself drains
        REQUIRE(c.done());
        REQUIRE(ran.load() == 220);
        REQUIRE(callbacks.load() == 0);
        REQUIRE(state.use_count() == 1);  // the dropped callback released its capture

        JobCounter after;
        js.submit([&] { ++ran; }, JobPriority::Normal, &after);
        REQUIRE(after.done());
        REQUIRE(ran.load() == 221);
    }
}

TEST_CASE("Background jobs leave two workers free for frame-critical work", "[jobs]") {
    JobSystem js;
    js.init({.worker_count = 4});  // at most 2 on background jobs
    std::atomic<int> running{0}, peak{0};
    std::atomic<bool> release{false};
    JobCounter bg;
    for (int i = 0; i < 8; ++i) {
        js.submit(
            [&] {
                const int now = ++running;
                int p = peak.load();
                while (now > p && !peak.compare_exchange_weak(p, now)) {
                }
                while (!release.load()) std::this_thread::sleep_for(1ms);
                --running;
            },
            JobPriority::Background, &bg);
    }
    std::this_thread::sleep_for(30ms);
    // Both remaining workers are free: a High job runs at once, not after the loads.
    std::atomic<bool> high_ran{false};
    JobCounter hc;
    js.submit([&] { high_ran = true; }, JobPriority::High, &hc);
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!high_ran && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
    REQUIRE(high_ran.load());
    REQUIRE(peak.load() == 2);
    release = true;
    js.wait(bg);
    REQUIRE(peak.load() == 2);
}
