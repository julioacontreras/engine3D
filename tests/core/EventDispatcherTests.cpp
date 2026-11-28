#include <catch2/catch_test_macros.hpp>

#include <vector>

#include "core/EventDispatcher.h"

using engine::EventDispatcher;
using engine::Subscription;

namespace {
struct Ping {
    int value = 0;
};
struct Pong {
    int value = 0;
};
}  // namespace

TEST_CASE("Listeners receive only their event type, in subscription order", "[events]") {
    EventDispatcher events;
    std::vector<int> calls;
    events.subscribe<Ping>([&](const Ping& p) { calls.push_back(p.value); });
    events.subscribe<Ping>([&](const Ping& p) { calls.push_back(p.value * 10); });
    events.subscribe<Pong>([&](const Pong& p) { calls.push_back(-p.value); });

    events.publish(Ping{2});
    REQUIRE(calls == std::vector<int>{2, 20});
    events.publish(Pong{3});
    REQUIRE(calls == std::vector<int>{2, 20, -3});
    REQUIRE(events.listener_count<Ping>() == 2);
    REQUIRE(events.listener_count<Pong>() == 1);
}

TEST_CASE("Publishing a type without listeners is a no-op", "[events]") {
    EventDispatcher events;
    events.publish(Ping{1});
    REQUIRE(events.listener_count<Ping>() == 0);
}

TEST_CASE("Unsubscribe stops delivery; invalid handles are ignored", "[events]") {
    EventDispatcher events;
    int a = 0, b = 0;
    Subscription sa = events.subscribe<Ping>([&](const Ping&) { ++a; });
    events.subscribe<Ping>([&](const Ping&) { ++b; });
    REQUIRE(sa);

    events.unsubscribe(sa);
    events.unsubscribe(sa);              // twice is fine
    events.unsubscribe(Subscription{});  // invalid is fine
    events.publish(Ping{});
    REQUIRE(a == 0);
    REQUIRE(b == 1);
}

TEST_CASE("A listener can unsubscribe itself and others during dispatch", "[events]") {
    EventDispatcher events;
    int first = 0, second = 0;
    Subscription s1, s2;
    s1 = events.subscribe<Ping>([&](const Ping&) {
        ++first;
        events.unsubscribe(s1);
        events.unsubscribe(s2);
    });
    s2 = events.subscribe<Ping>([&](const Ping&) { ++second; });

    events.publish(Ping{});
    REQUIRE(first == 1);
    REQUIRE(second == 0);  // removed before its turn in the same dispatch
    REQUIRE(events.listener_count<Ping>() == 0);

    events.publish(Ping{});
    REQUIRE(first == 1);
}

TEST_CASE("A listener added during dispatch runs from the next publish", "[events]") {
    EventDispatcher events;
    int late = 0;
    bool added = false;
    events.subscribe<Ping>([&](const Ping&) {
        if (!added) {
            added = true;
            events.subscribe<Ping>([&](const Ping&) { ++late; });
        }
    });
    events.publish(Ping{});
    REQUIRE(late == 0);
    REQUIRE(events.listener_count<Ping>() == 2);
    events.publish(Ping{});
    REQUIRE(late == 1);
}

TEST_CASE("Listeners can publish other and the same event types", "[events]") {
    EventDispatcher events;
    std::vector<int> order;
    events.subscribe<Ping>([&](const Ping& p) {
        order.push_back(p.value);
        if (p.value < 3) events.publish(Ping{p.value + 1});
        events.publish(Pong{p.value});
    });
    events.subscribe<Pong>([&](const Pong& p) { order.push_back(100 + p.value); });

    events.publish(Ping{1});
    REQUIRE(order == std::vector<int>{1, 2, 3, 103, 102, 101});
}

TEST_CASE("Subscriptions from separate dispatchers are independent", "[events]") {
    EventDispatcher a, b;
    int hits = 0;
    a.subscribe<Ping>([&](const Ping&) { ++hits; });
    b.publish(Ping{});
    REQUIRE(hits == 0);
    a.publish(Ping{});
    REQUIRE(hits == 1);
}
