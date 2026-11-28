#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

// A typed, synchronous event dispatcher.
//
//   EventDispatcher events;
//   Subscription s = events.subscribe<WindowResizedEvent>([&](const WindowResizedEvent& e) {
//       swapchain.resize(e.pixel_width, e.pixel_height);
//   });
//   events.publish(WindowResizedEvent{...});   // calls every listener of that type, in
//                                              // subscription order, before returning
//   events.unsubscribe(s);
//
// Any copyable struct can be an event type; no base class or registration is needed.
//
// Cost model: subscribe() may allocate (it stores the callable). publish() never
// allocates: it looks up the per-type channel by a dense index and calls the
// listeners. Publishing a type nobody listens to is a bounds check.
//
// Re-entrancy: a listener may publish (any type), subscribe or unsubscribe. A listener
// added during a dispatch first runs on the next publish of that type; a listener
// removed during a dispatch is not called again, even within the same dispatch.
//
// Threading: not thread-safe. Use it from the main thread. Work that happens on job
// threads (Phase 5) hands results back to the main thread before publishing.
namespace engine {

// Returned by subscribe(); pass to unsubscribe(). A default-constructed value is
// invalid and unsubscribing it is a no-op.
struct Subscription {
    std::uint32_t type = 0;
    std::uint32_t id = 0;  // 0 = invalid
    explicit operator bool() const { return id != 0; }
};

namespace detail {
inline std::atomic<std::uint32_t> g_next_event_type{0};

// Dense per-type index, assigned on first use and stable for the process lifetime.
template <typename E>
std::uint32_t event_type_id() {
    static const std::uint32_t id = g_next_event_type.fetch_add(1, std::memory_order_relaxed);
    return id;
}
}  // namespace detail

class EventDispatcher {
public:
    EventDispatcher() = default;
    EventDispatcher(const EventDispatcher&) = delete;
    EventDispatcher& operator=(const EventDispatcher&) = delete;
    EventDispatcher(EventDispatcher&&) = default;
    EventDispatcher& operator=(EventDispatcher&&) = default;

    // fn is called as fn(const E&).
    template <typename E, typename F>
    Subscription subscribe(F&& fn) {
        static_assert(std::is_invocable_v<F&, const E&>, "listener must be callable as fn(const E&)");
        Channel<E>& ch = channel<E>();
        const std::uint32_t id = next_id_++;
        typename Channel<E>::Listener listener{id, std::function<void(const E&)>(std::forward<F>(fn)), true};
        if (ch.dispatch_depth > 0) {
            ch.pending.push_back(std::move(listener));
        } else {
            ch.listeners.push_back(std::move(listener));
        }
        return Subscription{detail::event_type_id<E>(), id};
    }

    void unsubscribe(Subscription s) {
        if (!s || s.type >= channels_.size() || !channels_[s.type]) return;
        channels_[s.type]->remove(s.id);
    }

    template <typename E>
    void publish(const E& event) {
        Channel<E>* ch = find_channel<E>();
        if (ch == nullptr) return;
        ++ch->dispatch_depth;
        // Index loop: listeners is not resized while dispatch_depth > 0.
        const std::size_t count = ch->listeners.size();
        for (std::size_t i = 0; i < count; ++i) {
            auto& listener = ch->listeners[i];
            if (listener.active) listener.fn(event);
        }
        if (--ch->dispatch_depth == 0) ch->settle();
    }

    // Number of live listeners for E (pending ones included).
    template <typename E>
    std::size_t listener_count() const {
        const Channel<E>* ch = find_channel<E>();
        if (ch == nullptr) return 0;
        std::size_t n = ch->pending.size();
        for (const auto& l : ch->listeners) {
            if (l.active) ++n;
        }
        return n;
    }

private:
    struct ChannelBase {
        virtual ~ChannelBase() = default;
        virtual void remove(std::uint32_t id) = 0;
    };

    template <typename E>
    struct Channel final : ChannelBase {
        struct Listener {
            std::uint32_t id;
            std::function<void(const E&)> fn;
            // False once removed during a dispatch. The callable itself is destroyed
            // only in settle(), because it may be the one running right now.
            bool active;
        };
        std::vector<Listener> listeners;
        std::vector<Listener> pending;  // subscribed during a dispatch
        std::uint32_t dispatch_depth = 0;
        bool has_removed = false;

        void remove(std::uint32_t id) override {
            for (auto it = pending.begin(); it != pending.end(); ++it) {
                if (it->id == id) {
                    pending.erase(it);
                    return;
                }
            }
            for (auto it = listeners.begin(); it != listeners.end(); ++it) {
                if (it->id != id) continue;
                if (dispatch_depth > 0) {
                    it->active = false;
                    has_removed = true;
                } else {
                    listeners.erase(it);
                }
                return;
            }
        }

        // Applies removals and additions deferred during dispatch.
        void settle() {
            if (has_removed) {
                std::erase_if(listeners, [](const Listener& l) { return !l.active; });
                has_removed = false;
            }
            for (auto& l : pending) listeners.push_back(std::move(l));
            pending.clear();
        }
    };

    template <typename E>
    Channel<E>& channel() {
        const std::uint32_t type = detail::event_type_id<E>();
        if (type >= channels_.size()) channels_.resize(type + 1);
        if (!channels_[type]) channels_[type] = std::make_unique<Channel<E>>();
        return static_cast<Channel<E>&>(*channels_[type]);
    }

    template <typename E>
    Channel<E>* find_channel() const {
        const std::uint32_t type = detail::event_type_id<E>();
        if (type >= channels_.size() || !channels_[type]) return nullptr;
        return static_cast<Channel<E>*>(channels_[type].get());
    }

    std::vector<std::unique_ptr<ChannelBase>> channels_;
    std::uint32_t next_id_ = 1;
};

}  // namespace engine
