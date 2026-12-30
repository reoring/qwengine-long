// RTX PRO 6000 Turbo changes by SSHdotCodes (Apache-2.0); see NOTICE.
#include "engine/session.h"

#include "model/runtime.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <exception>

namespace qwengine::engine {

SessionStore::SessionStore(std::uint32_t slots, std::size_t slot_bytes, bool gpu)
    : slots_(slots), slot_bytes_(slot_bytes), device_(gpu ? slots * slot_bytes : 0) {
    spdlog::info("Session snapshots: {} slots of {} bytes in {}", slots, slot_bytes,
                 gpu ? "VRAM" : "pinned host memory (lazy)");
}

std::size_t common_prefix(std::span<const std::int32_t> a,
                          std::span<const std::int32_t> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i       = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

std::optional<std::size_t> select_snapshot(std::span<const std::int32_t> positions,
                                           std::size_t lcp, std::size_t prompt_len) {
    if (lcp == 0 || prompt_len == 0) return std::nullopt;
    const std::size_t limit = std::min(lcp - 1, prompt_len - 1);
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const std::int32_t p = positions[i];
        if (p <= 0 || static_cast<std::size_t>(p) > limit) continue;
        if (!best || p > positions[*best]) best = i;
    }
    return best;
}

std::int32_t SessionStore::restore_best(model::ModelRuntime& rt, std::size_t lcp,
                                        std::size_t prompt_len) {
    std::vector<std::int32_t> positions;
    positions.reserve(entries_.size());
    for (const Entry& e : entries_) positions.push_back(e.position);
    const auto index = select_snapshot(positions, lcp, prompt_len);
    if (!index) return 0;
    Entry& entry   = entries_[*index];
    entry.last_use = ++clock_;
    rt.restore_from(entry.buffer, entry.position, entry.history);
    rt.set_rope_delta(entry.rope_delta);
    return entry.position;
}

bool SessionStore::take(model::ModelRuntime& rt) {
    if (slots_ == 0) return false;
    const std::int32_t position = rt.position();
    if (position <= 0) return false;
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.position == position) target = &e;
    }
    if (target == nullptr) {
        if (entries_.size() < slots_) {
            void* buffer;
            if (!free_.empty()) {
                buffer = free_.back();
                free_.pop_back();
            } else if (device_.p) {
                // No free list: every allocated slot so far is still live.
                buffer = static_cast<unsigned char*>(device_.p) + entries_.size() * slot_bytes_;
            } else {
                try {
                    buffer = host_.emplace_back(slot_bytes_).data();
                } catch (const std::exception& error) {
                    spdlog::warn("session snapshot buffer allocation failed: {}", error.what());
                    return false;
                }
            }
            entries_.push_back(Entry{.buffer = buffer});
            target = &entries_.back();
        } else {
            target = &*std::min_element(entries_.begin(), entries_.end(),
                                        [](const Entry& a, const Entry& b) {
                                            return a.last_use < b.last_use;
                                        });
        }
    }
    rt.snapshot_to(target->buffer);
    target->position   = position;
    target->rope_delta = rt.rope_delta();
    target->history    = rt.ngram_history();
    target->last_use   = ++clock_;
    return true;
}

void SessionStore::drop_above(std::int32_t position) {
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->position > position) {
            free_.push_back(it->buffer);
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
}

std::optional<std::int32_t> SessionStore::newest_position() const noexcept {
    std::optional<std::int32_t> best;
    for (const Entry& e : entries_) {
        if (!best || e.position > *best) best = e.position;
    }
    return best;
}

} // namespace qwengine::engine
