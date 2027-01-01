// Thread-safe, byte-budgeted LRU cache.
#pragma once
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace roto {
template <class K, class V, class H = std::hash<K>>
class Lru {
public:
    explicit Lru(size_t budget) : m_budget(budget) {}
    std::optional<V> get(const K& k) {
        std::lock_guard g(m);
        auto it = m_map.find(k);
        if (it == m_map.end()) return {};
        m_list.splice(m_list.begin(), m_list, it->second);
        return it->second->v;
    }
    bool contains(const K& k) const {
        std::lock_guard g(m);
        return m_map.count(k) != 0;
    }
    void put(const K& k, V v, size_t bytes) {
        std::lock_guard g(m);
        if (auto it = m_map.find(k); it != m_map.end()) {
            m_bytes -= it->second->bytes;
            m_list.erase(it->second);
            m_map.erase(it);
        }
        m_list.push_front({k, std::move(v), bytes});
        m_map[k] = m_list.begin();
        m_bytes += bytes;
        trim();
    }
    void setBudget(size_t b) {
        std::lock_guard g(m);
        m_budget = b;
        trim();
    }
    void clear() {
        std::lock_guard g(m);
        m_list.clear();
        m_map.clear();
        m_bytes = 0;
    }
    size_t bytes() const {
        std::lock_guard g(m);
        return m_bytes;
    }
    size_t budget() const {
        std::lock_guard g(m);
        return m_budget;
    }

private:
    struct Node { K k; V v; size_t bytes; };
    void trim() {  // always keeps the newest entry, even when it alone exceeds the budget
        while (m_bytes > m_budget && m_list.size() > 1) {
            m_bytes -= m_list.back().bytes;
            m_map.erase(m_list.back().k);
            m_list.pop_back();
        }
    }
    mutable std::mutex m;
    std::list<Node> m_list;
    std::unordered_map<K, typename std::list<Node>::iterator, H> m_map;
    size_t m_bytes = 0, m_budget;
};
}  // namespace roto
