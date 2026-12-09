#pragma once
// ============================================================================
// Zero-Overhead Suffix Automaton (SAM) Context-Continuation Index
// Adapted for qwen4_fast_metal from DankAttn's MIT-licensed SamLookup.
//   - O(1) amortized append per committed token
//   - Finds the EXACT longest matching suffix of ANY length (>= 3 tokens)
//     in the entire prompt + generated history without 4-gram hash collisions
//   - Tracks freshest occurrence (`endpos` & `prev_endpos`) per equivalence
//     class so speculative drafts always pull the latest verbatim continuation
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace q4metal {

struct SamLookup {
    static constexpr uint32_t NONE      = 0xFFFFFFFFu;
    static constexpr uint32_t MIN_MATCH = 3;

    struct State {
        int32_t  len         = 0;
        int32_t  link        = -1;
        uint32_t endpos      = 0; // 1-based end position of most recent occurrence
        uint32_t prev_endpos = 0; // 1-based end position of previous occurrence (< endpos)
        std::unordered_map<int64_t, int32_t> next;
    };

    std::vector<State>   st;
    std::vector<int64_t> tok;
    int32_t              last = 0;

    SamLookup() { clear(); }

    void clear() {
        st.clear();
        st.push_back(State{0, -1, 0, 0, {}});
        tok.clear();
        last = 0;
    }

    void extend(int64_t c) {
        const uint32_t pos = static_cast<uint32_t>(tok.size()) + 1u;
        tok.push_back(c);
        const int32_t cur = static_cast<int32_t>(st.size());
        st.push_back(State{st[last].len + 1, 0, pos, 0, {}});

        int32_t p = last;
        while (p != -1 && st[p].next.find(c) == st[p].next.end()) {
            st[p].next[c] = cur;
            p = st[p].link;
        }
        if (p == -1) {
            st[cur].link = 0;
        } else {
            const int32_t q = st[p].next[c];
            if (st[p].len + 1 == st[q].len) {
                st[cur].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(st.size());
                st.push_back(st[q]);
                st[clone].len = st[p].len + 1;
                while (p != -1) {
                    auto it = st[p].next.find(c);
                    if (it == st[p].next.end() || it->second != q) break;
                    it->second = clone;
                    p = st[p].link;
                }
                st[q].link = st[cur].link = clone;
            }
        }
        // Propagate freshest endpos (preserving prev_endpos) up the suffix link chain
        for (int32_t u = st[cur].link; u > 0 && st[u].endpos < pos; u = st[u].link) {
            st[u].prev_endpos = st[u].endpos;
            st[u].endpos = pos;
        }
        last = cur;
    }

    // Find the longest matching suffix of `hist` that occurred strictly earlier in `hist`.
    // Returns index `ep` in `hist` (`hist[ep]` is the first draft token after the match), or NONE.
    uint32_t find(const std::vector<int64_t>& hist, uint32_t* out_len) const {
        *out_len = 0;
        if (hist.size() < MIN_MATCH + 1 || st.size() <= 1) return NONE;
        const size_t W = std::min<size_t>(hist.size(), 64);
        const size_t start = hist.size() - W;
        int32_t  v = 0;
        uint32_t l = 0;
        for (size_t i = start; i < hist.size(); ++i) {
            const int64_t c = hist[i];
            while (v != 0 && st[v].next.find(c) == st[v].next.end()) {
                v = st[v].link;
                l = static_cast<uint32_t>(st[v].len);
            }
            auto it = st[v].next.find(c);
            if (it != st[v].next.end()) {
                v = it->second;
                l++;
            } else {
                v = 0;
                l = 0;
            }
        }
        const uint32_t hs = static_cast<uint32_t>(hist.size());
        while (v > 0 && l >= MIN_MATCH) {
            const uint32_t ep = (st[v].endpos < hs) ? st[v].endpos : st[v].prev_endpos;
            if (ep > 0 && ep < hs) {
                *out_len = l;
                return ep;
            }
            v = st[v].link;
            l = static_cast<uint32_t>(st[v].len);
        }
        return NONE;
    }
};

} // namespace q4metal
