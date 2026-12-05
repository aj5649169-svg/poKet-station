// Token-prefix reuse planning for the resident executor.
//
// The planner is deliberately pure and free of llama.cpp types: the pinned
// backend defines `llama_token` as `int32_t`, so the executor passes its token
// vectors directly and the unit test builds without a model, a backend or a
// toolchain download. Deciding *whether* a KV cache may be reused from the
// plan is the executor's job; this header only answers "how many leading
// token IDs match, and which prompt token must be evaluated first".
#ifndef POCKETSTATION_PREFIX_REUSE_H
#define POCKETSTATION_PREFIX_REUSE_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pocketstation {

/// One request's reuse decision.
struct ReusePlan {
    /// Longest common token-ID prefix between evaluated history and prompt.
    int32_t matched = 0;
    /// First prompt token that must be submitted to the backend. Equal to
    /// `matched`, except for a fully matched prompt: then the final token is
    /// replayed so the sampler reads fresh logits.
    int32_t evaluate_from = 0;
    /// True when exactly one already-cached token is evaluated again.
    bool replay_last = false;
};

inline std::size_t longest_common_prefix(const std::vector<int32_t> & history,
                                        const std::vector<int32_t> & prompt) {
    const std::size_t limit = history.size() < prompt.size() ? history.size() : prompt.size();
    std::size_t matched = 0;
    while (matched < limit && history[matched] == prompt[matched]) {
        ++matched;
    }
    return matched;
}

/// Plan how much of `prompt` may reuse `history`.
///
/// An exact repeat of the evaluated tokens cannot be answered from the logits
/// of the previous request: those belong to the last sampled token of that
/// reply, not to the final prompt token. Removing the final prompt token from
/// KV and evaluating it again is the smallest correct rollback and is counted
/// as evaluated work.
inline ReusePlan plan_prefix_reuse(const std::vector<int32_t> & history,
                                   const std::vector<int32_t> & prompt) {
    ReusePlan plan;
    if (prompt.empty()) {
        return plan;
    }
    const std::size_t matched = longest_common_prefix(history, prompt);
    plan.matched = static_cast<int32_t>(matched);
    if (matched == prompt.size()) {
        plan.evaluate_from = static_cast<int32_t>(prompt.size() - 1);
        plan.replay_last = true;
    } else {
        plan.evaluate_from = static_cast<int32_t>(matched);
    }
    return plan;
}

} // namespace pocketstation

#endif // POCKETSTATION_PREFIX_REUSE_H
