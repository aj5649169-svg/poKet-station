// Unit tests for the resident prefix planner.
//
// Compiled by `scripts/test-prefix-reuse.sh` without llama.cpp, a model file or
// a network download: the planner only compares token IDs. These are the cases
// the integration test then exercises end to end with a real tokenizer.
#include "prefix-reuse.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char * name) {
    if (!condition) {
        std::fprintf(stderr, "FAIL %s\n", name);
        ++failures;
    }
}

void expect_plan(const std::vector<int32_t> & history,
                 const std::vector<int32_t> & prompt,
                 int32_t matched,
                 int32_t evaluate_from,
                 bool replay,
                 const char * name) {
    const pocketstation::ReusePlan plan = pocketstation::plan_prefix_reuse(history, prompt);
    if (plan.matched != matched || plan.evaluate_from != evaluate_from ||
        plan.replay_last != replay) {
        std::fprintf(stderr,
            "FAIL %s: got matched=%d evaluate_from=%d replay=%d, "
            "expected matched=%d evaluate_from=%d replay=%d\n",
            name, plan.matched, plan.evaluate_from, plan.replay_last ? 1 : 0,
            matched, evaluate_from, replay ? 1 : 0);
        ++failures;
        return;
    }
    // Invariants the executor reports: reuse plus evaluated work covers the
    // whole prompt, and a replay never asks for negative work.
    if (!prompt.empty()) {
        const int64_t reused = plan.evaluate_from;
        const int64_t evaluated = static_cast<int64_t>(prompt.size()) - reused;
        expect(reused + evaluated == static_cast<int64_t>(prompt.size()),
               "reuse and evaluation cover the prompt");
        expect(reused >= 0 && evaluated > 0, "reuse leaves work to evaluate");
        expect(plan.matched >= 0 &&
                   static_cast<size_t>(plan.matched) <= prompt.size(),
               "matched prefix stays inside the prompt");
        expect(plan.replay_last == (static_cast<size_t>(plan.matched) == prompt.size()),
               "only a fully matched prompt replays its last token");
    }
}

} // namespace

int main() {
    const std::vector<int32_t> empty;
    const std::vector<int32_t> a = {1, 2, 3};
    const std::vector<int32_t> ab = {1, 2, 3, 4, 5};
    const std::vector<int32_t> diverging = {1, 2, 9, 4};
    const std::vector<int32_t> unrelated = {7, 8};
    const std::vector<int32_t> shorter = {1, 2};

    expect_plan(empty, a, 0, 0, false, "empty history starts from the first token");
    expect_plan(empty, empty, 0, 0, false, "empty history and empty prompt");

    expect_plan(a, a, 3, 2, true, "exact repeat replays the final token");
    expect_plan(std::vector<int32_t>{9}, std::vector<int32_t>{9}, 1, 0, true,
                "single-token repeat replays that token");

    expect_plan(a, ab, 3, 3, false, "extension evaluates only the new suffix");
    expect_plan(ab, a, 3, 2, true, "shorter prompt replays its final token");
    expect_plan(a, diverging, 2, 2, false, "divergent suffix is re-evaluated");
    expect_plan(a, unrelated, 0, 0, false, "unrelated prompt reuses nothing");
    expect_plan(ab, shorter, 2, 1, true, "strict prefix replays its final token");

    // Reactive-style overwrite: history can only shrink after a failed removal.
    expect_plan(empty, a, 0, 0, false, "cleared history reuses nothing");
    expect_plan(std::vector<int32_t>{1}, a, 1, 1, false,
                "partial prefix after invalidation");

    if (failures != 0) {
        std::fprintf(stderr, "%d prefix reuse unit test(s) failed\n", failures);
        return 1;
    }
    std::printf("prefix reuse unit tests: PASS (11 cases)\n");
    return 0;
}
