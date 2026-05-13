#include "llama.h"

#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>

//
// Loop-detection sampling extension
//
// Detects when the same 1-3 token sequence has been repeated at least 10 times
// in the last 30 tokens. When detected, injects a recovery phrase and resets
// the token tracker.
//

#define HISTORY_SIZE 30
#define MIN_REPEATS  10
#define MAX_UNIT     3

#ifdef _WIN32
    #define EXT_API __declspec(dllexport)
#else
    #define EXT_API __attribute__((visibility("default")))
#endif

static const char g_injection_text[] =
    "--whoops, I got stuck in a loop. Moving on...\n\n";

struct ext_state {
    int    slot_id;
    const llama_vocab * vocab;

    // Rolling buffer of last HISTORY_SIZE tokens
    llama_token history[HISTORY_SIZE];
    int history_len;

    // Tokenized injection text
    std::vector<llama_token> injection;

    // Injection state: -1 = idle, 0..N = tokens remaining to inject
    int inject_remaining;
};

extern "C" {

EXT_API const char * llama_sampling_ext_api_version() {
    return "1";
}

EXT_API void * llama_sampling_ext_init(int slot_id, const char * params, const llama_vocab * vocab) {
    (void) params;

    auto * st = new ext_state();
    st->slot_id          = slot_id;
    st->vocab            = vocab;
    st->history_len      = 0;
    st->inject_remaining = -1;

    if (vocab) {
        std::vector<llama_token> toks(128);
        int n = llama_tokenize(vocab, g_injection_text, (int)strlen(g_injection_text),
                               (llama_token *)toks.data(), (int)toks.size(), true, true);
        if (n > 0) {
            toks.resize(n);
            st->injection = std::move(toks);
        } else {
            fprintf(stderr, "[loop-detector] slot %d: failed to tokenize injection text\n",
                    slot_id);
        }
    }

    return st;
}

// Check if the last history_len tokens end with a repeating unit of given size.
// Returns the number of full repetitions at the end of history, or 0 if none.
static int count_trailing_repeats(const llama_token * hist, int len, int unit_size) {
    if (len < unit_size * 2) return 0;

    const llama_token * unit = hist + len - unit_size;

    int repeats = 1;
    for (int i = unit_size; i <= len - unit_size; i += unit_size) {
        bool match = true;
        for (int j = 0; j < unit_size; j++) {
            if (hist[len - i - j] != unit[j]) {
                match = false;
                break;
            }
        }
        if (!match) break;
        repeats++;
    }
    return repeats;
}

static bool detect_loop(ext_state * st) {
    if (st->history_len < HISTORY_SIZE) return false;

    for (int unit = 1; unit <= MAX_UNIT; unit++) {
        int reps = count_trailing_repeats(st->history, st->history_len, unit);
        if (reps >= MIN_REPEATS) {
            return true;
        }
    }
    return false;
}

EXT_API bool llama_sampling_ext_pre_sample(void * handle, llama_token_data_array * candidates) {
    auto * st = reinterpret_cast<ext_state *>(handle);
    if (!st) return true;

    (void) candidates; // unused - we inject via post_sample override

    // While injecting, let the sampler run normally; post_sample will override
    if (st->inject_remaining > 0) return true;

    // Check for loop in current history
    if (detect_loop(st)) {
        if (!st->injection.empty()) {
            fprintf(stderr, "[loop-detector] slot %d: loop detected, injecting recovery text\n",
                    st->slot_id);
            st->inject_remaining = (int)st->injection.size();
            st->history_len      = 0; // reset tracker
        }
    }

    return true;
}

EXT_API void llama_sampling_ext_post_sample(void * handle,
                                     llama_token sampled,
                                     llama_token * override,
                                     const llama_token * history,
                                     size_t history_size) {
    auto * st = reinterpret_cast<ext_state *>(handle);
    if (!st) return;

    (void) history;
    (void) history_size;

    // If injecting, override the sampled token with the next injection token
    if (st->inject_remaining > 0) {
        int idx = (int)st->injection.size() - st->inject_remaining;
        *override = st->injection[idx];
        st->inject_remaining--;
        if (st->inject_remaining == 0) {
            st->inject_remaining = -1; // injection complete
        }
        sampled = *override; // track the overridden token
    }

    // Add token to rolling history
    if (st->history_len >= HISTORY_SIZE) {
        memmove(st->history, st->history + 1, (HISTORY_SIZE - 1) * sizeof(llama_token));
        st->history[HISTORY_SIZE - 1] = sampled;
    } else {
        st->history[st->history_len] = sampled;
        st->history_len++;
    }
}

EXT_API void llama_sampling_ext_free(void * handle) {
    auto * st = reinterpret_cast<ext_state *>(handle);
    delete st;
}

} // extern "C"
