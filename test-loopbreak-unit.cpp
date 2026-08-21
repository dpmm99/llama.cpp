// deterministic unit test for the loop_break sampler
// build: g++ -std=c++17 -I include -I common -I ggml/include -o test-loopbreak-unit test-loopbreak-unit.cpp $(pwd)/build-lb/bin/libllama.so.0.1.2 -Wl,-rpath,$(pwd)/build-lb/bin
#include "llama.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static std::vector<llama_token> tok(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> out;
    out.resize(text.size() * 2 + 8);
    const int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, false);
    assert(n > 0);
    out.resize(n);
    return out;
}

static void feed(llama_sampler * smpl, const llama_vocab * vocab, const std::string & text) {
    for (llama_token t : tok(vocab, text)) {
        llama_sampler_accept(smpl, t);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }

    llama_model_params mparams = llama_model_default_params();
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    auto * mctx = llama_model_load_from_file(argv[1], mparams);
    assert(mctx);
    auto * ctx = llama_init_from_model(mctx, cparams);
    assert(ctx);
    auto * vocab = llama_model_get_vocab(mctx);

    const std::string breaker = "BREAKER-TEXT-HERE\n\n";
    const auto break_tokens = tok(vocab, breaker);
    const char * break_texts[] = { breaker.c_str() };
    printf("breaker tokenizes to %zu tokens\n", break_tokens.size());

    // ------------------------------------------------------------------
    // test 1: basic detection + forcing + completion
    // ------------------------------------------------------------------
    {
        auto * smpl = llama_sampler_init_loop_break(vocab, break_texts, 1, 30, 5, 3);
        assert(smpl);
        assert(!llama_sampler_loop_break_is_forcing(smpl));

        // line with 5 tokens: "I am a small model"
        const auto line = tok(vocab, "I am a small model\n");
        printf("line tokenizes to %zu tokens\n", line.size());
        assert(line.size() >= 5);

        // two repetitions: not yet triggering
        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "I am a small model\n");
        assert(!llama_sampler_loop_break_is_forcing(smpl));

        // third repetition: triggers
        feed(smpl, vocab, "I am a small model\n");
        assert(llama_sampler_loop_break_is_forcing(smpl));

        // apply: only the forced token may have a finite logit.
        // use candidate ids that are guaranteed not to be the forced token
        llama_token forced = break_tokens[0];
        llama_token_data cands[4];
        int n_cands = 0;
        for (llama_token id = 1000; n_cands < 4; id++) {
            if (id == forced) {
                continue;
            }
            cands[n_cands++] = { id, 1.0f + (float) (id % 7), 0.0f };
        }
        llama_token_data_array cur_p { cands, 4, -1, false };
        llama_sampler_apply(smpl, &cur_p);
        // none of the candidates is the forced token -> slot 0 takeover
        assert(cands[0].id == forced);
        assert(std::isfinite(cands[0].logit));
        for (int i = 1; i < 4; i++) {
            assert(!std::isfinite(cands[i].logit));
        }

        // apply again with the forced token present in the candidates
        llama_token_data cands2[4];
        llama_token next_id = 2000;
        for (int i = 0; i < 4; i++) {
            while (next_id == forced) {
                next_id++;
            }
            cands2[i] = { (i == 2) ? forced : next_id++, 1.0f + i, 0.0f };
        }
        llama_token_data_array cur_p2 { cands2, 4, -1, false };
        llama_sampler_apply(smpl, &cur_p2);
        assert(std::isfinite(cands2[2].logit));
        for (int i = 0; i < 4; i++) {
            if (i != 2) {
                assert(!std::isfinite(cands2[i].logit));
            }
        }

        // feed the breaker tokens one by one; forcing must complete
        for (size_t i = 0; i < break_tokens.size(); i++) {
            assert(llama_sampler_loop_break_is_forcing(smpl));
            llama_sampler_accept(smpl, break_tokens[i]);
        }
        assert(!llama_sampler_loop_break_is_forcing(smpl));

        // after completion, the line history is cleared: repeating the line
        // again must take 3 fresh repetitions to re-trigger
        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "I am a small model\n");
        assert(!llama_sampler_loop_break_is_forcing(smpl));
        feed(smpl, vocab, "I am a small model\n");
        assert(llama_sampler_loop_break_is_forcing(smpl));

        llama_sampler_free(smpl);
        printf("test 1 (basic detection/forcing/completion): PASS\n");
    }

    // ------------------------------------------------------------------
    // test 2: short lines (< min_line_tokens) do not count
    // ------------------------------------------------------------------
    {
        auto * smpl = llama_sampler_init_loop_break(vocab, break_texts, 1, 30, 5, 3);
        // "yes\n" is 1-2 tokens < 5
        feed(smpl, vocab, "yes\n");
        feed(smpl, vocab, "yes\n");
        feed(smpl, vocab, "yes\n");
        feed(smpl, vocab, "yes\n");
        assert(!llama_sampler_loop_break_is_forcing(smpl));
        llama_sampler_free(smpl);
        printf("test 2 (short lines ignored): PASS\n");
    }

    // ------------------------------------------------------------------
    // test 3: a different line breaks the streak
    // ------------------------------------------------------------------
    {
        auto * smpl = llama_sampler_init_loop_break(vocab, break_texts, 1, 30, 5, 3);
        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "this is a different line\n"); // breaks streak
        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "I am a small model\n");
        assert(!llama_sampler_loop_break_is_forcing(smpl));
        feed(smpl, vocab, "I am a small model\n");
        assert(llama_sampler_loop_break_is_forcing(smpl));
        llama_sampler_free(smpl);
        printf("test 3 (streak broken by different line): PASS\n");
    }

    // ------------------------------------------------------------------
    // test 4: whitespace trimming (same line with different indentation)
    // ------------------------------------------------------------------
    {
        auto * smpl = llama_sampler_init_loop_break(vocab, break_texts, 1, 30, 5, 3);
        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "   I am a small model   \n"); // trimmed equal
        feed(smpl, vocab, "\tI am a small model\n");
        assert(llama_sampler_loop_break_is_forcing(smpl));
        llama_sampler_free(smpl);
        printf("test 4 (whitespace trimming): PASS\n");
    }

    // ------------------------------------------------------------------
    // test 5: line window (n_lines) - old repeats fall out of the window
    // ------------------------------------------------------------------
    {
        // window of 4 lines: A, B, C, D push A out, so two fresh A's do not trigger
        auto * smpl = llama_sampler_init_loop_break(vocab, break_texts, 1, 4, 5, 3);
        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "this is a different line\n");
        feed(smpl, vocab, "another different line here\n");
        feed(smpl, vocab, "yet another different line\n");
        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "I am a small model\n");
        assert(!llama_sampler_loop_break_is_forcing(smpl));
        llama_sampler_free(smpl);
        printf("test 5 (line window): PASS\n");
    }

    // ------------------------------------------------------------------
    // test 6: multiple break texts - the forced token is the first token of one of them
    // ------------------------------------------------------------------
    {
        const std::string breaker_a = "ALPHA-BREAKER-ONE\n\n";
        const std::string breaker_b = "BETA-BREAKER-TWO\n\n";
        const auto tok_a = tok(vocab, breaker_a);
        const auto tok_b = tok(vocab, breaker_b);
        const char * texts2[] = { breaker_a.c_str(), breaker_b.c_str() };
        auto * smpl = llama_sampler_init_loop_break(vocab, texts2, 2, 30, 5, 3);
        assert(smpl);
        assert(!llama_sampler_loop_break_is_forcing(smpl));

        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "I am a small model\n");
        feed(smpl, vocab, "I am a small model\n");
        assert(llama_sampler_loop_break_is_forcing(smpl));

        // the forced token must be the first token of breaker_a or breaker_b
        const llama_token fa = tok_a[0];
        const llama_token fb = tok_b[0];
        llama_token_data cands[4];
        int n_cands = 0;
        for (llama_token id = 3000; n_cands < 4; id++) {
            if (id == fa || id == fb) {
                continue;
            }
            cands[n_cands++] = { id, 1.0f + (float) (id % 7), 0.0f };
        }
        llama_token_data_array cur_p { cands, 4, -1, false };
        llama_sampler_apply(smpl, &cur_p);
        assert(cands[0].id == fa || cands[0].id == fb);
        assert(std::isfinite(cands[0].logit));
        for (int i = 1; i < 4; i++) {
            assert(!std::isfinite(cands[i].logit));
        }

        llama_sampler_free(smpl);
        printf("test 6 (multiple break texts): PASS\n");
    }

    llama_free(ctx);
    llama_model_free(mctx);
    printf("ALL TESTS PASSED\n");
    return 0;
}
