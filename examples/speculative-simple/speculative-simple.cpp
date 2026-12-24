#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <string>
#include <vector>
#include <utility>

#ifdef GGML_BUILD_MEASURE
// measurement build only: the wall time of each part of a step, printed at exit
enum spec_part { SPEC_DRAFT, SPEC_CKPT, SPEC_CHECK, SPEC_PROCESS, SPEC_SAMPLE, SPEC_ACCEPT, SPEC_N_PART };

static const char * const spec_part_names[SPEC_N_PART] = { "draft",    "checkpoints", "check",
                                                           "catch-up", "sampling",    "accept" };

struct spec_times {
    int64_t t_us[SPEC_N_PART] = {};
    int64_t t_step_us         = 0;
    int     n_steps           = 0;    // fresh drafts and rechecks
    int     n_recheck         = 0;    // checks of a partial draft restored from a checkpoint
    int     n_drafted         = 0;    // tokens drafted, fresh drafts only

    std::vector<int64_t> t_check_us;  // [batch size]: the check's time
    std::vector<int>     n_check;     // [batch size]: checks of that size

    void add_check(size_t n_tokens, int64_t t) {
        if (t_check_us.size() <= n_tokens) {
            t_check_us.resize(n_tokens + 1);
            n_check.resize(n_tokens + 1);
        }
        t_check_us[n_tokens] += t;
        n_check[n_tokens]++;
    }

    void print() const {
        if (n_steps == 0) {
            return;
        }
        int64_t t_parts = 0;
        LOG_INF("step times: %d steps (%d rechecks), %.1f ms a step\n", n_steps, n_recheck, t_step_us / 1e3 / n_steps);
        for (int i = 0; i < SPEC_N_PART; ++i) {
            t_parts += t_us[i];
            LOG_INF("  %-12s %8.1f ms a step\n", spec_part_names[i], t_us[i] / 1e3 / n_steps);
        }
        LOG_INF("  %-12s %8.1f ms a step\n", "rest", (t_step_us - t_parts) / 1e3 / n_steps);
        if (n_drafted > 0) {
            LOG_INF("  draft: %.2f tokens a fresh step, %.1f ms a drafted token\n",
                    (double) n_drafted / (n_steps - n_recheck), t_us[SPEC_DRAFT] / 1e3 / n_drafted);
        }
        for (size_t n = 0; n < n_check.size(); ++n) {
            if (n_check[n] > 0) {
                LOG_INF("  check of %2zu tokens: %4d times, %8.1f ms\n", n, n_check[n],
                        t_check_us[n] / 1e3 / n_check[n]);
            }
        }
    }
};

// adds the wall time of its scope to acc
struct spec_timer {
    int64_t & acc;
    int64_t   t0;

    explicit spec_timer(int64_t & acc) : acc(acc), t0(ggml_time_us()) {}

    ~spec_timer() { acc += ggml_time_us() - t0; }
};

// LLAMA_SPEC_FORCE=<file>: the generated tokens are the file's (token ids, separated by white
// space), not the target's. A draft is accepted while it matches them, so the drafter is
// measured on another machine's output. Counts where the target's own token differs.
struct spec_force {
    std::vector<llama_token> toks;
    size_t                   k         = 0;
    int                      n_checked = 0;
    int                      n_differ  = 0;

    bool load() {
        const char * path = getenv("LLAMA_SPEC_FORCE");
        if (path == nullptr) {
            return false;
        }
        FILE * f = fopen(path, "r");
        GGML_ASSERT(f != nullptr && "LLAMA_SPEC_FORCE: cannot open the file");
        int t;
        while (fscanf(f, "%d", &t) == 1) {
            toks.push_back(t);
        }
        fclose(f);
        return true;
    }

    // ids: the target's own tokens for the step; returns the file's, empty at its end
    llama_tokens apply(const llama_tokens & draft, const llama_tokens & ids) {
        size_t a = 0;
        while (a < draft.size() && k + a < toks.size() && draft[a] == toks[k + a]) {
            a++;
        }
        // the target saw the file's tokens before each of its first a + 1 positions
        for (size_t j = 0; j <= a && j < ids.size() && k + j < toks.size(); j++) {
            n_checked++;
            n_differ += ids[j] != toks[k + j];
        }
        llama_tokens out(draft.begin(), draft.begin() + a);
        if (k + a < toks.size()) {
            out.push_back(toks[k + a]);
        }
        if (out.size() == a) {
            out.clear(); // the file ends inside the draft: stop
        }
        k += out.size();
        return out;
    }

    void print() const {
        LOG_INF("forced: %zu of the file's %zu tokens; the target's own token differs at %d of %d positions\n",
                k, toks.size(), n_differ, n_checked);
    }
};
#endif

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    if (params.n_predict < -1) {
        LOG_ERR("%s: --n-predict must be >= -1\n", __func__);
        return 1;
    }

    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    // init llama.cpp
    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model * model_tgt = NULL;

    llama_context * ctx_tgt = NULL;

    // the draft context is created with the target context as its ctx_other below, --fit counts their compute buffers once
    params.speculative.draft.ctx_paired = true;

    // load the target model
    auto llama_init_tgt = common_init_from_params(params);

    model_tgt = llama_init_tgt->model();
    ctx_tgt   = llama_init_tgt->context();

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    // load the draft model (if any) - this also creates the MTP draft context when MTP speculation is enabled
    common_speculative_init_result_ptr spec_init;

    {
        common_params params_dft = common_base_params_to_speculative(params);

        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);

        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
    }

    llama_context * ctx_dft = params.speculative.draft.ctx_dft;

    // check if the context supports partial sequence removal
    const bool use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

    if (use_ckpt_tgt) {
        LOG_INF("speculative decoding will use checkpoints (context does not support partial sequence removal)\n");
    }

    // Tokenize the prompt
    std::vector<llama_token> inp;
    inp = common_tokenize(ctx_tgt, params.prompt, true, true);

    if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the context size (%d tokens, ctx %d)\n", __func__, (int) inp.size(), llama_n_ctx(ctx_tgt));

        return 1;
    }

    if (llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the batch size (%d tokens, batch %d)\n", __func__, (int) inp.size(), llama_n_batch(ctx_tgt));

        return 1;
    }

    LOG("\n\n");

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;

    // used to determine end of generation
    bool has_eos = false;

    llama_seq_id seq_id = 0;

    // ================================================
    // everything until here is standard initialization
    // the relevant stuff for speculative decoding starts here

    const auto t_enc_start = ggml_time_us();

    // target model sampling context
    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));

    // init the speculator
    const auto & params_spec = params.speculative;

    struct common_speculative * spec = nullptr;
    try {
        spec = common_speculative_init(params.speculative, 1);
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
    }

    if (spec == nullptr) {
        LOG_ERR("%s", "failed to initialize speculative decoding\n");
        return 1;
    }

    // eval the prompt on the target and feed it to the speculative implementation(s)
    {
        common_batch batch_prompt(ctx_tgt);
        for (size_t i = 0; i < inp.size() - 1; ++i) {
            batch_prompt.add(inp[i], i, seq_id, false);
        }

        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());

        if (!common_speculative_process(spec, batch_prompt)) {
            LOG_ERR("%s", "failed to process speculative prompt\n");
            return 1;
        }
    }

    // note: keep the last token separate!
    llama_token id_last = inp.back();

    // all tokens currently in the target context
    llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
    prompt_tgt.reserve(llama_n_ctx(ctx_tgt));

    int n_past = inp.size() - 1;

    common_speculative_begin(spec, seq_id, prompt_tgt);

    common_batch batch_tgt(ctx_tgt);

    llama_tokens draft;

    common_prompt_checkpoint ckpt;

    const auto t_enc_end = ggml_time_us();

    const auto t_dec_start = ggml_time_us();

#ifdef GGML_BUILD_MEASURE
    spec_times st;
    spec_force force;
    const bool forced = force.load();
#endif

    while (true) {
#ifdef GGML_BUILD_MEASURE
        const spec_timer tm_step(st.t_step_us);
        st.n_steps++;
#endif
        // generate or reuse draft tokens
        //
        // this is the most important part of the speculation. the more probable tokens that are provided here
        // the better the performance will be. in theory, this computation can be performed asynchronously and even
        // offloaded to a remote device. it doesn't even have to be based on an LLM. instead, it can provide tokens
        // from a cache or lookup tables.
        //
        if (draft.empty()) {
            ckpt.update_pos(
                    prompt_tgt.size(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));

            if (use_ckpt_dft) {
#ifdef GGML_BUILD_MEASURE
                const spec_timer tm(st.t_us[SPEC_CKPT]);
#endif
                ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }

            // determine the max draft that fits the remaining context and generation budget
            int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
            if (params.n_predict >= 0) {
                n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
            }
            n_draft_max = std::max(n_draft_max, 0);

            // generate a new draft
            common_speculative_get_draft_params(spec, seq_id) = {
                /* .drafting   = */ true,
                /* .n_max      = */ n_draft_max,
                /* .pos0       = */ n_past,
                /* .id_last    = */ id_last,
                /* .prompt     = */ &prompt_tgt,
                /* .result     = */ &draft, // output
            };
            {
#ifdef GGML_BUILD_MEASURE
                const spec_timer tm(st.t_us[SPEC_DRAFT]);
#endif
                common_speculative_draft(spec);
            }
#ifdef GGML_BUILD_MEASURE
            st.n_drafted += draft.size();
            const spec_timer tm_ckpt(st.t_us[SPEC_CKPT]);
#endif

            // save a checkpoint of the target context before evaluating the draft
            // this allows us to restore the state if partial draft acceptance occurs
            if (!draft.empty()) {
                if (use_ckpt_tgt) {
                    ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }

            // reset the draft context to the checkpoint before verification
            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }
        } else {
#ifdef GGML_BUILD_MEASURE
            st.n_recheck++;
#endif
            // we have a previous (partial) draft to reuse from checkpoint restoration
            if (use_ckpt_tgt) {
                GGML_ASSERT(!ckpt.empty());
            }
        }

        // always have a token to evaluate from before - id_last
        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, seq_id, true);

        // evaluate the target model on [id_last, draft0, draft1, ..., draftN-1]
        {
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], n_past + i, seq_id, true);
            }


#ifdef GGML_BUILD_MEASURE
            const int64_t t0 = ggml_time_us();
#endif
            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
#ifdef GGML_BUILD_MEASURE
            llama_synchronize(ctx_tgt);
            const int64_t t = ggml_time_us() - t0;
            st.t_us[SPEC_CHECK] += t;
            st.add_check(draft.size() + 1, t);
#endif
        }

        // feed the batch to the speculative implementation(s) - this drives the draft model, MTP, Eagle3, etc.
        {
#ifdef GGML_BUILD_MEASURE
            const spec_timer tm(st.t_us[SPEC_PROCESS]);
#endif
            if (!common_speculative_process(spec, batch_tgt)) {
                LOG_ERR("%s", "failed to process speculative batch\n");
                break;
            }
#ifdef GGML_BUILD_MEASURE
            if (ctx_dft) {
                llama_synchronize(ctx_dft);
            }
#endif
        }

        // only save the sampler sampler state if we use checkpoints
        common_sampler_ptr smpl_save;
        if (use_ckpt_tgt) {
#ifdef GGML_BUILD_MEASURE
            const spec_timer tm(st.t_us[SPEC_CKPT]);
#endif
            smpl_save.reset(common_sampler_clone(smpl.get()));
        }

        // save the size of the draft being verified
        const size_t n_draft = draft.size();

        // sample from the full target batch and return the accepted tokens based on the target sampler
        //
        // for each token to be accepted, the sampler would have to sample that same token
        // in such cases, instead of decoding the sampled token as we normally do, we simply continue with the
        // available logits from the batch and sample the next token until we run out of logits or the sampler
        // disagrees with the draft
        //
#ifdef GGML_BUILD_MEASURE
        const int64_t t0_sample = ggml_time_us();
#endif
        auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
#ifdef GGML_BUILD_MEASURE
        st.t_us[SPEC_SAMPLE] += ggml_time_us() - t0_sample;
        if (forced) {
            ids = force.apply(draft, ids);
            if (ids.empty()) {
                break;
            }
        }
#endif

        //LOG_DBG("ids: %s\n", string_from(ctx_tgt, ids).c_str());

        GGML_ASSERT(ids.size() > 0); // there will always be at least one accepted token

        // check for partial draft acceptance:
        // if the context doesn't support partial sequence removal, restore the checkpoint
        // and make the accepted tokens the new partial draft for the next iteration
        if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
#ifdef GGML_BUILD_MEASURE
            const spec_timer tm(st.t_us[SPEC_CKPT]);
#endif
            LOG_DBG("partial acceptance: %zu < %zu, restoring checkpoint\n", ids.size() - 1, n_draft);

            draft = std::move(ids);

            {
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
            }

            if (ctx_dft) {
                GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }

            prompt_tgt.resize(ckpt.n_tokens);
            smpl = std::move(smpl_save);

            n_past = (int) prompt_tgt.size();

            continue;
        }

#ifdef GGML_BUILD_MEASURE
        // accepting and printing the tokens, up to the end of the step
        const spec_timer tm_accept(st.t_us[SPEC_ACCEPT]);
#endif
        common_speculative_accept(spec, seq_id, ids.size() - 1);

        // full acceptance: consume the draft and commit accepted tokens
        n_past    += ids.size() - 1;
        n_drafted += n_draft; // note: we ignore the discarded small drafts
        n_accept  += ids.size() - 1;
        n_predict += ids.size();

        // process the accepted tokens and update contexts
        //
        // this is the standard token post-processing that we normally do
        // in this case, we do it for a group of accepted tokens at once
        //
        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);

            id_last = ids[i];

            if (llama_vocab_is_eog(vocab, id_last)) {
                has_eos = true;
                break;
            }

            const std::string token_str = common_token_to_piece(ctx_tgt, id_last);

            if (params.use_color && i + 1 < ids.size()) {
                LOG("\u001b[%dm%s\u001b[37m", (36 - 0 % 6), token_str.c_str());
            } else {
                LOG("%s", token_str.c_str());
            }
        }

        LOG_DBG("accepted %d/%d draft tokens, the last target token is: (%d)\n", (int) ids.size() - 1, (int) draft.size(), id_last);

        // clear the draft since it has been consumed
        draft.clear();

        {
            LOG_DBG("clear kv cache from any extra tokens, n_past = %d\n", n_past);

            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);

            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            }
        }

        if ((params.n_predict >= 0 && n_predict > params.n_predict) || has_eos) {
            break;
        }
    }

    auto t_dec_end = ggml_time_us();

    const int n_input = inp.size();

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, inp.size() / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict  / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", params_spec.draft.n_max);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("accept    = %.3f%%\n", 100.0f * n_accept / n_drafted);

    LOG_INF("\n");
    LOG_INF("draft:\n\n");
    common_speculative_print_stats(spec);

    LOG_INF("\n");
    LOG_INF("target:\n\n");
    common_perf_print(ctx_tgt, smpl.get());

#ifdef GGML_BUILD_MEASURE
    LOG_INF("\n");
    st.print();
    if (forced) {
        force.print();
    }
#endif


    common_speculative_free(spec);

    llama_backend_free();

    LOG("\n\n");

    return 0;
}
