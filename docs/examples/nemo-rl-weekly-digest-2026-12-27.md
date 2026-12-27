# NeMo-RL Weekly Digest - 2026-12-27

> Local preview generated with Codex from the same source window. The scheduled GitHub Actions workflow continues to use the existing Claude generator.

## Summary

SingleController gained TensorRT-LLM generation, broader AutoModel training capabilities, and checkpoint recovery for two data sources, alongside fixes to FP8 KV-cache calibration and sparse-attention gradient scaling. Three large configuration refactors centralize startup validation and migration diagnostics, making configuration compatibility a key upgrade consideration.

Source: [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL), branch: `main`, recorded HEAD: `45490f52f8ead1cbd3d544a97c2067abb0b52382`.

Coverage: all 27 selected non-merge commits already merged into `main`, with commit timestamps in the frozen 7-day window. Open and unmerged PRs and branch-only changes are excluded.

Issues: newly submitted issues selected by `created_at`, including open and closed issues. Reported concerns and requests are not shipped changes or independently confirmed regressions.

Window (UTC): 2026-12-20T05:51:16Z through 2026-12-27T05:51:16Z. Issue states reflect collection time.

Review basis: actual git diffs were inspected for all 27 commits, with source inspection where needed. The large configuration refactors were assessed through their statistics and substantive validation logic. No training runs, benchmarks, or issue reproducers were executed for this preview.

## Key Changes

### 🔴 High Priority

- Centralize entrypoint and algorithm compatibility checks, by *Yuki Huang (NVIDIA)*, [83d3e2e](https://github.com/NVIDIA-NeMo/RL/commit/83d3e2eb54d3105023bb17544bfb5d140bbc0d08).

    `validate_config` now runs shared and algorithm-specific compatibility checks after schema validation and before unsupported-feature checks. Existing requirements around importance sampling, reference logprobs, PPO epochs, resource allocation, and validation sampling move out of scattered setup paths. Custom entrypoints should use this validation flow. The ProRLv2 MoE example explicitly sets `grpo.batch_multiplier: 1` with dynamic sampling disabled; the large diff is primarily validation relocation.

- Centralize loss, data, backend, and weight-refit validation, by *Yuki Huang (NVIDIA)*, [adcabe9](https://github.com/NVIDIA-NeMo/RL/commit/adcabe9a670fe98b00160c425f98c74a9a3d2ee4).

    Startup checks now cover loss-normalization/CISPO combinations, LoRA refit compatibility, precision matching, and NCCL reshard constraints. Migration diagnostics reject the old `policy.generation.checkpoint_engine` block in favor of `refit_transport: nixl` and `refit_cfg.nixl`, and direct the old `NRL_VLLM_FP32_LM_HEAD` override to `vllm_cfg.fp32_lm_head`. AutoModel checkpoint-format options belong under the model’s `automodel_cfg`. These checks do not themselves add backend or quantization support.

- Centralize SingleController configuration checks and deprecated-key diagnostics, by *Yuki Huang (NVIDIA)*, [dcaba54](https://github.com/NVIDIA-NeMo/RL/commit/dcaba545448be350929da51ad52e481a6650c929).

    Common validation checks algorithm/backend selection, batch equality, sampler capacity, recovery prerequisites, and generation settings. Older configs receive guidance from `async_rl.watchdog`, `fleet_health`, and `policy_router` to `stall_watchdog`, `generation_fleet_health`, and `generation_router`; timeout settings belong under `async_rl.rollout_failure.native` or `.nemo_gym`. TRT-LLM in-flight update and KV-recomputation settings must agree with the active async configuration. Much of this commit moves existing checks rather than changing training math.

- Correct Megatron FP8 KV-cache scale mapping for hybrid models, by *alexchiu (NVIDIA)*, [3621df8](https://github.com/NVIDIA-NeMo/RL/commit/3621df88162c9f3ee9496a02ad3a490a58fbbc5f).

    Calibration uses Megatron Bridge’s actual decoder/MTP attention mappings and exports the corresponding vLLM `.attn.q_scale`, `.attn.k_scale`, and `.attn.v_scale` names, instead of assuming uniform decoder-layer names. Missing calibration samples now fail explicitly. SingleController calibrated FP8 KV caches require Megatron training PP=1, supported MHA/GQA attention, and `async_rl.recompute_kv_cache_after_weight_updates=true`; AutoModel calibration remains unsupported.

- Preserve sparse-attention indexer scaling with prompt-group loss normalization, by *Renat Zayashnikov (NVIDIA)*, [f38db15](https://github.com/NVIDIA-NeMo/RL/commit/f38db15b71d232d31c30312b1dbdd518ebb97a83).

    For `group_token_mean` with `dsa`, `dsv4_hybrid`, or `ssa` attention, step finalization corrects indexer gradients to use weighted valid response-token mass rather than the prompt-group denominator. Parameters assigned separate MTP/draft gradient groups retain their own scaling. This affects training correctness for those combinations; it is not a general change to the policy-loss reduction.

- Add TensorRT-LLM generation to SingleController, by *shuyixiong*, [2444c9b](https://github.com/NVIDIA-NeMo/RL/commit/2444c9b699d5287d864c6e3238aa5d2e08dda439).

    The supported path uses Megatron policy workers, non-colocated generation, and `trtllm_cfg.async_engine=true`. NeMo-Gym token capture is text-only and requires prefill/decode disaggregation with `frontend_tokenize=true`; frontends stage exact tokens and stamp weight versions. Keep fleet health/restart disabled and `generation_fleet_health.refit_timeout_s=null`. AutoModel, generation router, router replay, training-time validation, and captured `top_logprobs` are outside this path’s supported scope.

- Enable AutoModel pipeline parallelism with non-colocated refit and full-batch SingleController, by *jQizhang (NVIDIA)*, [804edbd](https://github.com/NVIDIA-NeMo/RL/commit/804edbdf2ecb5fb197752e602484b1150fe2c91e).

    Pipeline workers now participate in the split training lifecycle and broadcast last-stage metrics and row outputs for TransferQueue write-back. Non-colocated refit uses the default NCCL collective transport: leave `policy.generation.refit_transport=null`. PP>1 requires fixed microbatches and `async_rl.min_groups_for_streaming_train=grpo.num_prompts_per_step`; streaming, dynamic batching/sampling, LoRA, and router replay remain unsupported with PP>1.

- Enable AutoModel LoRA in SingleController GRPO with merged refit, by *alexchiu (NVIDIA)*, [5b363e5](https://github.com/NVIDIA-NeMo/RL/commit/5b363e5c36eccbac0c70f04be9c8fe28a39cb323).

    Full-batch and streaming runs can train adapters under FSDP2 with TP=PP=1, including supported context-parallel layouts. Set `policy.generation.lora_refit_mode=merged`; rollout receives full weights while the frozen base remains unchanged. Grouped-expert updates merge in FP32 before casting back. Exclude a tied `lm_head`, disable dynamic router-bias updates, and use `expert_weight_format: unquantized`. Native adapter refit and DoRA remain unsupported.

- Enable AutoModel SingleController DAPO dynamic sampling, by *sharonyu-115 (NVIDIA)*, [aac1fa5](https://github.com/NVIDIA-NeMo/RL/commit/aac1fa59f2ba826eac656839377fac85e14fb411).

    `grpo.use_dynamic_sampling=true` is accepted with PP=1, `in_order` sampling, and full-batch or streaming dispatch using fixed or dynamic microbatches. Short steps use the existing deferred normalization based on actual valid tokens or sequences. Prompt-drop budgets must remain zero, and MoE auxiliary-loss coefficients must be zero. Gemma 4 and Qwen2.5 examples are added; the Qwen recipe remains disabled pending GPU qualification and budget allocation.

- Extend AutoModel SingleController router replay to context-parallel training, by *alexchiu (NVIDIA)*, [cdb213d](https://github.com/NVIDIA-NeMo/RL/commit/cdb213d04bf7359e004c3705a4e4a68a67ca5611).

    Replay routes are sharded with the same context-parallel mapping as token inputs, while route tensors are padded at microbatch width. Enable `policy.router_replay.enabled` and retain vLLM prefix caching. Supported AutoModel MoE hooks are required; sequence packing and sequence parallelism remain unsupported. Optional R3 traces count replayed token-layer pairs, excluding padding and missing routes.

- Support checkpoint resume for SingleController GRPO with two data sources, by *Wenzhe Wang*, [679ca54](https://github.com/NVIDIA-NeMo/RL/commit/679ca5424c4cb96723e29bbd8d3623e28337a5df).

    Each task’s cursor is saved separately, and recovery identifies prompts by task plus sample ID. Use exactly two distinct sources, a deterministic stateless `data.custom_dataloader`, `in_order` with zero lookahead, and `grpo.max_num_epochs=null` with a positive step limit. Checkpointed runs require a POSIX directory, `save_data_plane=true`, `load_replay_buffer=true`, and matching data configuration. Legacy checkpoints without native replay metadata and a recovery ledger cannot resume this mode.

- Land a Muse Spark 816B text-GRPO recipe on `main`, by *jQizhang (NVIDIA)*, [3b6b874](https://github.com/NVIDIA-NeMo/RL/commit/3b6b87495a667af88ca21dea0d2bdcb103502325).

    The recipe uses AutoModel BF16 PP9/EP32 training on 36 H100 nodes and BF16 vLLM generation on eight more, collecting 512 sequences before each update. Vision/audio towers remain frozen and generation is language-only. A vLLM config-registration patch supports initialization. Checkpointing is disabled by default, the recipe runs only on demand, and long-run convergence and throughput tuning remain unverified.

- Change sliding-puzzle configuration from a dictionary type to a Pydantic model, by *Shubhankar Tripathy*, [8532444](https://github.com/NVIDIA-NeMo/RL/commit/8532444a5e916f1a6af7ded3a3b59e123a3e4133).

    Direct callers of `SlidingPuzzleGameLogic.generate` and the example’s data-generation helpers must pass `SlidingPuzzleConfig`, using construction or `model_validate` for dictionaries. Defaults are now `size=5` and `shuffle_moves=10`, replacing the generator’s former fallback values of 4 and 100. In the example these settings are sampling upper bounds, with even shuffle counts rounded up to the next odd value.

### 🟡 Medium Priority

- Add SingleController GRPO validation with non-colocated SGLang, by *Yuekai Zhang*, [1a007c2](https://github.com/NVIDIA-NeMo/RL/commit/1a007c23139f15ce98f6e39ab6fabf5a783031ca).

    SGLang accepts request-local validation sampling overrides without changing the training profile. Configure `policy.generation.val_temperature`, `val_top_p`, and `val_top_k`; invalid values are checked before training. Support is limited to native environments with non-colocated generation. SGLang validation through NeMo-Gym and colocated validation remain unsupported.

- Give validation its own rollout concurrency limit, by *sharonyu-115 (NVIDIA)*, [60c3401](https://github.com/NVIDIA-NeMo/RL/commit/60c3401e062701b90dfd6811c2ec37bfc3c11f11).

    `async_rl.max_inflight_val_prompts` accepts a positive limit or `null` to inherit training concurrency. Validation refills available slots across dataloader batches instead of waiting for each batch’s slowest prompt, while preserving prompt order in logs. `grpo.val_batch_size` controls loading, not the concurrency ceiling. The new operational setting is excluded from bootstrap compatibility identity; no measured speedup is established here.

- Honor token-capture prompt-skip budgets, by *alexandery-nvidia (NVIDIA)*, [cf27708](https://github.com/NVIDIA-NeMo/RL/commit/cf27708993bae7cb2f3fbb5e1ee9a009bf15734b).

    Token-capture dispatch now applies the run-wide `async_rl.rollout_failure.max_skipped_prompts` budget when data attempts are exhausted and cleans up recovery groups it owns. The default zero budget still stops on the first exhausted prompt. With nonzero drop budgets, token capture rejects `on_dropped_prompt: replace`; use `shrink` and a suitable `min_step_batch_fraction`. Unconfirmed capture writes still terminate training.

- Treat Gym failure classes without rewards as failed episodes, by *alexandery-nvidia (NVIDIA)*, [8c3659a](https://github.com/NVIDIA-NeMo/RL/commit/8c3659a166e57fc8b55a9eabe8938859862d2029).

    Failure replies with an absent or null reward enter typed failure handling even when their class is outside Gym’s known no-result set. Terminal failures become data/task failures; nonterminal episode failures are transport-shaped for retry handling. Scored replies carrying a failure label, such as a judge-failsafe zero reward, continue through normal postprocessing.

- Add configurable tolerance for consecutive Gym health-check failures, by *alexandery-nvidia (NVIDIA)*, [df92a8b](https://github.com/NVIDIA-NeMo/RL/commit/df92a8b970a4bfa91f7c543fd43d9e7f7a3b9c13).

    With `async_rl.stall_watchdog.stall_action=abort`, `gym_unhealthy_threshold` controls how many consecutive failed or unanswered checks of one Gym actor end the run. Counts are per actor and reset after a successful check; the default is one. Raising the threshold can tolerate temporary event-loop delays but also delays detection of a persistently dead server. Under `stall_action=warn`, checks remain warnings.

- Fix CUDA-capable UCX setup for TensorRT-LLM NIXL KV transfer, by *Zhiyu Li (NVIDIA)*, [cc79a6e](https://github.com/NVIDIA-NeMo/RL/commit/cc79a6e69e8119fe455e47540288e98117030f27).

    Before engine startup, the worker replaces an explicitly CUDA-incompatible `UCX_TLS`, such as `tcp`, with `rc,cuda_copy,cuda_ipc,self,sm`. RoCE setup selects a routable GID only when fabric rails agree, preserving TCP interfaces where needed. An explicit `UCX_IB_GID_INDEX` preserves the operator’s device/GID choice. Missing or inconsistent rail information produces a warning rather than a guaranteed cross-node configuration.

- Exclude module extra state from AutoModel weight refit, by *jQizhang (NVIDIA)*, [67bb712](https://github.com/NVIDIA-NeMo/RL/commit/67bb712110483c35276e0c7183a9e3137e15f12a).

    Refit skips state-dict entries whose final name component is `_extra_state`, preventing Transformer Engine metadata from being treated as Hugging Face weights. Ordinary tensors with other names remain eligible. This addresses compatibility after training with TE attention, including models without a state-dict adapter.

- Add opt-in Rubin worker-environment package overrides, by *kajalj22 (NVIDIA)*, [f5aa836](https://github.com/NVIDIA-NeMo/RL/commit/f5aa8369e71d6eb4ef67fd3d7a69e664a7e5fe02).

    `VENV_PACKAGE_OVERRIDES_DIR=docker/venv_overrides/rubin` selects newer Triton/NVRTC packages and a CUDA 13.4 PyTorch stack for vLLM; training environments retain their locked PyTorch. The documented build skips TRT-LLM, and CI adds build-only jobs without Rubin GPU validation. Re-syncing worker environments restores locked packages. The commit also advances the AutoModel submodule pointer and defaults vLLM workers to `TORCH_DIST_USE_NCCL2=0` to avoid inherited-rank GPU selection problems with PyTorch 2.15.

- Include SM103 in default TensorRT-LLM builds, by *shuyixiong*, [c5a1623](https://github.com/NVIDIA-NeMo/RL/commit/c5a1623717490dd30c765fd5f612d5e258632dac).

    The default architecture list becomes `90-real;100-real;103-real`, covering the documented H100, GB200/B200, and GB300/B300 targets. Additional uv cache keys track build inputs and environment overrides so changed settings invalidate cached wheels. Other targets still require `BUILD_CUSTOM_TRTLLM_ARCH`; adding an architecture does not establish a throughput improvement.

- Let Megatron Bridge choose GLM-5 pipeline boundaries, by *Kamran Jafari (NVIDIA)*, [b421415](https://github.com/NVIDIA-NeMo/RL/commit/b421415e69d2ff303aed34960a5de6c3ad6ee16b).

    Three GLM-5.1/5.2 recipes remove `num_layers_in_first_pipeline_stage` and `num_layers_in_last_pipeline_stage`, which Megatron Core rejects for these Hybrid models. Derived recipes should leave those settings unset so Bridge can place DSA-aligned stage boundaries.

- Introduce weekly test-suite budgets and retire 33 scheduled recipes, by *Terry Kong (NVIDIA)*, [0efca82](https://github.com/NVIDIA-NeMo/RL/commit/0efca828ce3351793824541d1eaae153778d2d80).

    Nightly, release, and performance suites receive separate H100/GB200 weekly GPU-hour limits. Retired recipes remain in the tree and validation inventory but leave scheduled execution, changing automated coverage rather than removing model implementations. The launcher also resets `GPUS_PER_NODE` per script, preventing a preceding four-GPU recipe from affecting a later script that expects the eight-GPU default.

### 🟢 Low Priority

- Retry transient actor-state changes in the chaos test, by *svcnemo-autobot (NVIDIA)*, [45490f5](https://github.com/NVIDIA-NeMo/RL/commit/45490f52f8ead1cbd3d544a97c2067abb0b52382).

    The test rechecks a candidate actor immediately before signaling it and retries within the existing wait budget if Ray changes its title. Failed process-title reads are skipped. This reduces test failures caused by victim-selection races; it does not change runtime recovery behavior.

- Scale the distillation test’s memory ceiling to GPU capacity, by *Bin Guo*, [460d7e7](https://github.com/NVIDIA-NeMo/RL/commit/460d7e7954f804c26c9dd6275f4d3e98677f8c93).

    The recipe’s metric check replaces a fixed 150-GB ceiling with approximately 80% of the first GPU’s reported total memory, accommodating capacity-dependent vLLM KV-cache allocation on GB300. This is a test-threshold correction, not a reduction in training memory consumption.

- Align SingleController configuration tests with runtime loss construction, by *alexandery-nvidia (NVIDIA)*, [705afc0](https://github.com/NVIDIA-NeMo/RL/commit/705afc01b8f7d890d9f0abe0b0861dceae49a5bf).

    Setup and the configuration test share `_build_loss_fn`, forwarding the sequence-logprob threshold, fused-logprob setting, distillation configuration, and diagnostic-output flags consistently. Coverage includes `loss_fn.seq_logprob_error_in_loss=true`, avoiding a test-only rejection caused by constructing the loss without its configured threshold.

## Newly Submitted Issues

These are captured reports and requests. Their descriptions are not independently confirmed regressions, and a closed state does not establish that a fix shipped.

- [#5890](https://github.com/NVIDIA-NeMo/RL/issues/5890) (open): Reports that `reference_policy_kl_type: "k2"` in the ProRLv2 and model-optimization examples no longer gives the intended expected KL gradient after an earlier importance-weighting change. The reporter supplies a CPU illustration and suggests `k1` or `k3`, but has not measured the effect in a training run.

- [#5862](https://github.com/NVIDIA-NeMo/RL/issues/5862) (open): Reports that Forest capture with `selection_policy: all_captured` and `max_rows_per_rollout: 1` can discard the scored segment when a harness substitutes a local response ID. The described fallback favors an extended chain over an independently scored root. The reporter observed both rows training without the cap, although terminal attribution still differed.

- [#5866](https://github.com/NVIDIA-NeMo/RL/issues/5866) (closed): Reports a related non-Forest attribution problem: changing only `response.id` can attach a reward to another chain’s unmasked training tokens. The reporter identifies an explicit `terminal_response_id` preserving the scored call’s native ID as a workaround for this case. The captured closure reason is **duplicate**, not evidence of a shipped fix.

- [#5891](https://github.com/NVIDIA-NeMo/RL/issues/5891) (open): Requests Dr. GRPO loss reduction with a fixed denominator, such as batch size multiplied by maximum generation length. The proposal would extend `ObjectiveReduction` alongside existing advantage settings that disable reward-standard-deviation normalization. It remains a feature request; the selected commits do not implement this reduction.

- [#5851](https://github.com/NVIDIA-NeMo/RL/issues/5851) (open): Reports logging differences between synchronous Gym and async SingleController GRPO: group-level medians, standard deviations, and percentiles are aggregated differently, and the `max_` prefix causes `max_gen_tokens_per_turn/mean` to take a maximum. This can make execution-mode changes resemble model-behavior changes. The report explicitly concerns logging only.

- [#5852](https://github.com/NVIDIA-NeMo/RL/issues/5852) (open): Requests deferred model loading or early HTTP/frontend URL reservation for TensorRT-LLM. The merged integration currently starts Gym through `_spinup_gym_after_generation` once generation URLs exist. The proposed follow-up would allow Gym startup through the standard earlier initialization path; it is not included in the merged backend support.

## Stats

- **Total Commits**: 27
- **Analyzed Commits**: 27
- **Active Contributors**: 16
- **Files Changed**: 353 unique paths (558 file changes summed across commits)
- **Training-Specific Commits**: 17 (63.0% of total), counting only commits touching `nemo_rl/algorithms/*`, `nemo_rl/models/policy/*`, `nemo_rl/models/value/*`, or `nemo_rl/config/*`
- **New Issues**: 6 (5 open, 1 closed at collection time)

---

*Generated locally with Codex for review from the supplied frozen manifest, issue snapshot, and repository diffs. This is a local preview, not a production-published report or GitHub Actions artifact. Verify key conclusions against the linked commits and issues.*