# verl Weekly Digest - 2026-12-24

## Summary
Rollout weight sync dominated the week. `sharded_nixl` was removed in favor of the hardware-neutral `sharded_p2p` engine (**breaking config change**), GPU and NPU now share the native vLLM reload lifecycle, and a layerwise-reload fix stops IPC bucket reuse from corrupting synced weights. Also new: driver-planned KK mini-batch balancing for the V1 trainer, an opt-in Mooncake KV cache pool, and several **performance** and memory fixes to the linear cross-entropy kernels. Among new issues, users report that `vllm_sparse_nccl` silently corrupts MoE weights on Hopper with vLLM 0.35 (#9357) and that V1 padding skews the adaptive reward-**KL** controller (#9342). Both are still open and unconfirmed.

Source: [verl-project/verl](https://github.com/verl-project/verl), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-17T23:05:48Z through 2026-12-24T23:05:48Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

**Weight sync and checkpoint engines**

- Replace `sharded_nixl` checkpoint engine with hardware-neutral `sharded_p2p` over pluggable P2PEngine by *Jianjun Zhong* [f46cf8c](https://github.com/verl-project/verl/commit/f46cf8c2efbc6109a33facfcd563931bbd0764c8)

    **Breaking config migration:** `sharded_nixl` (`ShardedNixlCheckpointEngine`) is removed with no legacy alias. Any config that still names it must switch to `sharded_p2p`. The new `ShardedP2PCheckpointEngine` runs on `nixl` (CUDA/**ROCm**), `hixl` (Ascend NPU) or `loopback` (CPU CI). It drops per-slice payload checksums, so silent payload corruption is no longer detected at runtime. The PR reports bit-exact weights and 1.26×–8.54× faster cross-node sync than `sharded_nixl`. It also adds Megatron grouped-MoE export (including `ETP>1`) and host-staged oversized-weight IPC for **vLLM**. Validation was on NVIDIA H20 and Ascend only, so AMD users should verify weight sync themselves.

- Share the native vLLM weight reload lifecycle (Direct/Layerwise) between GPU and Ascend NPU rollout workers by *Annarine* [8f77629](https://github.com/verl-project/verl/commit/8f776298a10965cb0970eddaaad88f73e4c14fad)

    GPU and NPU now share one base-weight update path that calls `start_reload`/`finish_reload` once per model, including the MTP drafter. Upgrade notes:
    - The Ascend path needs the vLLM 0.34.0 stack.
    - Dynamic EPLB now raises `NotImplementedError` on both GPU and NPU.
    - Partial reloads have no rollback.
    - Direct mode may need extra memory.
    - `nvfp4_per_token_patch.py` is merged into `quant_patch.py`, so imports of the old module must change.

    Quant patches are now platform-aware. The tests show **ROCm** applying only the KV-scale patch.

- Preserve IPC bucket weights during vLLM layerwise reload by copying bucket-backed views when needed by *Adababy* [3218754](https://github.com/verl-project/verl/commit/3218754735ad304b13e3e90ebb0b5ee70dbaca3b)

    Fixes a **rollout** weight-sync correctness bug that the commit links to #9371. The layerwise loader could replay a shard after its IPC bucket had been reused, so the model or MTP drafter received wrong weights. The new `copy_bucket_views` option is enabled only when vLLM is not in direct reload mode, so direct reloads stay zero-copy. The copy path costs some memory and time. There are no config or wire-format changes, and non-NPU devices such as **ROCm** using layerwise reload also get the fix.

**Training and RL algorithms**

- Driver-owned per-mini-batch Karmarkar–Karp (KK) balancing for V1 PPO trainer, with new `mini_batch_mode` by *FZY* [9aa050b](https://github.com/verl-project/verl/commit/9aa050bfbc739f7edcfcc546455ba88033e791e2)

    The V1 driver now plans every DP rank's mini- and micro-batches with KK balancing on per-sequence FLOPs. This adds `trainer.v1.mini_batch_mode` (default `fixed_trajectory`, or opt-in `fixed_sample`) and `trainer.v1.sampler.sync_refill_failed_groups`. In the default mode, **PPO**/**GRPO** optimizer-step membership and update count are preserved. Static batching now pads to a larger window, and incompatible windows are rejected before dispatch. Losses that depend on micro-batch statistics (`kl-conv`, `clip-conv`) can vary with the partitioning. The author validated correctness only and made no throughput claims.

- Support MoE Rollout Routing Replay (R3) for the **FSDP**Turbo actor backend by *Zhang Lei* [43f1c38](https://github.com/verl-project/verl/commit/43f1c38ad7be118911c463758123ce68e21e5a48)

    Routed experts captured during **rollout** are replayed during training so routing stays consistent. To enable it, set `rollout.enable_rollout_routing_replay=true` and `+actor.fsdp_config.router_replay.mode=R3`. It also needs a matching FSDPTurbo version and `router_replay_plan` settings. Check the plan's module-name key, because the docs and the PR description disagree. This targets Ascend/NPU.

- Support Qwen4-35B-A3B **GRPO** with FSDP-Turbo on Ascend (frozen PLE tables, R3 expert replay, HF export) by *Albert Zhang* [2379abf](https://github.com/verl-project/verl/commit/2379abf57dd01fb33583f7611574a8ad65153d3b)

    Adds a new FSDP-Turbo engine path with **vLLM** rollout, R3 expert replay, and config, tokenizer and **agent loop** changes. The author reports a 200-step DAPO run on 8 Ascend NPUs with a mean LogP diff of about 0.007. Exporting the 38 GiB of frozen PLE tables raised rank-0 host RSS by about 7 GiB.

- Add DeepSeek-V4.1 multimodal SFT support and per-family **QAT** ops config for VeOmniEngine on Ascend by *Joel (ByteDance)* [0bf7130](https://github.com/verl-project/verl/commit/0bf7130898f66ec2141e19fb0cf2c79551d79652)

    Adds new `VeOmniEngine` config fields (`context_parallel_size`, `emb_parallel_size`, `*_implementation` selectors) and per-family `OpsSelection` QAT settings. Review the `veomni.yaml` changes before upgrading. It also fixes `ASCEND_CUSTOM_OPP_PATH` being shadowed by vLLM-Ascend, which broke CANN 9.3.0 training ops. No **ROCm** impact.

**Rollout infrastructure**

- Offload vLLM rollout KV to a shared Mooncake cache pool (new `kv_cache_pool` config, Ascend PD moves to `MooncakeConnectorV2`) by *zhichao-lin (Huawei)* [a0a9541](https://github.com/verl-project/verl/commit/a0a9541f76bfe1200276d1d2d6eca6f9f4e98d84)

    The new `rollout.kv_cache_pool` option is off by default. When enabled, **vLLM** replicas share prefix KV through a Mooncake store. It requires prefix caching and `mooncake-transfer-engine`, and it is rejected with `separate_async`. Even with the pool off, Ascend PD now uses `MooncakeConnectorV2`, reserves `tp + 1` ports per engine, and changes abort and sleep ordering. The only validation is the author's Ascend smoke runs.

**Linear cross-entropy kernels (performance and memory)**

- Optimize multi-label linear cross-entropy kernels for CUDA and Ascend by *Joel (ByteDance)* [531dd74](https://github.com/verl-project/verl/commit/531dd74aab2184ad83f131c92c9387a45785bc05)

    Large **performance** and peak-memory gains for `topk > 1` `linear_cross_entropy` (for example Score Centering), in Triton and TileLang on **CUDA** SM80–SM120 and Ascend. No API changes. It also fixes an Ascend 910 UB overflow and a TileLang compile failure.

- Fix Triton linear cross-entropy kernels' register spilling that inflated the CUDA per-thread stack by *Joel (ByteDance)* [a0e42ac](https://github.com/verl-project/verl/commit/a0e42ac070b2ec4eca7dd378dc9b20a3b1f02af9)

    Fixes the root cause of #9412. `CU_LIMIT_STACK_SIZE` no longer grows from 1,024 B to 16,560 B, which had pinned several GiB outside PyTorch's allocator and could cause **CUDA** OOM when a colocated **rollout** woke its KV cache. It also touches `pyproject.toml`/`uv.lock`, so check the dependency changes.

- Speed up the CUDA Triton split-N top-k backward for linear cross-entropy by skipping unmatched logit updates by *FrogEye22* [5e329f3](https://github.com/verl-project/verl/commit/5e329f303d5a35ee6626137141befac52c0e8a06)

    With more than 32 labels, CE + **entropy** backward drops from 79.5 to 10.5 ms in the PR's 129-label RTX 3090 benchmark, and full output-layer time falls 57–83% at large shapes. Gradients match. This is CUDA-only, with no API changes.

### 🟡 Medium Priority

- Bound Triton linear cross-entropy split-N backward workspace to cut peak **CUDA** memory by *FrogEye22* [072d75e](https://github.com/verl-project/verl/commit/072d75e93fa36caf68b54072df3b7b11afe45f01)

    The backward no longer makes a second packed copy of the workspace. A 131k-token TP=4 backward that used to OOM now peaks at 9.7 GiB per rank, and outputs are unchanged. This is limited to the CUDA path.

- Fix Ascend 910 UB overflow in Triton linear cross-entropy softcap kernels by *Joel (ByteDance)* [c6be613](https://github.com/verl-project/verl/commit/c6be613b08b0c2904638e2801886f01cf40180ac)

    Replaces `tl.math.tanh` with an exp-based tanh to stop softcap LCE crashes under `triton-ascend>=3.6.0.post3`. Ascend only.

- Make FSDP `batch_invariant` actor log-probs bitwise match the vLLM 0.34+ V2 sampler by *vOv* [eb5e692](https://github.com/verl-project/verl/commit/eb5e6920883b9936ad2eaacc03b95feb47e3ab5d)

    On GPU, the code now calls vLLM's V2 sampler kernels with an analytic backward. Reported mismatched rows drop from about 100 of 4096 to 0. Constraints: vLLM's V1 runner (0.33 and earlier) no longer matches, all requests must share one temperature, and vLLM must be installed in the trainer.

- Harden ShardedP2P checkpoint engine and HIXL backend for direct colocate weight sync by *Jianjun Zhong* [d1ad280](https://github.com/verl-project/verl/commit/d1ad280f6d477b11bfc9c804e1dff70186b5f3f0)

    Adds `supports_reregister`, opt-in `ephemeral_buffers`, HIXL port-collision retry, a Host RoCE fallback, and fixes for 600 s hangs. The only default behavior change is the ZMQ bind-IP precedence: `VERL_ZMQ_IP`, then the Ray node IP, then `VERL_P2P_HOST`, then `127.0.0.1`.

- Delegate HF weight export in FSDPTurbo engine to `FSDPTurbo.export_hf_weights` by *Zhang Lei* [2a97b33](https://github.com/verl-project/verl/commit/2a97b338d256d7f297dc40701551fbdbefd9dd92)

    Models with fused or transposed expert layouts can stream HF-format weights to **vLLM**/**SGLang** without model-specific verl code. It is backward-compatible with older FSDPTurbo versions and needs no config changes.

- Faster MXFP8 rollout on MI355X: four TP1 vLLM engines, AITER unified attention, and `CU_NUM=0` in the ROCm Dockerfile by *Vivicai1005* [524c819](https://github.com/verl-project/verl/commit/524c8199c483cf69c209c79a58f999a84abb52d2)

    **ROCm/AMD:** the example now defaults to `ROLLOUT_TP=1` and AITER unified attention. The image sets `CU_NUM=0`, which fixes AITER GEMM build failures at TP1. Reported step time drops from 334.2s to 312.3s (MXFP8). Rebuild the image and expect higher rollout memory per GPU.

- Add ROCm zero-mismatch DeepSeek-V4-Flash GRPO guide and launcher using RL-Kernel by *maxiaosong1124* [71cafa1](https://github.com/verl-project/verl/commit/71cafa199b77e532e0bc985ab30d78f5c172519e)

    Docs and launcher only. The guide shows **GRPO** on DeepSeek-V4-Flash on 2×8 **AMD** MI308X with 0 raw FP32 train–rollout log-prob mismatches, using pinned verl, vLLM, Megatron-Core and RL-Kernel commits. The results come from the author and are not verified by the commit.

- Ascend Docker and dependency updates:
  - Upgrade Ascend vLLM builds to v0.34.0 with CANN 9.3.0 by *renjunying2 (Huawei)* [45a81b6](https://github.com/verl-project/verl/commit/45a81b6e13cd0999c83b5e9311ba34e8dde265b1)
  - Fix Ascend vLLM Docker builds to use the available CANN 9.3.0-beta.2 base images by *renjunying2 (Huawei)* [fdef112](https://github.com/verl-project/verl/commit/fdef11279e2e3330c40c085d21635dd9a5aebb7f)
  - Upgrade CANN base images to 9.3.0.P036 for Ascend vLLM builds by *renjunying2 (Huawei)* [a059886](https://github.com/verl-project/verl/commit/a0598864b16d04c368bc400f4da331a404a2e5e9)
  - Upgrade torch-npu to 2.10.0.post7 and triton-ascend to 3.6.0.post2 in the Ascend **SGLang** CANN 9.1.0 Dockerfiles by *fangweii1* [c147f56](https://github.com/verl-project/verl/commit/c147f560992eda47e4b599f20d536b63c51d23a4)
  - Add `/.dockerenv` to Ascend Docker images to prevent **Ray** actor creation hangs by *lxb007981* [b7b7ad1](https://github.com/verl-project/verl/commit/b7b7ad170622399b511d68cc08a80d43c59d3f1c)
  - Preinstall CPU torchaudio in Ascend Docker images and add a smoke-test workflow by *wjz* [2a92cfe](https://github.com/verl-project/verl/commit/2a92cfebc2b6619d8fa72bb9d36423c639839bef)
  - Restore CPU torchaudio 2.11.0 in the Ascend 9.3.0 vLLM images by *wucong25* [e5535a0](https://github.com/verl-project/verl/commit/e5535a0e1b882f1f896379b4bfd638d5f4e4dd13)

    Ascend NPU users should rebuild or pull the updated images. They move the Ascend vLLM stack to vLLM-Ascend v0.34.0 / CANN 9.3.0 and fix the Triton driver errors behind fused-kernel failures in the SGLang images. They also make torchaudio importable on NPU hosts and work around a driver fork deadlock that left Ray actors stuck in `PENDING_CREATION`. For existing containers, the manual workaround is to run `touch /.dockerenv` on every node. No ROCm or CUDA impact.

### 🟢 Low Priority

- Fix mini-batch trace CPU tests on main (set `prepare_batch_fn`, accept optional group in `get_world_size` stub) by *Xiaoyuan Wang* [57e365a](https://github.com/verl-project/verl/commit/57e365a0a50b841f5174fa83b33eee26a5ecd98d)

    Test-only fix for `cpu_unit_tests` failures. No runtime impact.

- Make the multimodal tool agent test deterministic with Qwen3.5 native tool format, plus CI fixes by *Joel (ByteDance)* [1e6d688](https://github.com/verl-project/verl/commit/1e6d6885a7150c07d422abf922a5b56d8139b2c4)

    Fixes flaky **agent loop**/**multi-turn** tests on SGLang/vLLM, removes an unused chat template, and drops two SGLang CI steps. No runtime changes.

- Add TPU CI (Cloud TPU v6e on GKE) workflows for the `examples/tpu` recipes by *Jialei Chen (Google)* [ab33b17](https://github.com/verl-project/verl/commit/ab33b17b61bea26c6471090ecafa0292e724bf96)

    Adds TPU unit, SFT-resume, **GRPO** and nightly jobs. They stay skipped until `TPU_CI_RUNNER` is set.

- Add Ascend documentation doctests and weekly/manual NPU CI for install and GRPO Quick Start by *likaizheng666-sketch* [fd999d4](https://github.com/verl-project/verl/commit/fd999d4aafc296496da94e455056410764669607)

    CI-only coverage of the documented Ascend install and Quick Start steps, plus a check that the image and package pins in the docs match the install scripts.

- Add nightly 4-node Kimi-K3 Ascend CI using verl-ascend-recipe patches by *renjunying2 (Huawei)* [2365735](https://github.com/verl-project/verl/commit/23657a358971bda3ce761e067be20ca7078b8ca4)

    Ascend-only CI infrastructure. No user-facing changes.

- Fix vLLM worker cleanup and weight-transfer timeouts in Ascend CI by *renjunying2 (Huawei)* [31d05ae](https://github.com/verl-project/verl/commit/31d05ae414410d417165f85e212a04af786fd0f4)

    Kills orphaned vLLM workers between CI steps and raises the NPU bucketed-transfer test timeout to 120s.

- Integrate four SGLang Ascend CI workflows into NPU coverage collection and centralized PR routing by *lxb007981* [35dc805](https://github.com/verl-project/verl/commit/35dc805dff9f45cd51901c80f49e8bb8c9b206c5)

    CI-only. Daily NPU coverage grows from 10 to 14 workflows.

- Update Qwen3-30B Megatron **SGLang** Ascend nightly script for SGLang v1.0.0 by *fangweii1* [350e098](https://github.com/verl-project/verl/commit/350e098f00bca7acf4fa1fdc2ad69a725ebff991)

    CI script only. Migration hint: SGLang v1.0.0 no longer accepts the `enable_dp_attention` engine kwarg.

- Remove legacy CANN 8.5.0 v0.9.1 **SGLang** image build jobs from Ascend A2/A3 workflows by *fangweii1* [df1fb2b](https://github.com/verl-project/verl/commit/df1fb2bec40c3fc328044e8fba32883cc1df4616)

    Stops failing daily rebuilds of frozen images. Images that were already published are unchanged.

- Add Oumi to the "Awesome Projects Built with verl" list in the README by *damon-wild-oumi (Oumi)* [4323e8e](https://github.com/verl-project/verl/commit/4323e8ec7a9c02b8bdf7a0d9e52aa475219272f6)

    Documentation only.

## Newly Submitted Issues

**Training correctness and data (focus area)**

- [#9342](https://github.com/verl-project/verl/issues/9342) (open): Reports that in the V1 trainer, synthetic padding rows count toward the reward-**KL** mean and the controller's step count when `use_kl_in_reward=True` and the controller is `adaptive`. In the reporter's CPU repro, this lowers the measured KL and can wrongly *decrease* the KL coefficient. They say the opt-in fix in #8984 does not cover the default path.
- [#9473](https://github.com/verl-project/verl/issues/9473) (open): Reports that `MultiTurnSFTDataset` sets `loss_mask` to 0 on the first two answer tokens of every turn when the template's generation prompt ends with `<think>` (DeepSeek-R1-Distill, and QwQ-32B for answers without a think block). Short classification or multiple-choice answers may go almost untrained. No warning is raised.
- [#9506](https://github.com/verl-project/verl/issues/9506) (open): Reports that `distillation_loss.use_chunked_topk` and `chunked_topk_chunk_size` are missing from the YAML configs. Plain Hydra overrides fail, and users must use the `+` append form.
- [#9421](https://github.com/verl-project/verl/issues/9421) (open): A user on verl 0.10.0 asks whether the documented `actor.freeze_vision_tower` option is actually implemented. They could not find it used anywhere in the code.

**Rollout weight sync and memory**

- [#9357](https://github.com/verl-project/verl/issues/9357) (open): Reports that `checkpoint_engine.backend=vllm_sparse_nccl` silently corrupts MoE expert gate/up (`w13`) weights on Hopper with vLLM 0.35. vLLM's default FlashInfer CuTe-DSL MoE backend reorders those weights after load, and sparse patches are written in checkpoint order. The reporter reproduced it inside vLLM's example (not end-to-end in verl) and saw garbage generations with no error. The suggested workaround is `engine_kwargs.vllm.moe_backend=triton`.
- [#9371](https://github.com/verl-project/verl/issues/9371) (closed): Reports that with unmerged LoRA and `load_format=dummy`, vLLM layerwise reload loaded base weights from an overwritten IPC bucket. On Qwen3-4B at the default 2048 MB bucket, the reporter measured a 0.76 mean rollout/actor log-prob diff, and they call it a regression from #8780. Commit [3218754](https://github.com/verl-project/verl/commit/3218754735ad304b13e3e90ebb0b5ee70dbaca3b) above references this issue, but the closed state alone does not confirm the fix.
- [#9420](https://github.com/verl-project/verl/issues/9420) (closed): Reports that after a failed rollout-side apply, a retry with `delta_sharded` can report success and resume generation with **stale weights**. The reporter showed this with a CPU fault-injection script.
- [#9412](https://github.com/verl-project/verl/issues/9412) (closed): Reports that the Triton fused linear cross-entropy kernel grows the **CUDA** per-thread stack limit, which held about 3.8 GiB and caused OOM on vLLM KV cache wake-up. Commit [a0e42ac](https://github.com/verl-project/verl/commit/a0e42ac070b2ec4eca7dd378dc9b20a3b1f02af9) above says it fixes the root cause.
- [#9458](https://github.com/verl-project/verl/issues/9458) (open): Reports that FSDP2 has every shard-group leader load a full CPU copy of the model when `fsdp_size < world_size`, but broadcasts only from global rank 0. This wastes host memory (about 230–290 MiB per leader in a small test).
- [#9374](https://github.com/verl-project/verl/issues/9374) (closed): Reports that `logprobs_from_logits_v2` runs once per token on 2-D remove-padding logits when flash-attn CE is off, including under `full_determinism`. That made `train_batch` about 1.55× slower in the reporter's test, and they propose chunking.

**RFCs and project infrastructure**

- [#9497](https://github.com/verl-project/verl/issues/9497) (open): RFC on a drafter lifecycle for speculative rollout. The author measured that EAGLE-3 and MTP drafters are silently inactive under the default config, making generation 27–88% slower with no error or metric. They propose per-drafter lifecycle declarations, a single "speculation active" check, and always-on acceptance metrics.
- [#9432](https://github.com/verl-project/verl/issues/9432) (open): RFC for an inference engine service abstraction with control, scheduling and data planes, aimed at PD-aware global load balancing, pluggable routers and weight-version consistency.
- [#9407](https://github.com/verl-project/verl/issues/9407) (open): RFC to coordinate verl's move to unified Megatron-LM now that Megatron-Bridge is being archived. It covers packaging (`megatron-bridge` pins in pyproject, uv.lock and the CUDA/ROCm/Ascend Dockerfiles), import-path migration, and downstream verl CI in Megatron-LM.
- [#9384](https://github.com/verl-project/verl/issues/9384) (closed): RFC on fault tolerance for agent-loop workers. It proposes detecting dead `AgentLoopWorkerTQ` actors, re-dispatching their lost sessions, and cleaning up orphaned sandboxes, behind a switch that is off by default.
- [#9362](https://github.com/verl-project/verl/issues/9362) (open): A user-reported security concern, written in Chinese. It says `.github/workflows/doc-review.yml` runs on `pull_request_target` with `contents: write`, repository secrets and a third-party Action, which could let PRs execute external code with elevated privileges. The suggested fix is `pull_request` with read-only permissions.

## Stats
- **Total Commits**: 35
- **Analyzed Commits**: 35 (all commits analyzed)
- **Active Contributors**: 21
- **Files Changed**: 285 file changes summed across commits (+21,843 / −5,802 lines)
- **Training-Specific Commits**: 8 (22.9% of total)
- **New Issues**: 15 (10 open, 5 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
