# verl Weekly Digest - 2026-12-03

## Summary
This week brought several breaking changes. The package hierarchy was reorganized (`verl.utils`, models, tools and rollout backends all moved). `use_remove_padding`, `use_dynamic_bsz` and `use_fused_kernels` are now on by default, with a new hardware-aware `auto` fused linear cross-entropy backend. V1 rollout dispatch now goes through a `StreamingDataloader` **Ray** actor, which replaces `num_warmup_batches` with `watermark_batches`. Also new are a `sharded_nixl` **checkpoint** engine, an **AMD** MI350/MI355 MXFP8 RL path, and a fix for silent **ROCm** **vLLM** MoE corruption after weight reload. Among new issues, users report that the V1 trainer crashes on step 1 whenever no reference policy is configured (#8891), and that colocated weight sync can silently send stale weights (#8976). Neither report has been confirmed as a regression.

Source: [verl-project/verl](https://github.com/verl-project/verl), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-11-26T23:15:27Z through 2026-12-03T23:15:27Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

**Breaking package and config changes (read before upgrading)**

- [BREAKING] Reorganize package hierarchy: regroup `verl/utils`, move models, tools and rollout backends, and remove legacy modules by *Joel (ByteDance)* [4b10aba](https://github.com/verl-project/verl/commit/4b10abad366ab881636d279363ae77a01b11b51b)

    This breaks import paths. `verl.utils.*` is split into the `dataset`, `distributed`, `logger`, `misc`, `profiler`, `tensor` and `tokenizer` subpackages. `verl/models/transformers` moves to `verl.workers.engine.fsdp.models` and `verl/models/mcore` moves to `verl.workers.engine.megatron.models`. The rollout packages are renamed to `verl.workers.rollout.{vllm,sglang,trtllm}`, so update any custom Hydra `_target_` strings. `verl/tools/*` moves to `verl.experimental.agent_loop.tools.*`. `HFRollout`, `NaiveRollout`, `verl/third_party/` and the legacy reward managers are removed, along with these `reward_score` presets: `prime_math`, `prime_code`, `sandbox_fusion`, `rlla` and `search_r1_like_qa_em`. `verl.trainer.config` still re-exports the moved config classes. **ROCm** users should re-check custom imports.

- [BREAKING] Enable `use_remove_padding` and `use_dynamic_bsz` by default for actor, ref, critic and rollout by *Joel (ByteDance)* [ad1bc16](https://github.com/verl-project/verl/commit/ad1bc16836ad07ac349598a1ae1ad26a6c8ada2f)

    The new defaults apply to the `dp`, `megatron`, `veomni` and `torchtitan` engines. Runs that don't set these flags explicitly will see different micro-batching, throughput and memory use. To keep static batching, set `use_dynamic_bsz=False` together with the `*_micro_batch_size_per_gpu` values. For padded execution, also set `model.use_remove_padding=False`.

- [BREAKING] Enable `use_fused_kernels` by default with a hardware-aware `auto` fused linear cross-entropy backend by *Joel (ByteDance)* [287c161](https://github.com/verl-project/verl/commit/287c1614fbf58ff8083516abf5ca8e563b493c17)

    `use_fused_kernels` now defaults to `true` and `impl_backend` to `auto`. `auto` picks TileLang on NVIDIA and Ascend 950, and Triton on Ascend 910, **AMD**, XPU and other hardware. Check **FSDP**/**Megatron** runs for changes in log-prob numerics, memory and **performance**. To restore eager behavior, set `use_fused_kernels: false`. `requirements-npu.txt` adds `tilelang==0.1.15`. Only mocked CPU tests cover **ROCm** selection, so AMD users should validate correctness before relying on the new default.

- [BREAKING] Modularize transformer monkey patches; remove legacy per-model forwards, TiledMLP, PrefixGrouper and the `torch` fused-kernel backend by *Joel (ByteDance)* [4525109](https://github.com/verl-project/verl/commit/4525109047c10e4e8145751a86c4fef3d1f47a0d)

    The `tiled_mlp` and `use_prefix_grouper` config fields are removed, so configs that set them must be migrated. `impl_backend: torch` is no longer accepted. The per-model patches for llama, qwen2, qwen2_vl, qwen3_vl, glm4v, kimi_vl and apertus are dropped in favor of Transformers v5 native support, so a Transformers v5 environment is expected. The `examples/prefix_grouper/` examples are removed. Liger FLSCE now works on a single rank.

- Restructure fused linear cross-entropy into Triton, TileLang and Liger backends for **CUDA** and Ascend by *Joel (ByteDance)* [90b3f11](https://github.com/verl-project/verl/commit/90b3f11fd7bf85ba4ab2ce7dbf8d7922bb145fd0)

    The kernels now support `topk>1` and entropy, and the old module paths have moved. Peak memory drops to about 5–10 GiB, versus 49–65 GiB for eager. Speed is mixed: on CUDA, TileLang is 1.17–1.62x faster than eager at TP=4 but slower at TP=1 with `topk=1`, and Triton is often slower, down to 0.21x. On Ascend 950, TileLang is 1.15–1.37x faster. Numerical error versus the FP32 reference is lower than eager.

- [BREAKING] Stream V1 **rollout** dispatch through a `StreamingDataloader` **Ray** actor with session-watermark refill by *Begunner* [6cfea91](https://github.com/verl-project/verl/commit/6cfea91057b6b62d84c275b2cce412252e5b13b5)

    This replaces `replay_buffer.py`. In **async** modes, `trainer.v1.separate_async.num_warmup_batches` is replaced by `watermark_batches`. A new `max_outstanding_batches` setting (default 4) limits staleness and TransferQueue memory. Migrate your configs and scripts before upgrading. Custom samplers must now subclass the streaming dataloader and override `_terminal_eviction_reasons` and `_select_prompt_uids`.

**Training correctness fixes**

- Apply vllm#71171 patch in the **ROCm** Docker image to keep **MoE** weight padding across direct reload by *Yuhan Yang (AMD)* [42a9da8](https://github.com/verl-project/verl/commit/42a9da862b6df92dc80ee6dd112804194d60b80a)

    This fixes a silent correctness bug in BF16 MoE **rollout** with **vLLM** on **ROCm**: after a `VLLM_RELOAD_MODE=direct` weight sync, every MoE layer read the wrong expert rows. On MI355X with Qwen3-30B-A3B, `rollout_corr/kl` fell from 2.99 to 0.0010 and step-1 time from 1185 s to 820 s. Rebuild from `Dockerfile.rocm`. The prebuilt `verlai/verl:rocm7.14_torch2.12_release_1112` image still contains the bug.

- Preserve MoE routed-experts across tool turns in ToolAgentLoop for R3 replay by *QwenApp* [6d8eb08](https://github.com/verl-project/verl/commit/6d8eb08c5f09210aeaf4598229c99624d4084d10)

    This fixes a training correctness bug in **multi-turn** **agent loop** rollout. Before the fix, later turns overwrote the routing snapshot, so router replay used routes that didn't match the rollout logprobs. The PR reports that the fix cuts K3 **KL** by 61–70% on Qwen3.5-35B-A3B with **SGLang** and **Megatron**. Users of multi-turn tool use with MoE router replay should upgrade.

- Run fused LM head projections through FSDP2 hooks so untied heads can be sharded independently, fixing #8091 by *cyanseek* [7592d06](https://github.com/verl-project/verl/commit/7592d06cdb23960a39409229d90fbe48eca0f182)

    This fixes an **FSDP**2 post-backward crash with `use_fused_kernels` and untied LM heads under gradient accumulation. It covers the dense, Qwen2-VL, Qwen3-VL, Qwen3.5 and GLM4V adapters. No config or **checkpoint** changes are needed.

**New backends and hardware paths**

- Add `sharded_nixl` **checkpoint** engine that syncs weights with no trainer-side all-gather (**FSDP** and **Megatron** to **vLLM**) by *Rafi Wiener* [f4fb2b6](https://github.com/verl-project/verl/commit/f4fb2b63fd00af9bf4c9f584c336436e3cdbc72c)

    This is an opt-in backend for disaggregated rollout. Reported weight-sync time for Qwen3-235B-A22B drops from about 21 s to about 6.4 s, but `nccl` is still faster on small dense models. It needs `pip install nixl`, a separate rollout (tested only with v1 `separate_async`) and `backend: sharded_nixl`. LoRA, quantized rollouts and EPLB are rejected at startup. CI does not run the GPU tests.

- Enable MXFP8 RL on **AMD** MI350/MI355 (gfx950) with **ROCm** fixes, a new ROCm 10.3 Docker image, and an example script by *Vivicai1005* [72aa254](https://github.com/verl-project/verl/commit/72aa254ecafaf7880aa86d4698e73a19e21eec5d)

    This adds a **Megatron**/**vLLM** MXFP8 path on gfx950 and a new `docker/rocm/Dockerfile.rocm103` image (vLLM v0.34.0 plus ROCm patches). The PR's 50-step **GRPO** run reports about 1.5% lower step time than BF16, about 8% faster generation, and a `rollout_corr/kl` 2.5–2.7× higher than BF16. Existing users are unaffected.

- Upgrade **ROCm** Docker image to **vLLM** 0.34.0 and update **SGLang** pin for FP8 weight sync by *Andhui* [e8737af](https://github.com/verl-project/verl/commit/e8737af4c65a7be7e090da0f7299914a2c928f4b)

    The **AMD** image now pins vLLM v0.34.0 (needed for the `start_reload`/`finish_reload` lifecycle), SGLang 0.5.23, transformers 5.18.0 and newer HF packages. Rebuild the image and don't mix it with older pins. SGLang training jobs were not rerun on the final image.

- Enable Ascend **vLLM** prefill/decode disaggregation and single-node multi-P/multi-D (NP×MD) **rollout** layouts by *MinjieZhang* [ca6f15b](https://github.com/verl-project/verl/commit/ca6f15b2663b8bd93dbb0d824f033a680009ff3a)

    New `rollout.disaggregation` fields (`prefill_replicas`, `decode_replicas` and others) support layouts such as 2P2D. Ascend requires `transfer_backend: mooncake` and vLLM-Ascend with PR #20213. Benchmarks are mixed: 1P2D is 4.5% faster than colocated, while 2P2D and 1P3D are slower. End-to-end validation is not yet complete.

### 🟡 Medium Priority

- Restore bucketed MTP completeness guard and fix Ascend MoE weight reload in **vLLM** **rollout** by *lxb007981* [cc4a859](https://github.com/verl-project/verl/commit/cc4a859f58bbab984339e570b9d7b8573e25f651)

    Bucketed weight sync with MTP drafters no longer fails before the drafter weights arrive. On Ascend, MoE gate/up weights now load into correctly shaped destinations. Older vLLM releases fall back to the previous loader.

- Support DeepSeek V4 context parallel with FSDP-Turbo on NPU, and fix vLLM Ascend MoE weight reload staging by *zhouhengan1211* [6750789](https://github.com/verl-project/verl/commit/67507893beb4d9d27b43a2fab81f350c0ca17f35)

    FSDP-Turbo now uses the full context-parallel group. The commit also fixes overlapping-write corruption during Ascend MoE expert weight staging. The config error now points to `fsdp_config.turbo_config.distributed`.

- Drop vLLM-only `detokenize` from teacher sampling params to fix SGLang on-policy **distillation** crash by *DeeproChoudhury* [cccc7ec](https://github.com/verl-project/verl/commit/cccc7ecba32eb9474b70bbd33b5faf7fc88759c7)

    OPD with an **SGLang** teacher (SGLang 0.5.20) no longer crashes on the first teacher request. **vLLM** teachers are unaffected.

- Keep **PPO** v1 profiling active through weight synchronization and add an `update_weights` stage annotation by *luelueFLY* [94e4726](https://github.com/verl-project/verl/commit/94e4726719820eeeec0bfdf0921f04d2d9b81a5d)

    Traces now include checkpointing and the actor-to-rollout weight sync, and profiling contexts persist across `await`. This was validated on Ascend NPU only.

- Delegate early RL-Insight init to the training logger and add opt-in vLLM request tracing by *WEI ZHENG* [a2f97de](https://github.com/verl-project/verl/commit/a2f97dea952490b3074c6237d06d02115d703e48)

    The new `actor_rollout_ref.rollout.trace.enable_otel` option (default `false`) exports **vLLM** request spans. It requires RL-Insight 0.4.0 or newer and the `rl_insight` logger.

- Add opt-in `metrics_as_tensors` flag to `compute_policy_loss_vanilla` for trace-safe **PPO** metrics by *wenjung2007* [f38c602](https://github.com/verl-project/verl/commit/f38c602fefdabc11d79d2f9cac390ae51f14ced8)

    When set, the flag returns detached 0-D tensors instead of floats so compiled or `make_fx` graphs can trace the loss. The default behavior is unchanged.

- Add opt-in graph-mode actor update (`TRAINER_MODE=graph_trainer`) to the Qwen3-30B-A3B and Qwen3.5 TPU **GRPO** recipes by *wenjung2007* [d5fd635](https://github.com/verl-project/verl/commit/d5fd63521bca75d6b0d4fbfbeaff18015267ef24)

    This changes TPU example scripts only. The Qwen3-30B script now defaults `MIXED_PRECISION_REDUCE=bfloat16`, and in the Qwen3.5 script `EP_DISPATCHER` is renamed to `EP_TRANSPORT`.

- Ascend **SGLang** Docker image updates by *fangweii1* [d831e7e](https://github.com/verl-project/verl/commit/d831e7e4ea88360649aee4d8aa29da8ec5b5cfa8), [fbaa926](https://github.com/verl-project/verl/commit/fbaa926cba0d490bba3717fedf8a1e519cd3bf83), [769b3e6](https://github.com/verl-project/verl/commit/769b3e600203af5257caad7b7cdb4588b75e4e2e)

    New CANN 9.1.0 A2/A3 SGLang images ship SGLang v0.5.20. torch-npu is now `2.10.0.post4` on x86_64 and `2.10.0.post6` on aarch64. The CANN 8.5 images are pinned to verl v0.9.1 with Megatron-Core 0.16, and the `latest-sglang-*` tags are replaced by versioned tags.

- Bump Ascend NPU Docker images to transformers 5.16.1 and flash-linear-attention-npu 26.10.0 by *zhouhengan1211* [c4b7a81](https://github.com/verl-project/verl/commit/c4b7a818d79448b515118fce53d611883416f5d0)

    NPU users on the vLLM 0.30.0 / vLLM-Ascend stack should rebuild their images or update these packages to match.

### 🟢 Low Priority

- Bump version to 0.11.0.dev by *Joel (ByteDance)* [cc3b857](https://github.com/verl-project/verl/commit/cc3b857976382b33f770adfefc3f246da62b406f)

    This marks the start of the next development cycle. There is no runtime impact.

- Add **AMD** **ROCm** (MI355X) linear_cross_entropy kernel benchmark results to the docs by *Yuhan Yang (AMD)* [60340a1](https://github.com/verl-project/verl/commit/60340a1e25d2069f6ab47cbc46ea1bce79cbee66)

    On MI355X the fused kernels cut peak memory sharply (65.26 GiB to about 5–6 GiB), but they run slower than eager: Triton at 0.58–0.77x and TileLang at 0.20–0.32x. There is no ROCm-tuned kernel yet.

- Lower weight-update bucket to 1024 MB in the Qwen3.5 122B Ascend NPU **GRPO** example to fix OOM by *zhouhengan1211* [1b0ab73](https://github.com/verl-project/verl/commit/1b0ab73ba733ecd8f567b4c6bf326f4fa499ab99)

    This changes one example script so it avoids OOM with vllm-ascend 0.30.0.

- Enable three-token MTP speculative rollout in GLM-5.2 Ascend nightly CI script by *lxb007981* [89fc990](https://github.com/verl-project/verl/commit/89fc990f53ada16e9cbdcd3f26ccbe5c00ea15d1)

    This changes a CI script only. It shows how to configure MTP rollout for GLM-5.2.

- Enable R3 (router replay) in the two Ascend Qwen **GRPO** **Megatron** **vLLM** E2E CI launchers by *XiangRun Liu* [7726f1f](https://github.com/verl-project/verl/commit/7726f1fdf4be3cc8dba199e6bfb2d8f2e76b003d)

    This adds R3 execution coverage on NPU CI. R3 requires the vLLM V2 model runner.

- Ascend CI maintenance: pytest teardown wrapper, HCCL diagnostics upload, removal of retired pypi mirror env vars, and markdown path filters by *lxb007981* [deecf4f](https://github.com/verl-project/verl/commit/deecf4f51219589d53ce2b9979e4ce5d55f375e2), [d909f50](https://github.com/verl-project/verl/commit/d909f50da8f8b7d1bbebbed3905822a53ee3d40e); *chenqi49* [22a8903](https://github.com/verl-project/verl/commit/22a8903ae6e661adc19ea9f8af2b9397eb5773c9); *wjz* [4d3f30b](https://github.com/verl-project/verl/commit/4d3f30bfac4136865cde0ac3cc8c25b61ff6eb85)

    These are CI-only changes with no runtime impact.

- AI-based doc quality review workflow for Ascend tutorials, secret renames, and Chinese doc cleanups by *zery00568* [0fa7926](https://github.com/verl-project/verl/commit/0fa79261a709527bbc901e7b9f3cffaf538e6b15), [c042f05](https://github.com/verl-project/verl/commit/c042f056d466f41412451a30b88137180eba4f9e), [e691cce](https://github.com/verl-project/verl/commit/e691cce10c3b4869b8502dd304564e0154bb0d50)

    Maintainers must create the `ASCEND_LLM_API_URL` and `ASCEND_DOC_QUALITY_TOKEN` secrets for the review workflow. The doc fixes correct several example parameters.

- Use the Atlas A3 training products name in the checkpoint engine benchmark README by *likaizheng666-sketch* [37cbfba](https://github.com/verl-project/verl/commit/37cbfbaf6b0666fb46aecf53656366917947726c)

    This is a docs-only terminology change.

## Newly Submitted Issues

These are user reports and proposals. None has been confirmed as a regression unless stated otherwise.

**Training correctness and trainer bugs**

- [#8891](https://github.com/verl-project/verl/issues/8891) (open): The reporter says the V1 trainer's `_compute_advantage()` always requests `ref_log_prob`. As a result, any configuration without a reference policy (the default config, all on-policy **distillation** examples, and plain **GRPO**/**PPO** with KL off) would crash on step 1 with `Fields ['ref_log_prob'] are not ready`. The reporter suggests making the field conditional. The workaround (`use_kl_loss=True`) changes the training objective.
- [#8976](https://github.com/verl-project/verl/issues/8976) (open): The reporter says that with `colocate_async`, **Megatron** with offload and **vLLM** 0.24 on v0.9.1, weight export races with async optimizer/offload work. Rollout then silently keeps receiving frozen initial weights. A device synchronize at the start of `async_send_weights` reportedly fixed it.
- [#9005](https://github.com/verl-project/verl/issues/9005) (open): V1 decoupled rollout rejection sampling on **Megatron** with `token-mean` reportedly keeps a stale loss-mask denominator, which would understate the loss and gradients for kept tokens.
- [#8970](https://github.com/verl-project/verl/issues/8970) (closed): In `prime_code` **reward** scoring, an empty response could reportedly earn full reward when `fn_name` matches a function from the harness import preamble (e.g. `add`, `median`). The report was against verl 0.9.0. The issue is closed, but this does not confirm that a fix has shipped. Note that `prime_code` was removed from `main` in [4b10aba](https://github.com/verl-project/verl/commit/4b10abad366ab881636d279363ae77a01b11b51b).
- [#8914](https://github.com/verl-project/verl/issues/8914) (open): Feature request for a runtime warning when the **PPO** clip is idle (`actor/pg_clipfrac` ≈ 0) while `rollout_corr/kl` stays high under the default decoupled config with no IS/RS. The reporter cites large accuracy losses with a lagging sampler.

**Rollout, agent loop and async robustness**

- [#8920](https://github.com/verl-project/verl/issues/8920) (open): `HermesToolParser` reportedly double-encodes string tool arguments, and `ToolAgentLoop._call_tool` does not reject non-dict `tool_args`. Either one breaks tool calls in **multi-turn** **agent** rollouts.
- [#8921](https://github.com/verl-project/verl/issues/8921) (open): `ToolAgentLoop` reportedly copies the entire prompt into `response_ids` when generation returns an empty response (the `[-0:]` slice), which would corrupt training samples.
- [#8893](https://github.com/verl-project/verl/issues/8893), [#8902](https://github.com/verl-project/verl/issues/8902) (both open): Both reports say `except Exception` misses `asyncio.CancelledError`. In #8893, cancelling **SGLang** `abort_all_requests` would leave `_generation_allowed` cleared and deadlock `generate()`. In #8902, cancelling `AgentLoopWorkerTQ._run_prompt` would leave TransferQueue status stuck at `"running"`.
- [#8913](https://github.com/verl-project/verl/issues/8913) (open): The naive branch of `update_weights` reportedly lacks a `try/finally`, so an exception leaves `expandable_segments` disabled and can cause later OOMs or hung barriers.
- [#8903](https://github.com/verl-project/verl/issues/8903) (open): `prime_delta_snapshots()` and `hf_delta_export()` reportedly start non-blocking device-to-host copies without stream synchronization. The reporter saw corrupted snapshots on **CUDA** A800.

**Kernels and quantization**

- [#8990](https://github.com/verl-project/verl/issues/8990) (open, labeled bug): The NVFP4 QAT Triton kernels reportedly overflow int32 offsets when M·N > 2³¹, causing illegal memory accesses. Large MoE **Megatron** batches could hit this.

**Evaluation**

- [#8932](https://github.com/verl-project/verl/issues/8932) (open): The offline evaluator reportedly can't load a custom **reward** function with the shipped `evaluation.yaml` because the config layouts don't match (`Missing key reward`).

**RFCs and design questions**

- [#8919](https://github.com/verl-project/verl/issues/8919) (open): RFC for `sharded_pull`. Trainers would publish versioned device-to-host weight snapshots, and rollout workers would pull them over one-sided RDMA (NIXL/HIXL) through a hardware-neutral P2P layer. The plan replaces `sharded_nixl` with `sharded_p2p` across 8 staged PRs.
- [#8999](https://github.com/verl-project/verl/issues/8999) (open): RFC for an optional `mooncake_sparse_reshard` **checkpoint** backend that does sparse, layout-agnostic weight resharding from **FSDP** to **vLLM**.
- [#8945](https://github.com/verl-project/verl/issues/8945) (open): Maintainer RFC to drop the BSHD and non-fused-kernel code paths, following this week's switch to fused kernels by default.
- [#9010](https://github.com/verl-project/verl/issues/9010) (open): Asks why teacher colocate mode was removed from on-policy **distillation**. The reporter's standalone teacher sits idle about 90% of each step, and they offer to add an opt-in colocate mode.

## Stats
- **Total Commits**: 37
- **Analyzed Commits**: 37
- **Active Contributors**: 21
- **Files Changed**: 996 (sum of per-commit file counts; the package reorganization in 4b10aba alone touched 602)
- **Training-Specific Commits**: 13 (35.1% of total)
- **New Issues**: 17 (16 open, 1 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
