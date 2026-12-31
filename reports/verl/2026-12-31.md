# verl Weekly Digest - 2026-12-31

## Summary
This week was mostly about **rollout** weight sync and correctness. `sharded_p2p` now runs directly inside **vLLM** workers and quantizes rollout weights shard by shard. Separate fixes landed for a reference-**KL** bug under Score Centering, stale fused GLM weights in **Megatron** delta export, and `full_determinism` seeding for both **SGLang** and V1 sync rollout. The update also adds default-on **AMD** gfx950 Gluon fused cross-entropy kernels. Users filed 27 new issues, almost all bug reports that maintainers have not yet confirmed. Several describe training-correctness problems (NaN gradients in OPO with zero-mask rows, a negative adaptive **KL** coefficient, off-by-one `critic_warmup`) and V1 hangs or wrong routing in **agent** loops.

Source: [verl-project/verl](https://github.com/verl-project/verl), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-24T23:05:04Z through 2026-12-31T23:05:04Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

- **Sharded P2P weight-sync rework for vLLM** (related series): `ShardedP2PCheckpointEngine` now runs directly inside vLLM workers, dropping `CheckpointEngineWorker` and `ServerAdapter`. Related changes add `RolloutPoolTargets` workerless native sync and a shared `BaseRolloutHttpServer`, and remove the sync-retry machinery. By *Jianjun Zhong* [1d6b2e1](https://github.com/verl-project/verl/commit/1d6b2e14d244df007ef1820aa8937ba7efea0943), [3cdcb2e](https://github.com/verl-project/verl/commit/3cdcb2e40651f37034a983d16bf958845811e3bb), [8cbf2fe](https://github.com/verl-project/verl/commit/8cbf2fe24c5eaf359170a88ca4c6ef715411b9d3), [28db72a](https://github.com/verl-project/verl/commit/28db72ac30527015500e9e2d723fae4e07295d82)

    `sharded_p2p` now runs inside the vLLM `WorkerProc`s in colocated and standalone modes. The PR reports about 1.8–3.3× faster sync than `naive` IPC and lower steady-state HBM, validated on vLLM 0.34.0. `ephemeral_buffers=True` is now the default. Standalone replicas that use native backends (`vllm_ipc`, `vllm_nccl`, `vllm_sparse_nccl`, …) no longer spawn idle actors. **Before upgrading:** a failed weight sync now ends the step or job and is no longer retried, because the #8395 retry logic was reverted. Custom rollout server subclasses must implement the new abstract methods. vLLM/SGLang now raise `RuntimeError` on failed prefix-cache or `flush_cache` resets. The diff contains no ROCm-specific changes.

- Unify `get_per_tensor_param_shard` across **FSDP**2/VeOmni/**Megatron** and add sharded block quantization to sharded P2P weight sync by *Joel (ByteDance)* [be6529b](https://github.com/verl-project/verl/commit/be6529b29c719143df920c3779a75481583677f1)

    Trainers now export unquantized HF-named local shards, and rollout quantization (MXFP8/MXFP4, `FP8_BLOCK`, native `fp8`, DeepSeek-V4 mixed) is applied before transfer without a BF16 `all_gather`. The PR reports about 1.94–3.76× less wire payload and staging HBM. **Breaking:** Megatron's `get_per_tensor_param_hf_shard` is replaced by `mcore_unified_hf_shard_export`. Unaligned `1×32` shards raise `ValueError`, and NVFP4 `global_scale` raises `NotImplementedError`. The change also updates `pyproject.toml` and `uv.lock`.

- Fix actor reference **KL** loss to use unshifted log-probs when Score Centering is enabled by *ChangJX521* [20c7fb1](https://github.com/verl-project/verl/commit/20c7fb1f870baa0aa6ad95bd427af27622519f8c)

    This is a training-correctness fix. With bypass Score Centering and `use_kl_loss=true`, identical policies used to produce a nonzero K3 penalty and gradient. `kl_penalty` now uses full-vocabulary log-probs. KL loss values and gradients will change after upgrading for runs that combine these options.

- Fix silent stale fused GLM weights in **Megatron** delta export by adding fused-group support by *1aity* [10ad34e](https://github.com/verl-project/verl/commit/10ad34e263a8c442388cd9bef0ff369e817e2873)

    Before this fix, fused `kv_b_proj`/`q_b_proj` weights could silently stay stale on the **rollout** side until a full sync. Fused members are now probed together, and snapshots update only after a successful conversion. The fix depends on the companion MindSpeed-Bridge `fused_export_spec` metadata. It was validated on CPU only, against older Bridge/Core versions than the ones pinned on main.

- **Determinism fixes for rollout seeding**: `full_determinism` is now wired to SGLang deterministic inference with per-request seeds, and V1 sync rollout request IDs, seeds and batch order are now reproducible. By *Zhibo Zhang (University of Toronto)* [9741c71](https://github.com/verl-project/verl/commit/9741c711a944db1793bb4953e3bc4e1a6ae492e6) and *Huazhong* [414dbe4](https://github.com/verl-project/verl/commit/414dbe46c2368fe39a4a17266e327047e10067bd)

    These commits fix **GRPO** groups that decoded identical samples because of a shared default seed, which gave zero within-group **advantage**. They also fix duplicate `det-0` request IDs that sent every request to one replica. Seeds are now BLAKE2b-derived from `rollout.seed` and the request ID, trajectories keep dispatch order, and deterministic **DAPO** no longer overlaps refill rounds, so it may be slower. In SGLang deterministic mode the radix cache is disabled with `flashinfer`. V1 async training paths still fall back to shared `det-{priority}` IDs.

- Add Gluon fused linear cross entropy kernels for **AMD** gfx950, auto-dispatched from the `triton` backend, plus a Triton 3.9 compatibility follow-up. By *jie-zhang-3 (AMD)* [ee31ac3](https://github.com/verl-project/verl/commit/ee31ac33e3e7f7bc1b06eb4b79fee7d1342ca591) and *xiaohong* [95bf1ca](https://github.com/verl-project/verl/commit/95bf1ca38de7806a27c69efdf74e35532e8d7347)

    **ROCm impact:** on gfx950 (MI350X/MI355X) with bf16 and `reduction="none"`, `impl_backend="triton"` now dispatches to Gluon **by default**. This differs from the PR description, which says the backend is opt-in. The PR reports 3.96–4.78× faster than TileLang, with about 0.5 GiB more peak memory per rank. Set `VERL_LCE_TRITON_ROCM_GLUON=0` to opt out. gfx942 is unchanged, and CI does not exercise the new path. The follow-up fixes an `AttributeError` on Triton 3.9. On Triton 3.8/3.9 the forward pass is about 15% slower than on 3.7.

- Decouple prefix-cache salting from `external_kv_cache_invalidation` and add session-carried salt via `rollout.prefix_cache_salt` by *ninggu (Google)* [5ce1855](https://github.com/verl-project/verl/commit/5ce18558edf344140dc046934cca7701e1358741)

    The new `rollout.prefix_cache_salt` config is off by default. With `carried_max_age > 0`, **multi-turn** sessions can reuse their own KV across keep-mode weight syncs. The PR reports about 90–94% cross-sync prefix hits. This requires vLLM, `full_determinism=False` and `external_kv_cache_invalidation='reset'`, and PD disaggregation is rejected when salting is enabled. The generated trainer YAMLs are updated.

- Support externally provisioned CUDA Mooncake Store for the **vLLM** rollout KV cache pool by *FZY* [0cdfe25](https://github.com/verl-project/verl/commit/0cdfe250d1318722924b2d517f823770f4296776)

    This adds an opt-in external Mooncake Store with Store-JSON validation and a new optional `mooncake` extra (`mooncake-transfer-engine-cuda13==0.3.14`, `uv.lock` updated). It also fixes a trainer correctness issue: validation now keeps the current weight version when it wakes the rollout, so the cache salt stays tied to the right policy version. It targets CUDA 13 and has no ROCm impact.

- Register `delta_sharded` **checkpoint** engine by platform so non-NPU hosts keep the NCCL engine by *Relax* [a6a02b9](https://github.com/verl-project/verl/commit/a6a02b9fd8de2f979c54f261a84602fbd0bda6bc)

    This fixes a regression from #8718: on CUDA/CPU hosts, `delta_sharded` resolved to the HCCL engine and failed with `AttributeError: module 'torch' has no attribute 'npu'`. Non-NPU hosts, including ROCm, now get the NCCL engine. There are no config changes.

- Add VeOmni to vLLM-Ascend weight sync and R3 alignment for DeepSeek-V4.1 on Ascend NPUs by *Joel (ByteDance)* [99b2a54](https://github.com/verl-project/verl/commit/99b2a54768968cf27cd20c9645dc9f248a860070)

    This adds end-to-end weight sync, R3 router-replay log-prob alignment and multimodal **RLOO** training for DeepSeek-V4.1-Flash. It also fixes MXFP8/MXFP4 layerwise reload and adds streaming host-offloaded Engram weights. It is Ascend-specific.

- Support MiniMax M3 VL **GRPO** with VeOmni training and vLLM Ascend rollout by *Ye Ping* [19a5a9a](https://github.com/verl-project/verl/commit/19a5a9af4467e1ae2eebe4b28736d2166a8cf5e0)

    This adds a full-parameter recipe for the 128-expert MiniMax M3.1-Flash (VeOmni **FSDP**/EP=32, `SwapAdamW` offload, R3) and exposes the sparse-attention selector in the engine and ref configs. Only image inputs and `naive` full weight sync are supported. It requires upstream VeOmni#1611/#1612 and about 2.2 TiB of host RAM per node.

### 🟡 Medium Priority

- Pin `emerging_optimizers==0.3.0` in the **Megatron** extra so `optim.optimizer=muon` works by *kahlun (Intel)* [5444681](https://github.com/verl-project/verl/commit/5444681aca8382dab4839aa9dfced1d44dcd6893)

    Muon on Megatron used to fail with an `ImportError`. Re-sync your environment after upgrading. The pin must move together with megatron-core, since core_v0.21.0 needs 0.5.0.

- Stream model weights after sharding in the **FSDP**-Turbo engine (DeepSeek V4) by *yyyy2000 (Huawei)* [9f76e91](https://github.com/verl-project/verl/commit/9f76e9175fe01936d3f5854953e82ba231b67536)

    The model is now built on the meta device and loads local safetensors shards after sharding. This lowers peak memory and startup time and is on by default. To opt out, the code checks `VERL_FSDP_TURBO_STREAMING_LOAD=0`, but the commit message names `VERL_DSV4_STREAMING_LOAD`, so check which one your version uses.

- Report vLLM speculative decoding metrics (`rollout/spec_accept_rate`, `rollout/spec_accept_length`) in Trainer V1 by *ZiyiXu06 (NUS)* [566cf72](https://github.com/verl-project/verl/commit/566cf7203542268dc84f4fd1c47cba2da52cca27)

    Collection now follows `rollout.mtp` and sums counters across resumed **async** segments. It needs a vLLM version that exposes per-request counters. On older versions, verl logs a warning and skips the metrics.

- Use Ascend `npu_ipc` for colocated **vLLM** weight sync on NPU in the **checkpoint** engine by *lxb007981* [5c8ecdd](https://github.com/verl-project/verl/commit/5c8ecdd4dfaed0270d9d4783c2dc1c58473f8e3c)

    On Ascend NPU, `vllm_ipc` now resolves to `npu_ipc`, which requires `vllm_ascend` with `npu_ipc_engine`. CUDA behavior is unchanged.

- Route same-physical-NPU HIXL transfers through cached torch_npu IPC (Ascend) by *wanhaozhang* [226c697](https://github.com/verl-project/verl/commit/226c69779a8a661f40eb4b95e79279fd4fe0a893)

    This fixes loopback stalls that ended in `TimeoutError` on Ascend 950DT/CANN 9.3.0. The fast path is on by default; set `VERL_P2P_HIXL_SAME_NPU_IPC=0` to opt out. It was tested only on CANN 9.2.1/9.3.0.

- Cache NPU IPC support check per `PlatformNPU` instance to avoid repeated `npu-smi` launches by *Annarine* [1336955](https://github.com/verl-project/verl/commit/1336955255acc2ad6658797415dfe0ec6dd0cecf)

    The PR reports per-update weight sync on Ascend that is about 12–42% faster at the median.

- Update CANN/Ascend NPU docker images and fix FSDP/VeOmni Ascend CI tests by *renjunying2 (Huawei)* [2487852](https://github.com/verl-project/verl/commit/24878524337fba57a33dbe4cbc7716a89b9b117d)

    This bumps the CANN 9.3.0 images to align with vLLM-Ascend v0.34.0 and fixes duplicate ownership of tied embedding/`lm_head` weights in FSDP-Turbo wrapping under PyTorch 2.13.

- Stop publishing SGLang 1.0.0 image for Ascend A2 since it can't run on that hardware by *fangweii1* [d923393](https://github.com/verl-project/verl/commit/d92339322cda0a3aa4ee677287a7a69d362f7e11)

    A2 users of `latest-sglang-910b-ubuntu` must switch to `latest-vllm-910b-ubuntu` or pin the older v0.9.1 SGLang image.

- Publish dated nightly Ascend images (30-day retention) for vLLM and SGLang on A2/A3/A5 by *lxb007981* [4ef3da3](https://github.com/verl-project/verl/commit/4ef3da34bd9307eb1a4bf59e010050aaf83fd1f0)

    New `nightly-YYYYMMDD-<variant>` tags on `quay.io/ascend/verl` let Ascend users pin a dated image for reproducibility.

- Align vLLM-Ascend 0.34.0 requirements install with the Huawei Cloud nightly index in the NPU installer and Ascend 950 guide by *Yixiang Zhang (Huawei)* [0e2a5c6](https://github.com/verl-project/verl/commit/0e2a5c6f524374ee7973d34d5ffa45d3a754aab6)

    This is an installation-only change. The author did not verify it end to end on Ascend hardware.

### 🟢 Low Priority

- Make five **Megatron** unit tests device-agnostic by replacing hardcoded cuda/nccl with verl device helpers by *kahlun (Intel)* [ca97e4d](https://github.com/verl-project/verl/commit/ca97e4d638bbf8623f4d0dc7fa1a7c2099d2d55f)

    Test-only change. The tests can now run on non-CUDA accelerators such as Intel XPU.

- Isolate the Mooncake missing-address test from host device detection by *RichterWang* [628b303](https://github.com/verl-project/verl/commit/628b303e12a46f1f921fbf1303310ae35928fbee)

    Test-only fix for a CPU CI failure. No runtime changes.

- Work around MindSpeed-Bridge GLM-5.2 TND RoPE bug in Ascend nightly CI by *lxb007981* [8967015](https://github.com/verl-project/verl/commit/8967015876050a593a939c462c8c4eedb373f499)

    Temporary CI patch until the image includes the upstream fix. No runtime impact.

- Upgrade Ascend NPU precision-test CI to v1.1.7 and recommend workflows for changes under tests/, scripts/ and examples/ by *lxb007981* [5b33761](https://github.com/verl-project/verl/commit/5b337616684d54adbecea4186599725c6c9ce13b)

    CI-only change; existing baselines still work.

- Add Qwen4-35B-A3B **GRPO** example using the VeOmni backend on Ascend A3 by *JeffDamon* [8fcf000](https://github.com/verl-project/verl/commit/8fcf000b375835c3e759da8135e1cad11de7f29e)

    New single-node, 16-device launch script with vLLM rollout and R3 router replay.

- Auto-translate and refresh Ascend tutorial docs, adding a CANN source-install guide by *zery00568* [21dd82a](https://github.com/verl-project/verl/commit/21dd82aba4d537e808c5baf2353fe844c471fbdc)

    Documentation only.

- Add removal TODO linking upstream vLLM issue to `patch_vllm_ascend_sched_yield` docstring by *SEEDkira* [3e5ad2c](https://github.com/verl-project/verl/commit/3e5ad2c180a480972823d96f3334ef066d336751)

    Comment-only change.

- Add AgentCore RL Toolkit to the README's "Awesome Projects Built with verl" list by *Bryan Lu* [dc79509](https://github.com/verl-project/verl/commit/dc79509744d2a51d00713e5c47bd9f1576321b32)

    README-only change.

## Newly Submitted Issues

All entries below are user reports and have not been confirmed as regressions. A closed state does not mean a fix has shipped.

**Training and RL algorithms**
- [#9518](https://github.com/verl-project/verl/issues/9518) (open): The reporter says rows with an all-zero `response_mask` (padding or rejection-sampled rows) make OPO **advantages** NaN and poison backward gradients while the forward loss stays finite. They also collapse single-survivor OPO/optimal-token-baseline advantages to about 0 and crash `GRPO_PASSK` with a `ValueError`.
- [#9588](https://github.com/verl-project/verl/issues/9588) (open): With `use_kl_in_reward=true` and the adaptive **KL** controller, the reporter shows that the coefficient can become zero or negative in one update when `n_steps ≥ 5×horizon`, which reverses the KL penalty.
- [#9571](https://github.com/verl-project/verl/issues/9571) (open): According to the reporter, `trainer.critic_warmup=N` gives only N-1 critic-only iterations because of a `<=` vs `<` check against `global_steps`, so `critic_warmup=1` has no effect. The reporter rates the impact as small.
- [#9590](https://github.com/verl-project/verl/issues/9590) (closed): In V1 PPO, a custom DataLoader field named `response_mask`, `rollout_log_probs` or `rm_scores` can overwrite the agent's values. In the reporter's example this masked tool tokens back into the policy loss.

**Rollout, agent loop and V1 trainer**
- [#9547](https://github.com/verl-project/verl/issues/9547) (open): The reporter says the V1 trainer hangs indefinitely in `sync` mode (and in some async/validation cases) when an `AgentLoopWorkerTQ` process dies, because `StreamingDataloader` never checks whether workers are alive.
- [#9648](https://github.com/verl-project/verl/issues/9648) (open): The reporter says vLLM/TRT-LLM `abort_all_requests` leaves the submission gate permanently closed after a barrier timeout, pause failure or cancellation, so later `generate()` calls deadlock or abort.
- [#9656](https://github.com/verl-project/verl/issues/9656) (open): Combining dataset files with and without `agent_name` fills the missing names with `None`. The reporter says valid prompts then fail dispatch and the V1 sampler gets skewed.
- [#9660](https://github.com/verl-project/verl/issues/9660) (open): The reporter says mixing files with and without `tools_kwargs` yields a `None` options map, so stateful tool calls fail and the error text is sent to the model as the tool result.
- [#9661](https://github.com/verl-project/verl/issues/9661) (open): According to the reporter, V1 async checkpoint recovery can drop `agent_name` for an entire retry batch when one prompt omits it, which silently routes prompts to the default agent.
- [#9534](https://github.com/verl-project/verl/issues/9534) (open): The agent-loop and reward-loop code builds reward extra-info columns from the first sample only. The reporter says this causes a `KeyError` or silent column loss when `compute_score` outputs differ between samples.
- [#9596](https://github.com/verl-project/verl/issues/9596) (closed): `hf_processor` fails to bind `get_rope_index` for dynamic `auto_map` VLMs, and `AgentLoopWorker` crashes on text-only turns when `mm_token_type_ids` is required.
- [#9652](https://github.com/verl-project/verl/issues/9652) (open): The reporter says the standalone `GlobalRequestLoadBalancer` leaks memory per request through borrowed Ray handles. This affects v0.9.1/v0.10.0 and the teacher router on main. The rollout path on main is reported unaffected.
- [#9653](https://github.com/verl-project/verl/issues/9653) (open): `simple_timer`/`marked_timer` keep every duration in codetiming's class-level registry. The reporter measures a small memory growth per request in long-lived agent-loop workers.

**Checkpoint, weight sync and model export**
- [#9637](https://github.com/verl-project/verl/issues/9637) (open): The reporter says `vllm_sparse_nccl` never re-seeds newly added or replaced rollout replicas in `configure_targets()`, so those replicas silently serve corrupted weights.
- [#9674](https://github.com/verl-project/verl/issues/9674) (open): According to the reporter, `LoopbackEngine.quiesce()` can miss a transfer submitted just before it runs because of a race between submit and registration.
- [#9536](https://github.com/verl-project/verl/issues/9536) (open): The reporter says `scripts/legacy_model_merger.py` writes `lora_alpha: 0` into exported LoRA adapters, which silently turns them into no-ops.
- [#9539](https://github.com/verl-project/verl/issues/9539) (open): `legacy_model_merger` concatenates replicated non-DTensor buffers into tensors that are world_size times too large, and crashes on 0-d buffers. The reporter notes that the modern merger already handles this case.
- [#9531](https://github.com/verl-project/verl/issues/9531) (open): `scripts/veomni/moe_split.py` reads only `num_experts` and crashes on DeepSeek checkpoints, which use `n_routed_experts`.
- [#9668](https://github.com/verl-project/verl/issues/9668) (open): An RFC that proposes unifying low-precision weight export on compressed-tensors with shared `recipe_fn`/`quantize_2d` primitives across verl and VeOmni.

**Engines, distributed execution and models**
- [#9709](https://github.com/verl-project/verl/issues/9709) (open): The reporter says FSDP2 `forward_prefetch` follows `named_modules()` order on VLMs. This leaks the unconsumed all-gather buffers for `embed_tokens` and `layers[0]`, measured at about +1.2 GB peak on a Qwen3.5 configuration.
- [#9638](https://github.com/verl-project/verl/issues/9638) (open): The reporter says `VeOmniEngine` slices `input_ids` under Context Parallel for non-VLM models and double-slices `VL_TYPE2INDEX` models under Ulysses SP, which causes shape mismatches.
- [#9723](https://github.com/verl-project/verl/issues/9723) (open): The VeOmni engine cannot start on a single GPU because neither `init_device=meta` nor `init_device=cuda` passes VeOmni's checks.
- [#9532](https://github.com/verl-project/verl/issues/9532) (open): The reporter says `RayResourcePool.get_placement_groups` returns placement groups that are not sorted by node on its first call. This can break the stable rank-to-node mapping for split or merged pools on multi-node clusters.
- [#9578](https://github.com/verl-project/verl/issues/9578) (open): With SGLang and `linear: null, moe: MXFP8`, the reporter says the trainer sends BF16 dense layers while SGLang builds them as MXFP8, and the weights load silently without scales. The reporter gives a workaround through `ignore`.
- [#9639](https://github.com/verl-project/verl/issues/9639) (open): `deepseek_v41._extract_image_payload()` drops bound images on `image_url` blocks during multi-turn `merge_context_tokens()`. The reporter says this leaves image tokens unexpanded or raises errors.
- [#9684](https://github.com/verl-project/verl/issues/9684) (open): A tracking issue for numerical alignment of log-probs between SGLang rollout and the Megatron actor on MoE models.

**Installation and dependencies**
- [#9697](https://github.com/verl-project/verl/issues/9697) (closed): Megatron `optim.optimizer=muon` fails in the locked environment because `emerging_optimizers` is missing from `uv.lock`, and its latest release is incompatible with megatron-core 0.19.2. Commit [5444681](https://github.com/verl-project/verl/commit/5444681aca8382dab4839aa9dfced1d44dcd6893), merged this week, adds the `emerging_optimizers==0.3.0` pin.

## Stats
- **Total Commits**: 34
- **Analyzed Commits**: 34
- **Active Contributors**: 26
- **Files Changed**: 228 (summed across commits)
- **Training-Specific Commits**: 13 (38.2% of total)
- **New Issues**: 27 (24 open, 3 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
