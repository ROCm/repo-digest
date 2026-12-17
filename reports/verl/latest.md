# verl Weekly Digest - 2026-12-17

## Summary
This week brought a large **vLLM** 0.35.0 / Transformers 5.24.1 dependency upgrade, an opt-in TRIAGE policy loss for training–inference mismatch, and several training-correctness fixes: sync **DAPO** group filtering, VeOmni R3 router replay, and Megatron THD padding budgeting. Weight sync also got a lot of work, with Megatron/VeOmni `sharded_nixl` fixes, NCCL/IPC race fixes and a new hardware-neutral RDMA `P2PEngine`. Among the 21 newly submitted issues, users reported possible problems that have not been confirmed. These include reward parsers (gsm8k/math_dapo) that may score answers wrongly, train/rollout mismatches in quantized and multimodal weight sync, and two large RFCs on agentic RL and elastic scheduling.

Source: [verl-project/verl](https://github.com/verl-project/verl), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-10T23:06:11Z through 2026-12-17T23:06:11Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

- Upgrade **vLLM** to 0.35.0, Transformers to 5.24.1 and pin VeOmni 0.1.15 for Qwen4 by *FZY* [4a5e9cf](https://github.com/verl-project/verl/commit/4a5e9cfe293ccba3d9e80c1e55529feeb9c35615)

    **Upgrade note:** the CUDA vLLM extra moves to 0.35.0 on torch 2.14.0. Transformers is pinned to 5.24.1 in every uv backend, and the supported window widens to `<5.25` (5.6.0 stays excluded). Reinstall from the lock with the same extras on the driver and on every Ray worker. The VeOmni MoE kernel now defaults to the platform-compatible one, while the legacy `fused` alias selects SM90-only Quack. The generated VeOmni configs also changed. The `disable_cascade_attn` workaround is no longer supported by vLLM 0.35.0 and must not be passed. **GRPO** smoke runs passed on A100 (Qwen3.5-35B-A3B), but Qwen4 itself was not tested. There was no **ROCm** validation.

- Add opt-in TRIAGE policy loss for training–inference mismatch (low-precision rollouts) by *Zhang Shuai (NVIDIA)* [fa48fb0](https://github.com/verl-project/verl/commit/fa48fb0949b1230a4ef1d15ffcf57688e8c94413)

    To enable it, set `actor.policy_loss.loss_mode=triage` with `rollout.calculate_log_probs=True`. Its Gate part down-weights high-mismatch, negative-**advantage** segments, and its Repair part adds an auxiliary loss on positive-advantage segments. The default loss is unchanged. The policy-loss registry can now request extra tensors and prepare shared inputs before the batch is split. The author reports late-training **KL** roughly halved on Qwen3-30B-A3B NVFP4 rollouts (Megatron + **vLLM**). The GPU training run was not repeated for the final revision.

- Filter zero-variance and singleton partial-failure groups in V1 sync **DAPO** by *Hao Guo* [baa194d](https://github.com/verl-project/verl/commit/baa194d9b2493cf2378be3d2e6da63c72144a00a)

    This is a training-correctness fix for `trainer.v1.trainer_mode=sync` with `filter_groups.enable=True`. Groups with failed rollout sessions could bypass filtering, and single-trajectory groups produced uncentered advantages. These groups are now evicted and refilled. The zero-std check also avoids float64 rounding drift. Expect different batch composition and more refills when rollouts fail.

- Fix VeOmni R3 router replay to index by absolute decoder layer for mixed dense and MoE models by *Ye Ping* [d684aef](https://github.com/verl-project/verl/commit/d684aef9fa9787a66d62a6b175692d41dac1fa93)

    This is a correctness fix. Before it, later MoE layers replayed the wrong experts on decoders that mix dense and MoE layers. R3 now maps each router to its decoder index, and it fails loudly on layouts that don't match, such as a missing `get_decoder`, shared routers or a wrong slot count. Users with mixed dense/MoE models and R3 enabled should upgrade.

- Budget THD padding in **Megatron** dynamic batching and reserve Liger capacity for head-only selection by *Yiming Yue* [2945494](https://github.com/verl-project/verl/commit/2945494a749410c3da61757c48f692122329b449)

    Static-CP dynamic batching with `use_remove_padding=True` now counts TP/CP/low-precision padding against `max_token_len_per_gpu`. This can split batches into more micro-batches and change throughput and memory use. Samples that cannot fit now raise `ValueError` instead of exceeding Liger capacity. End-to-end GPU training was not rerun.

- Pass fused, lr_warmup_steps and state_offload to the VeOmni optimizer by *kahlun (Intel)* [ac82ed0](https://github.com/verl-project/verl/commit/ac82ed0e8b7ec411e99510bea1c3d752ca50467f)

    VeOmni AdamW now defaults to `fused=True`. On 2x A100 the optimizer step went from 33.0 to 17.2 ms and in-step peak memory from 9.57 to 7.66 GiB. To get the old behavior back, set `+optim.override_optimizer_config.fused=false`. **Behavior change:** `optim.lr_warmup_steps` was previously ignored and now takes precedence over the ratio. New `optim.state_offload=cpu` cuts forward/backward peak memory, but it slows the optimizer step to about 519 ms.

- Fix **Megatron** `delta_export` and `sharded_nixl` weight sync for grouped-export MoE and ETP>1 by *Jianjun Zhong* [b793eff](https://github.com/verl-project/verl/commit/b793eff634da1765fffa71f9232231e20bdb88b7)

    This fixes three problems: ETP>1 expert shards were dropped, grouped 3D MoE models (Qwen3.5-35B-A3B, Qwen3-VL-MoE, Gemma4) crashed on duplicate names, and ETP=2 syncs timed out. Weights were bit-exact on H20. `delta_sharded` now uses wide 4/8-byte positions for very large tensors. When wide positions are used, deploy matching sender and SGLang loader versions.

- Support multi-dim VeOmni `ep_fsdp` shards in sharded_nixl and aggregate **vLLM** DP `collective_rpc` results by *Jianjun Zhong* [afc613a](https://github.com/verl-project/verl/commit/afc613a82604cf9e4908679daf2d570a378d7b9a)

    The `NotImplementedError` crash with `ep_fsdp > 1` is gone. With vLLM `DP > 1`, results are now gathered from all DP engines, which cut redundant sync payloads by 2.74–3.21× on H20. No config migration is needed.

- Add hardware-neutral one-sided RDMA P2P capability (`P2PEngine`) with NIXL, HIXL and loopback backends by *Jianjun Zhong* [bb7ae42](https://github.com/verl-project/verl/commit/bb7ae42ac4a935d43973ac60b1470db97e08dc49)

    This adds a new transport layer (`verl/plugin/platform/p2p`) for the upcoming `sharded_p2p`/`sharded_pull` weight-sync paths (RFC #8919). It is not wired into training yet, so existing setups are unaffected. NIXL is the default on CUDA and **ROCm** (inherited by `PlatformROCm`), and HIXL is the default on Ascend. ROCm was not tested.

- Fix multimodal **agent loop** postprocessing that dropped Qwen vision placeholders and mishandled Qwen3-VL videos by *FZY* [7335a57](https://github.com/verl-project/verl/commit/7335a578f86f561e46afd9231666cd785ef668d7)

    Decoding no longer strips `<|image_pad|>`/`<|video_pad|>`, which fixes the `ValueError` that broke the vLLM/SGLang agent-loop tests and Qwen3.5 **FSDP** GEO3K training. Qwen3-VL now handles multiple, mixed and variable-length videos. Full GPU end-to-end CI reruns were still pending.

### 🟡 Medium Priority

- **Weight-sync race and ordering fixes** by *ℍ𝕠𝕝𝕝𝕠𝕨 𝕄𝕒𝕟 (openSUSE)* [4137d06](https://github.com/verl-project/verl/commit/4137d066cf8f6e0a22470d3bb623c84779c4d107), [6dad54a](https://github.com/verl-project/verl/commit/6dad54a64ce0177fe7a6719264591a8a6f2c8550)

    The **vLLM** `_direct_send_large_weight` path now synchronizes the device before the **CUDA** IPC handoff, so receivers can no longer read incomplete large weights. Pipelined `NCCLCheckpointEngine.send_weights()` now waits for the previous broadcast to finish before reusing a buffer, which closes a possible source of weight corruption. Neither fix needs config changes.

- **Fully async rollout version tracking** by *ℍ𝕠𝕝𝕝𝕠𝕨 𝕄𝕒𝕟 (openSUSE)* [540a911](https://github.com/verl-project/verl/commit/540a911f90f3060a34ac911a1f1e44b4b95a5bc8) and *Shtskysmile* [15c8136](https://github.com/verl-project/verl/commit/15c8136ffde176aa19194290fc68d7cb16ce0ece)

    `min/max_global_steps` in `FullyAsyncLLMServerClient` are now monotonic and update only on attempts that produced tokens, with no `None` bounds. **Behavior change:** aborted requests are always retried, and the legacy `async_training.partial_rollout=false` option no longer has any effect in V1 async training. Previously it could return truncated responses to reward computation.

- Request only the final vLLM output for single-completion (`n == 1`) rollout requests by *hxw12219* [1cab2d2](https://github.com/verl-project/verl/commit/1cab2d2f5fa580dfa1c791017a39f441ab693987)

    `output_kind` now defaults to `FINAL_ONLY` when `n == 1`. The PR reports about 16% faster **rollout** and 8.9% faster steps (Qwen3-0.6B, B300), and agent loops benefit too. Custom code that consumes intermediate outputs should set `output_kind` explicitly.

- Start standalone rollout replicas in parallel with trainer init in the separate-async PPO trainer by *wenjung2007* [ed5c926](https://github.com/verl-project/verl/commit/ed5c92658fe1b815b7146edbcebf6eb09319cba9)

    This is on by default through the new `trainer.v1.separate_async.parallel_rollout_init`; set it to `false` to restore serial startup. It saved about 1–1.5 minutes on a warm TPU cluster, with an estimated ~12 minutes on cold 128-chip runs. Behavior is unchanged when `enable_switch=True`.

- Support Liger per-token selected log probabilities in the fused output head, and bump the Liger pin to 0.8.6 by *Yiming Yue* [73b8661](https://github.com/verl-project/verl/commit/73b8661a77711ab3b125dd40c0fb9dd413dcac18)

    The `liger` backend now accepts `topk_labels` for **distillation** and score centering, on **FSDP**/VeOmni only. **Upgrade note:** Liger is pinned to 0.8.6, and the native TP wheel needs the `cu12` extra. Tested on B300 only.

- Add `algorithm.adv_extra_fields` so V1 custom **advantage** estimators can read extra TransferQueue fields by *Chun-Mao (Michael) Lai* [7fadbd4](https://github.com/verl-project/verl/commit/7fadbd4a056bf4157e6603791c0c1d96f3274bd4)

    The option defaults to `[]`, so existing runs are unchanged. Custom estimators can now receive reward components and other metadata via `batch`/`non_tensor_batch`.

- Fix **FSDP**2 activation offload failing on first backward with untied fused LM heads by *yanghao22* [5f1f5ad](https://github.com/verl-project/verl/commit/5f1f5ad84596ed74292befc56e71327f487e18f6)

    Activation offload can now stay enabled together with fused untied heads. Gradients matched a no-offload run on 2 GPUs (Qwen2, Triton backend).

- Keep Mixtral-style `block_sparse_moe.gate` routers in BF16 during quantized weight refit by *Dezhen Lu* [70c542a](https://github.com/verl-project/verl/commit/70c542a9002392a40add0e3f66c79f6991edfee4)

    This fixes FP8/MXFP8 quantized **rollout** refit for Mixtral, MiniMax and Kimi-Linear MoE models, where vLLM/SGLang rejected or mis-loaded the router. It was tested with CPU unit tests only.

- Move `rank_local_bake` to an engine-agnostic rollout module and extract vLLM reload lifecycle helpers by *Jianjun Zhong* [d84d0ca](https://github.com/verl-project/verl/commit/d84d0ca9c329bbb45fc5324a80aeb8b48a883f78)

    The module moved to `verl/workers/rollout/rank_local_bake.py`, so imports of the old vLLM-specific path must be updated. Runtime behavior is unchanged, and the **ROCm** MoE expert-map repair is preserved.

- Resolve physical NPU/GPU IDs via CANN ACL and NVML for P2P NIC affinity by *Jianjun Zhong* [5e62ada](https://github.com/verl-project/verl/commit/5e62ada828b7814069f7406d9abe24a0c0ff6dd9)

    Isolated workers no longer collapse onto a single RoCE NIC, which the PR measured as roughly 8–10x slower. **ROCm note:** `HIP_VISIBLE_DEVICES` parsing was removed and no AMD-specific path was added, so AMD GPUs rely on PCIe-topology matching or the `LOCAL_RANK` fallback.

- **Ascend NPU compatibility** by *XiangRun Liu* [35065c5](https://github.com/verl-project/verl/commit/35065c5b1ecb5278f967ea33c8e4a4b99ec63ea3) and *fangweii1* [5cae9ee](https://github.com/verl-project/verl/commit/5cae9ee9858b91e8d72814572ef101be3b5af112), [9cd40aa](https://github.com/verl-project/verl/commit/9cd40aac10c2412ddb31fcc1728a14d0501e83a4)

    `get_npu_versions()` now falls back to the first board listed by `npu-smi info` when its existing board probes fail. `SGLangHttpServer` now defaults to `device="npu"` and `attention_backend="ascend"` on Ascend, and the CUDA (`flashinfer`) and **ROCm** (`aiter`) defaults are preserved. A new Dockerfile and CI workflow publish **SGLang** 1.0.0 images for Ascend A5 on CANN 9.1.0. Note its `torch-npu` pin and the known `pip check` warnings.

- Add a Qwen3.5-35B-A3B TorchTitan **GRPO** TPU example and parameterize the Dockerfile libtpu/tokamax versions by *Summer Yang (Google)* [bf5312b](https://github.com/verl-project/verl/commit/bf5312ba3239d1f2c043ee3325c71d23c6ecf2e5)

    This is a 24-chip TPU v7x recipe (FP8 MoE rollout on vLLM 0.34.0, **async**, token-level **importance sampling**). It was validated on a commit from before #8855, not on current `main`. Default Docker builds are unchanged.

### 🟢 Low Priority

- **Ascend NPU CI expansion and restructuring** by *fangweii1* [d1307ca](https://github.com/verl-project/verl/commit/d1307cae3c3fb4927900def3fb610cc4fae6c4c0), [b9f383d](https://github.com/verl-project/verl/commit/b9f383dccb3e281d062162dc875d90316e5baf5c), [bab19fc](https://github.com/verl-project/verl/commit/bab19fc0b1a109ab21a47cf90e9951ecb0be97dd); *lxb007981* [91b5cae](https://github.com/verl-project/verl/commit/91b5caeb49f31fb8812c570b172879af8a19a403), [10a69d3](https://github.com/verl-project/verl/commit/10a69d3903d278dd273e195cac99808d3c156f03), [4bf8852](https://github.com/verl-project/verl/commit/4bf8852671510510cdda6cdc59534b270763b5cf), [fe698e6](https://github.com/verl-project/verl/commit/fe698e651a8bfaec518d50e34f5b548afdb44376); *wjz* [0eae19d](https://github.com/verl-project/verl/commit/0eae19d53eee1e8a7b3063656a074cdc79e40ea2)

    These are CI and test-script changes only, with no runtime impact:
    - New Qwen3.5-2B **GRPO** nightly and multimodal Geometry3K jobs.
    - **SGLang** TP=4 and multimodal **agent loop** coverage. This workflow is manually disabled for now.
    - Central routing for Ascend precision tests across 10 workflows.
    - Multinode nightly helpers moved into checked-in scripts, with a dedicated GLM5.2 workflow.
    - `pipefail` for the VeOmni nightly, so trainer crashes now fail the job.
    - Model CI split across 2-, 4- and 8-NPU runners.
    - Nightly baselines moved from A2 to A3.

    There is no **ROCm**/**AMD** impact.

- Fix license header in `test_advantage_metadata_on_cpu.py` so the license check passes by *fangweii1* [6e278ed](https://github.com/verl-project/verl/commit/6e278ed7f19cb8098dec27729f75d6ba22aab7f7)

    This restores the `check-license` pre-commit job, which had been failing since #9201. No runtime impact.

- Auto-translate Ascend tutorial docs from Chinese to English (24 files) by *zery00568* [0865fae](https://github.com/verl-project/verl/commit/0865faeccb02c84918edf9a1c7834ce2c4c983d7)

    This is documentation only. The machine-translated wording is uneven, and one contribution link still points to the old `volcengine/verl` repo.

## Newly Submitted Issues

**Reward correctness (user-reported)**
- [#9205](https://github.com/verl-project/verl/issues/9205) (open): The gsm8k scorer reportedly gives 0 to correct answers followed by a sentence-final period (`48.`) or written with thousands separators (`1,234`). In a reported **GRPO** smoke run, this turned all-correct groups into negative-**advantage** updates for correct answers. The reporter asks whether to fix the default or add an opt-in normalization.
- [#9333](https://github.com/verl-project/verl/issues/9333) (open): A red-team audit reports the opposite problem: the gsm8k and math_dapo parsers accept malformed answers. Examples include trailing units or prose after `####`, hedged multiple answers, unit stripping (`42 km`), `Answer:` labels anywhere in the text, and filler padding before a 300-character tail. The reporter proposes adversarial CPU tests and stricter parsing.

**Weight sync, checkpoint engines and quantization (user-reported)**
- [#9257](https://github.com/verl-project/verl/issues/9257) (open), [#9258](https://github.com/verl-project/verl/issues/9258) (closed, duplicate submission): With FSDP `delta_sharded` sync, packed MoE expert names (e.g. Qwen3-30B-A3B `gate_up_proj`) don't match the unfused names sent in the seed sync. The first steady delta then fails with `KeyError` (reported on Ascend 910B).
- [#9260](https://github.com/verl-project/verl/issues/9260) (open): Waits in NCCL/HCCL/delta/NIXL weight sync are unbounded, so a failure on one side reportedly hangs the other indefinitely. The reporter proposes a `stall_timeout_s` and abort propagation.
- [#9246](https://github.com/verl-project/verl/issues/9246) (open): `update_weights()` restores `expandable_segments` to `True` unconditionally, overriding an explicit `False` setting even when the sync succeeds.
- [#9309](https://github.com/verl-project/verl/issues/9309) (closed): FP8_BLOCK export on CUDA reportedly raises `ValueError` for weight shapes that are not multiples of 128 (MLA `kv_a_proj_with_mqa` in DeepSeek-V3/R1, Kimi-K2 and Moonlight; GPT-OSS), even though the docs say such layers stay BF16. The reporter calls this a possible regression since #8498.
- [#9312](https://github.com/verl-project/verl/issues/9312) (open): The Megatron QAT startup check reportedly accepts partial rollout quantization configs (`linear: null` or `moe: null`). QAT would then fake-quantize layers that the rollout keeps in BF16, a silent train/rollout mismatch.
- [#9313](https://github.com/verl-project/verl/issues/9313) (open): The compressed-tensors exporter reportedly quantizes `embed_tokens` for native and `config_file` configs, and vLLM then rejects the first weight sync.
- [#9251](https://github.com/verl-project/verl/issues/9251) (open): With FSDP, MTP rollout under the default `load_format: dummy` reportedly runs with a random draft head and no warning. Generation becomes slower than without MTP (76.8 s vs 60.8 s), while `load_format: auto` gives 46.8 s.

**Multimodal and model support (user-reported)**
- [#9310](https://github.com/verl-project/verl/issues/9310) (closed): FSDP → **SGLang** sync for Qwen2/2.5-VL reportedly sends Transformers-5 parameter names because `convert_weight_keys` became a no-op, and the SGLang scheduler crashes at the first sync. vLLM is reportedly unaffected.
- [#9311](https://github.com/verl-project/verl/issues/9311) (closed): For Qwen2.5-VL video, the trainer's M-RoPE position IDs reportedly ignore `second_per_grid_ts` in both the agent loop and the Megatron engine. This creates a silent rollout/actor log-prob gap whenever the sampled fps isn't 2.
- [#9283](https://github.com/verl-project/verl/issues/9283) (open): DeepSeek V4 Flash Vision on the Megatron actor reportedly fails to initialize at CP2, because verl injects a text-model `cp_partition_mode` that the Vision provider rejects.
- [#9278](https://github.com/verl-project/verl/issues/9278) (open): When flash-attn cross-entropy is off (e.g. `full_determinism=True`), FSDP's non-fused actor log-probs at temperature 1 reportedly stay in bf16 rather than fp32, giving a mean error of about 1.7e-3 against an fp32 reference.
- [#9252](https://github.com/verl-project/verl/issues/9252) (open): The Megatron engine reportedly ignores `model.enable_gradient_checkpointing`, so activation recompute is silently off and caused an OOM that did not happen on FSDP.
- [#9226](https://github.com/verl-project/verl/issues/9226) (open): Single-card bare-metal Ascend nodes reportedly crash at startup because `npu-smi info -t board -i 1` exits with code 215. Commit [35065c5](https://github.com/verl-project/verl/commit/35065c5b1ecb5278f967ea33c8e4a4b99ec63ea3) from this window changes the same fallback logic. It has not been verified whether that commit resolves the reported case.
- [#9321](https://github.com/verl-project/verl/issues/9321) (open): A question about whether Qwen4-35B-A3B **GRPO** with Megatron + **vLLM** (including weight sync) has been validated end to end, and which versions are recommended.

**RFCs and feature requests**
- [#9221](https://github.com/verl-project/verl/issues/9221) (open): An RFC to make agentic RL first-class. It proposes a versioned contract between verl and agent runtimes, moving uni-agent's trainer-facing gateway/framework into verl core, promoting the **agent loop** out of `experimental/`, and making the agent runtime independent of verl.
- [#9268](https://github.com/verl-project/verl/issues/9268) (open): An RFC for opt-in automatic scheduling with online FSDP2 resizing in V1 `separate_async`. In the proposer's 8-NPU prototype, it reached 40 updates about 10% faster than Step Switching.
- [#9288](https://github.com/verl-project/verl/issues/9288) (open): An RFC for opt-in per-stage memory metrics, NPU first. The proposer's baseline shows HBM swings above 35 GB within a step that the existing cumulative metrics don't capture.
- [#9328](https://github.com/verl-project/verl/issues/9328) (open): An RFC for an opt-in FSDP2 SFT path that limits how long dense embedding gradients stay in memory by training untied embeddings in row chunks.

## Stats
- **Total Commits**: 36
- **Analyzed Commits**: 36
- **Active Contributors**: 20
- **Files Changed**: 224 (sum of per-commit file changes)
- **Training-Specific Commits**: 19 (52.8% of total)
- **New Issues**: 21 (17 open, 4 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
