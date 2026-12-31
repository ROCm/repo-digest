# NeMo-RL Weekly Digest - 2026-12-31

## Summary
The main change this week is full-batch vision-language **GRPO** on **AutoModel** under **SingleController**. It comes with a config migration: `grpo.deduplicate_multimodal_data` must now be `false`. Separately, **Megatron** async checkpointing now releases CUDA IPC caches before GPU **offload**/**refit**, and the Mooncake **dependency** moved to 0.3.14, so Docker images need a rebuild. Among new issues, users reported that `attn_implementation=te` with context parallelism > 1 silently produces wrong loss on v0.7.0 (#5941) and that **MXFP8** generation/training log-probs don't match on Rubin (#5955). Neither is confirmed by maintainers yet.

Source: [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-24T23:07:07Z through 2026-12-31T23:07:07Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

- Support full-batch vision-language **GRPO** with **AutoModel** under **SingleController** by *Yuekai Zhang* [99247d8](https://github.com/NVIDIA-NeMo/RL/commit/99247d83286788316c6383d6f868d4f14cddf2b7)

    Adds **VLM** GRPO on the AutoModel backend in SingleController mode, with new CLEVR recipes for Nemotron-3-Nano-Omni-30B-A3B (**MoE**, EP=8, vLLM TP=4, 2 nodes) and Qwen2.5-VL-3B. Supported scope is narrow: full-batch only, TP=PP=CP=1, disaggregated **async** **vLLM**, zero lookahead, no **LoRA**, no **streaming**. **Config migration:** SingleController now rejects `grpo.deduplicate_multimodal_data=true` at validation, so set it to `false`. The diff shows no **ROCm**/AMD implications.

### 🟡 Medium Priority

- Release NVRx CUDA IPC cache before Megatron GPU storage offload, and add DAPO-Math-17k Gym prep by *Rayen (NVIDIA)* [952e752](https://github.com/NVIDIA-NeMo/RL/commit/952e75271e9620e13742deafa2d5c473a55aa96e)

    Fixes **Megatron** async **checkpoint** saves with the persistent NVRx writer, which could keep CUDA IPC handles to offloaded GPU buffers. Before, the cache was released only in colocated setups. `finalize_async_save(release_cuda_cache=...)` now runs before optimizer offload, in `finish_inference`, around **refit** offloads, and in the Megatron generation refit worker. Expect less retained GPU **memory** with async checkpointing plus **offload**/refit or non-colocated setups. The commit also adds `examples/nemo_gym/prepare_dapo17k.py` and changes the **DAPO** token-capture **NeMo Gym** recipe's data and reward extraction (`format_tolerant_answer_extraction`).

- Bump Mooncake transfer engine to 0.3.14 for torch 2.14 support, with updated Docker patch script by *kajalj22 (NVIDIA)* [b0bcc3f](https://github.com/NVIDIA-NeMo/RL/commit/b0bcc3fdca715b0f05fad26c8e0d615794ec63eb)

    Pins `mooncake-transfer-engine-cuda13` 0.3.14 (used by the **data plane**/**offload** path) in `pyproject.toml` and `uv.lock`. The smaller wheel bundles its own native libraries, `docker/install_mooncake.sh` now uses newer Go/etcd/x/net/x/text versions, and the compiled store module is renamed from `store.so` to `_store.*.so`. Re-lock and rebuild **Docker** images before upgrading.

- Restore native vLLM decoding for the Qwen2.5 DAPO token-capture recipe via `hf_overrides` by *Rayen (NVIDIA)* [8e5e075](https://github.com/NVIDIA-NeMo/RL/commit/8e5e07570ae1fca54fae4f5224d3643daf913bc8)

    The 1n8g windowed SingleController **DAPO** token-capture recipe now maps Qwen2.5-1.5B-Instruct onto **vLLM**'s native Qwen3 decoder (`attention_bias: true`, `qk_norm: false`). This avoids the slow Transformers fallback under `enforce_eager` and should speed up **rollout**. Only the example recipe changes. If you copy the override into your own configs, check that outputs still match Qwen2 attention.

### 🟢 Low Priority

- Keep test-script uv calls frozen in GPU test shards by honoring `UV_FROZEN` via a shared lock-flag helper by *kajalj22 (NVIDIA)* [30f81cb](https://github.com/NVIDIA-NeMo/RL/commit/30f81cb5b14400e48a7c3f517f794f2909f932f4)

    CI/test change: `--frozen` is now used when `UV_FROZEN` is set, which stops shards from re-resolving `uv.lock`. The `flow_grpo` research actor environment also uses the helper from `nemo_rl.utils.venvs`.

- Raise the GB200 qwen2.5 math GRPO nightly test time limit from 180 to 210 minutes by *kajalj22 (NVIDIA)* [0f0a548](https://github.com/NVIDIA-NeMo/RL/commit/0f0a548808b1e061a3e3ab05cf4915c9da6d2542)

    Test-only. It gives the **GRPO**/**AutoModel** nightly script a longer budget and has no runtime effect.

- Test flakiness fixes for Ray cleanup and chaos testing by *svcnemo-autobot (NVIDIA)* [2fbc4a4](https://github.com/NVIDIA-NeMo/RL/commit/2fbc4a467bb268a857c5ff39253564ab640642b9), [45490f5](https://github.com/NVIDIA-NeMo/RL/commit/45490f52f8ead1cbd3d544a97c2067abb0b52382)

    Test-only. The vLLM FP32 LM head test now waits for **Ray** shutdown before removing session logs. The GRPO SingleController chaos test (**fault tolerance**/**rollout** recovery) now retries when an actor's state changes mid-sample. Neither affects runtime.

- Add README news item announcing GLM-5.4 early-access GRPO support by *Wenwen Gao* [dcb44fa](https://github.com/NVIDIA-NeMo/RL/commit/dcb44fae442fd2c22ee5dc7703c394369905613f)

    Documentation-only. The announced GLM-5.4 GRPO support (AutoModel SingleController, BF16 **vLLM**, **router replay**) lives on the separate `glm5.4-support` branch and is **not available on `main`**.

## Newly Submitted Issues

- [#5941](https://github.com/NVIDIA-NeMo/RL/issues/5941) (open): User-reported **accuracy** bug on a v0.7.0-based stack. With `automodel_kwargs.attn_implementation: te` and `context_parallel_size > 1`, TE attention reportedly bypasses PyTorch context parallel, so each rank attends only to its local sequence shard and no error is raised. For Gemma 4 31B SFT, validation loss before step 1 rose from 2.39 (CP=1) to 6.49 (CP=4) and 9.18 (CP=8). The reporter suspects Automodel#2999 (in the v0.8.0 pin) fixes it but has not verified this on v0.8.0 or `main`. They ask for a validation guard or a known-issue note on v0.7.0. Not yet confirmed by maintainers.
- [#5955](https://github.com/NVIDIA-NeMo/RL/issues/5955) (open): The **MXFP8** zero-KL nightly (`grpo-nanov3-30BA3B-2n4g-megatron_generation-noncolocated-zero-kl-mxfp8`) fails its generation/training log-prob parity checks on Rubin (VR200) at commit 99247d8 (for example, `max(train/token_mult_prob_error)` = 67.99), while it passes on GB200. Training completes. It is not yet known whether generation or training is the side that differs.
- [#5965](https://github.com/NVIDIA-NeMo/RL/issues/5965) (open): Community report that the `js_divergence_error` diagnostic in `clipped_pg.py` can exceed ln 2 (for example, 2.645 where the exact value is 0.593), apparently because of a reversed ratio and a missing reweighting. The reporter says it affects only the logged metric, not training, and offers a fix PR.
- [#5937](https://github.com/NVIDIA-NeMo/RL/issues/5937) (open): Cleanup proposal to drop the `libetcd_wrapper.so` rebuild from `docker/install_mooncake.sh`, since the Mooncake 0.3.14 wheel already ships the pinned versions. Only the license step would remain. This is a follow-up to the Mooncake bump and does not change user behavior.

## Stats
- **Total Commits**: 9
- **Analyzed Commits**: 9
- **Active Contributors**: 5
- **Files Changed**: 53 (sum of per-commit shortstat; 52 unique files)
- **Training-Specific Commits**: 3 (33.3% of total)
- **New Issues**: 4 (4 open, 0 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
