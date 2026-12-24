# vime Weekly Digest - 2026-12-24

## Summary
This week vime added online external draft-model training (EAGLE3 and DSpark) to the RL loop. It also added sparse delta **weight sync** over NCCL/HCCL, a startup checker that verifies the first train-to-rollout weight update, and an opt-in fixed-token trace replay mode for **vLLM** **rollout** **determinism** checks. Users should rebuild their CUDA and NPU images, because the new dependencies and vLLM patches are baked in. No new issues were submitted in this window.

Source: [vllm-project/vime](https://github.com/vllm-project/vime), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-17T23:04:08Z through 2026-12-24T23:04:08Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

- Unify online external draft training (EAGLE3 and DSpark) across CUDA and Ascend in the RL loop by *HaoPang823* [f7a41bd](https://github.com/vllm-project/vime/commit/f7a41bdd46a4203337725cd21b691ed15a65afc5)

    Adds a new `vime/speculative_training` package. It is wired into `train.py`, the Megatron actor, the `update_weight` paths, `vime/ray/actor_group.py` and `vime/utils/arguments.py`. Draft models now train online alongside the target and are published to vLLM through **weight sync**. **Checkpoint** resume keeps target-owned weights and LM-head ownership. The **speculative decoding** config is now validated after the final CLI/YAML resolution. The CUDA and NPU Docker images now install `speculators==0.9.0` and `hs-connectors==0.9.0`. The vLLM DFlash/DSpark patches fix graph replay reading freed memory after layerwise weight updates, which had silently collapsed acceptance to about 1.0. `VIME_FP32_MASTER` is removed. **Rebuild images when upgrading.** The diff has no ROCm impact. Related scripts and docs are in [af8899a](https://github.com/vllm-project/vime/commit/af8899a2c4ee571f7daa7584d65d18701e1ca5d7) below.

- Add sparse delta actor weight sync over NCCL (CUDA/ROCm GPU) and HCCL (Ascend NPU) by *wangx700 (Huawei)* [19b4808](https://github.com/vllm-project/vime/commit/19b4808f379443b07c719bf8ba3b25c0b4f7b30a)

    Adds `--update-weight-transport sparse` with `--update-weight-mode delta`. The first update sends a full seed, and later updates send only the changed coordinates. The legacy `sparse_nccl`/`sparse_hccl` names are normalized to `sparse`. It requires non-colocated, unquantized rollout weights, inference PP=1, no EPLB, and a vLLM build with the sparse NCCL engine. Draft/**MTP** weights are not supported. A `weight_transfer_config` in `--vllm-config` that doesn't match the accelerator now fails at startup. **ROCm**: the docs claim GPU support, but CI covers only CUDA and Ascend.

- Verify the initial train-to-rollout weight update on CUDA and Ascend via `--check-weight-update-equal` by *Davida1999* [1a63109](https://github.com/vllm-project/vime/commit/1a63109d27d18b6fff1b15561aa709be36f102f2)

    At startup, vime compares per-rank SHA-256 digests of the vLLM weights before and after the first full Megatron→vLLM update. A mismatch or timeout fails startup. The new `--weight-checker-timeout` flag defaults to 300s. External **vLLM** engines need `VLLM_SERVER_DEV_MODE=1`, `--enable-scale-out` and a checker `--worker-cls`. The **checkpoint**-recovery/offload startup order changes: KV cache is restored only after the comparison passes. New CUDA and Ascend CI suites are included.

- Add fixed-token trace replay (`metadata.trace_replay`) to the default and streaming vLLM rollout by *YuhanBai* [4c6f183](https://github.com/vllm-project/vime/commit/4c6f1832213988e8901f4ae57a6a438450b885d2)

    The opt-in `--vllm-enable-trace-replay` flag replays recorded prompt/decode token IDs and checks the returned tokens and logprobs, for **determinism** diagnostics. It requires text-only input, no partial **rollout**, no score centering and no **speculative decoding**. A completed replay is recorded as `TRUNCATED`, so it counts toward the truncation ratio. HTTP 400 errors now include the engine's message. External engines need Model Runner V2 and `--enable-trace-replay`.

### 🟡 Medium Priority

- Enable **vLLM** PD **disaggregation** on Ascend NPU with accelerator-specific KV connectors by *pansiling* [804d70f](https://github.com/vllm-project/vime/commit/804d70ff693ad42ac1ce209fe2ad4d34ba018604)

    NPU workers now use `MooncakePullConnector` with an explicit `kv_port`, and the NPU PD router defaults to **NIXL**. GPU workers keep `MooncakeConnector`. A vllm-ascend patch fixes an engine that never reported idle, which blocked the colocated **weight sync** in `/sleep`. CUDA/GPU behavior is unchanged.

- Add Qwen3-4B external draft training scripts (CUDA and Ascend NPU) and EAGLE3/DSpark docs by *HaoPang823* [af8899a](https://github.com/vllm-project/vime/commit/af8899a2c4ee571f7daa7584d65d18701e1ca5d7)

    Adds ready-to-run **GRPO** scripts that train EAGLE3/DSpark drafts online with `--enable-external-draft-training`. The EN/ZH docs now include a table of the `--draft-ttt-length` and `--draft-dspark-*` parameters. Docs and scripts only; there is no runtime code change.

### 🟢 Low Priority

- Refresh CUDA requirements and Python patches in CI before GPU tests by *meihanc* [13f8c1a](https://github.com/vllm-project/vime/commit/13f8c1a90919b7b8140b29de1e5dcf0c68153f09)

    GPU test steps now install changed requirements and replay changed **vLLM**/**Megatron** patches on top of the baked image. The step fails if the image no longer matches and asks for a matching `VIME_CI_IMAGE`. CI-only change.

- Add governance and contributor docs (EN/ZH), plus a contributor-roster collection tool and link checks by *meihanc* [e7dfe36](https://github.com/vllm-project/vime/commit/e7dfe3606f74d267a0b95936078a9cbd4fd23069)

    Adds Governance and Contributors pages and `tools/collect_contributors.py`. `CONTRIBUTING.md` now states that `main` supports GPU and Ascend NPU, and that device-specific code belongs behind `vime/utils/accelerator/` or `vime_plugins/ascend/`. Docs only, with no runtime impact.

## Newly Submitted Issues

No issues were submitted in this window.

## Stats
- **Total Commits**: 8
- **Analyzed Commits**: 8
- **Active Contributors**: 6
- **Files Changed**: 127
- **Training-Specific Commits**: 3 (37.5% of total)
- **New Issues**: 0 (0 open, 0 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
