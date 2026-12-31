# vime Weekly Digest - 2026-12-31

## Summary
No high-priority changes landed this week. The main user-facing changes are a migration to vLLM's native `/weight_checker` for the initial **weight sync** check (external engines must drop the custom `--worker-cls` checker classes) and a reworked pure-Python PyPI wheel that moves dependencies into a `vime[deps]` extra and launches training via `python3 -m train`. A newly submitted, still-open issue (#654) proposes avoiding full FP32 **Megatron** `output_layer` logits when `--log-probs-chunk-size > 0`. The issue reports large memory savings, but nothing has been merged for it.

Source: [vllm-project/vime](https://github.com/vllm-project/vime), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-24T23:03:27Z through 2026-12-31T23:03:27Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

None

### 🟡 Medium Priority

- Use vLLM's native `/weight_checker` checksum/reset/compare for the initial weight sync check, removing custom checker workers by *Davida1999* [46fc632](https://github.com/vllm-project/vime/commit/46fc63233350d8696f0e769c0f1b2b5d3cb25cd0)

    The `--check-weight-update-equal` debug path no longer needs `CudaWeightCheckerWorker`, `AscendWeightCheckerWorker`, or worker-identity metadata. vime now checks that all **vLLM** ranks are covered and saves each engine's baseline. After the first full **weight sync**, the same engine runs the comparison natively. **Configuration migration:** external engines must drop `--worker-cls` for the checker classes and use a vLLM backend that supports the native `checksum`, `reset` and `compare` actions. They must also keep `VLLM_SERVER_DEV_MODE=1` and `--enable-scale-out` set, and keep the same workers running through the check. The diff has no ROCm/AMD-specific changes.

- Add a PyPI wheel build script and rework `setup.py` to ship a pure-Python `py3-none-any` wheel by *pansiling* [231abf6](https://github.com/vllm-project/vime/commit/231abf6db23d3471f34801110c0d28e98725e364)

    The wheel now includes `train.py`, `scripts/models/*.sh` and `tools`. It leaves out the optional `int4_qat` package, so the **INT4** kernels are not in the PyPI wheel. `install_requires` is now empty and the dependencies have moved to the `deps` extra, so use `pip install vime[deps]` to get the **CUDA** dependency set. `command_utils.py` now launches training with `python3 -m train` and finds the `tools/` scripts through `repo_base_dir`. This launch change also applies to the AMD path. There are no training or rollout logic changes.

- Declare the Apache-2.0 license in package metadata and require setuptools >= 77.0.3 by *pansiling* [a8dfad5](https://github.com/vllm-project/vime/commit/a8dfad5fda3d17cb1f960adb4610ccdb2336bf15)

    Wheels and sdists now carry the SPDX `license_expression` Apache-2.0. The minimum setuptools version for builds rises from 49.4.0 to 77.0.3. Build environments and CI images with an older setuptools must upgrade before building from source. There is no runtime or **ROCm** impact.

- Add a `--rollout-ignore-eos` flag that ignores EOS during vLLM rollout for performance testing by *aoshen02 (Inferact)* [e8ed463](https://github.com/vllm-project/vime/commit/e8ed463118d54ce163f67f0ad8a5017b81c43356)

    This opt-in flag (default False) is passed to the vLLM sampling params as `ignore_eos`, so **rollout** responses run to `--rollout-max-response-len` for **performance** benchmarking. Default behavior is unchanged. Do not enable it in real training runs, because it distorts rewards and log-probabilities.

### 🟢 Low Priority

- Document vime v0.4.0 GPU and NPU image tags in the English and Chinese guides by *pansiling* [10f6be9](https://github.com/vllm-project/vime/commit/10f6be9d5d4a6080b5e25714114f176427d804ec)

    This is a docs-only change. The quick start now lists the pinned `vllm/vime:v0.4.0` image separately from `vllm/vime:latest` and pairs each with a matching `VIME_REF` (`v0.4.0` or `main`). The NPU tutorial lists the Ascend Atlas A2/A3/A5 tags (`v0.4.0-a*` and `main-a*`). For a reproducible setup, pin both the image and the source revision.

## Newly Submitted Issues

- [#654](https://github.com/vllm-project/vime/issues/654) (open): Feature request about **Megatron** training memory. The reporter says `--log-probs-chunk-size` only chunks the cross-entropy/softmax step *after* the last-stage `output_layer` has already built full `[1, T, V_local]` FP32 logits for the whole packed microbatch. That costs a lot of memory in long-context and multi-turn agentic RL, where only a small response span contributes to the loss. The issue cites about 37 GiB of transient memory for a 128K recipe on H20. It proposes a scoped LM-head deferral that computes only the response rows and runs a chunked vocab-parallel log-prob/entropy pass. The fallback would keep full logits when MTP, DSpark, **FP8**, score centering, or a critic head is enabled. The issue claims a 39x memory reduction and a 14x forward+backward speedup. These figures are the reporter's and have not been verified. Nothing has been merged for this yet.

## Stats
- **Total Commits**: 5
- **Analyzed Commits**: 5
- **Active Contributors**: 3
- **Files Changed**: 31
- **Training-Specific Commits**: 0 (0% of total)
- **New Issues**: 1 (1 open, 0 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
