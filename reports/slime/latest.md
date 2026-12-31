# slime Weekly Digest - 2026-12-31

## Summary
The only merged change this week adds opt-in support for Zhenwu PPU (SAIL) hardware. It includes a Dockerfile, an **SGLang**/**Megatron** patch stack, docs and a run script, and leaves the default **CUDA** path unchanged. Eight new issues were filed, all still open. They are user reports and have not been verified as regressions. Two stand out: a reported code-execution vulnerability in the `rm_hub` math reward grader (#2759), and a separate math-reward bug that marks large comma-formatted numbers as wrong (#2748). Other reports cover INT4 quantization and Qwen3-Next/Qwen3.5 checkpoint conversion.

Source: [THUDM/slime](https://github.com/THUDM/slime), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-24T23:03:48Z through 2026-12-31T23:03:48Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

None

### 🟡 Medium Priority

- Add PPU (SAIL) platform support: new Dockerfile, patch stack, docs and run script by *Julian* [d07f0eb](https://github.com/THUDM/slime/commit/d07f0eb18a951beb0c6883d52d00d19fae854685)

    Adds `docker/Dockerfile.ppu` for Zhenwu PPU (M890P / 810E) hardware. It builds on flytiger's `sglang-for-sail` v0.5.21 fork, Megatron-LM, torch 2.13 and prebuilt PPU kernel wheels. The community **SGLang** and **Megatron** patches are applied through "patch-in-patch" fixups, plus a small `slime.patch` that adds an IPC barrier and a longer **rollout** health-probe timeout for GEMM JIT. It also adds English and Chinese tutorials and `scripts/run-qwen2.5-0.5B-ppu.sh`. This is a new opt-in hardware backend and does not change the default **CUDA** path. **ROCm** impact: none; the change targets PPU, not **AMD**.

### 🟢 Low Priority

None

## Newly Submitted Issues

**Reward functions (`slime/rollout/rm_hub`)**
- [#2759](https://github.com/THUDM/slime/issues/2759) (open): Security report (self-rated CVSS 7.0, CWE-95). The reporter says the sympy-based math grader can still execute Python taken from a model's `\boxed{}` answer, despite the earlier `parse_expr` hardening in #1587. Per the report, this affects `rm_type` `math`, `deepscaler` and `boxed_*` when the label is not an integer. If confirmed, graded completions could run code with the reward worker's privileges. The reporter demonstrated this on the grader function directly, not on a full training run. Suggested fixes are an ASCII allow-list before parsing, or moving to `latex2sympy`/`math_verify`.
- [#2748](https://github.com/THUDM/slime/issues/2748) (open): `_strip_properly_formatted_commas` fails on numbers with three or more thousands separators (e.g. `1,234,567,890`). With `--rm-type math`/`deepscaler`, correct answers of a billion or more get a reward of 0 when the label and the answer format commas differently. The reporter proposes a lookahead regex fix.

**Quantization and checkpoint conversion (`slime/backends/megatron_utils`, `tools`)**
- [#2752](https://github.com/THUDM/slime/issues/2752) (open): Signed 32-bit stride/offset arithmetic in `fake_int4_quant_cuda.cu` overflows once a flattened tensor reaches 2^31 elements or more. The reporter observed `cudaErrorIllegalAddress` in INT4 QAT kernels on large tensors. The suggested fix is to switch to `int64_t` indexing.
- [#2771](https://github.com/THUDM/slime/issues/2771) (open): Reported correctness problems in compressed-tensors INT4 quantization (`quantizer_compressed_tensors.py`, `convert_hf_to_int4_direct.py`):
  - `ignore` prefix matching does not respect module boundaries, so sibling modules are silently left unquantized.
  - All-zero groups produce NaN.
  - `pack_to_int32` lets out-of-range values carry into adjacent nibbles and crashes for `packed_dim=0`.
  - Device placement and `.weight` suffix handling are wrong.
- [#2772](https://github.com/THUDM/slime/issues/2772) (open): Megatron→HF export for Qwen3-Next and Qwen3.5 reportedly crashes on `self_attention.linear_qkv.bias`, because the split assumes non-gated query width. This would block checkpoint export for models with QKV bias in decoder and MTP layers.

**Agent harness and SGLang config**
- [#2761](https://github.com/THUDM/slime/issues/2761) (open): The **agent** **harness** (`run_agent` in `slime/agent/harness/common.py`, `exec_and_wait` in `slime/agent/sandbox.py`) inserts workdir and output paths into shell commands without quoting. Per the report, agent rollouts fail or write metadata to the wrong place when the workdir contains spaces. The suggested fix is `shlex.quote`.
- [#2788](https://github.com/THUDM/slime/issues/2788) (open): In `sglang_model_config_overrides()`, an explicit GLM5 `safe_gate` override is reportedly ignored when the checkpoint already has `gate_lower_bound`. **SGLang** would then keep the checkpoint's gate formula instead of the one the user asked for. The reverse case is also reported.

**Build and docs**
- [#2755](https://github.com/THUDM/slime/issues/2755) (open): A user asks whether `build_conda.sh` is still the recommended way to reproduce the conda/SGLang image build, or whether there is a newer documented workflow.

## Stats
- **Total Commits**: 1
- **Analyzed Commits**: 1
- **Active Contributors**: 1
- **Files Changed**: 15
- **Training-Specific Commits**: 0 (0% of total)
- **New Issues**: 8 (8 open, 0 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
