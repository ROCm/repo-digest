# miles Weekly Digest - 2026-12-03

## Summary
The **SGLang** v1.0.0 base-image bump makes breaking flag changes. AWS Trainium (Neuron) support and TPU FP8 and MoE true on-policy training on **torchtitan** also landed this week. Several training-correctness fixes went in as well: **Megatron** **LoRA** MoE gradient reduction, DeepSeek-V4.1 THD packing, an int32 overflow in the fla short-conv kernel, and **checkpoint**/resume consistency in `train_async` and for published weight versions. Users reported two new issues: a math reward hang on large boxed factorials (#5089) and a request to adopt Megatron's native FP32 parameter marker (#5106).

Source: [radixark/miles](https://github.com/radixark/miles), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-11-26T23:39:01Z through 2026-12-03T23:39:01Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

- Bump the **SGLang** base image to v1.0.0 and drop the deprecated `--sglang-enable-dp-attention` and `--sglang-dp-size` spellings by *Jiajun Li (RadixArk)* [7777156](https://github.com/radixark/miles/commit/777715600f9251e52bcfeec2afe1f0f923786a7c)

    Breaking. `--sglang-dp-size` > 1 is now rejected, so attention DP must use `--sglang-attn-dp-size`. The attention-backend names changed (`nsa` → `dsa`, `compressed` → `dsv4`). `--sglang-disable-cuda-graph` is split into separate decode and prefill flags. Launch scripts need updating and images need rebuilding. **ROCm**/**AMD** images (rocm724-mi35x, rocm10-mi35x, rocm10-mi30x) also move to the v1.0.0 SGLang base tags.

- Add **GRPO** training on AWS Trainium (trn3), using **torchtitan** with sglang-neuron rollouts, and a Neuron training platform with a one-hot vocab-parallel cross-entropy by *Zhichen Zeng (RadixArk)* [14704e3](https://github.com/radixark/miles/commit/14704e33c4a9c71183bceed5e83607fa9ddf1131), [cb92d70](https://github.com/radixark/miles/commit/cb92d708f117ed23f3b8feec9f1f2cd8e9a224d0)

    Adds `MILES_ACCELERATOR=neuron`, `docker/Dockerfile.neuron`, NKI kernels and Trainium launchers for Qwen3-4B and Qwen3-30B-A3B. Weight sync depends on a Dockerfile patch to sglang-neuron that has been proposed upstream but has not shipped there. The new cross-entropy avoids gather/scatter races on Neuron and saves one fp32 buffer per microbatch. The CUDA path is unchanged.

- Add channelwise W8A8 FP8 rollout and **torchtitan** training on TPU v7x by *HEJIAN SANG* [d3a9604](https://github.com/radixark/miles/commit/d3a96045adf3fffe944a5d1efa6559c9fbcac22d)

    Adds the beta options `--titan-fp8-recipe` (`rowwise`, `rowwise_with_gw_hp`) and `--titan-fp8-filter-fqns`. Weights are re-quantized after the BF16 ICI weight sync. The feature can't be combined with `--true-on-policy-mode` or pre-quantized checkpoints. Expect higher `train/train_rollout_kl` than with BF16.

- Add TPU true on-policy training for Qwen3 MoE and Qwen3.5-family MoE on **torchtitan** by *HEJIAN SANG* [97c9c59](https://github.com/radixark/miles/commit/97c9c5970dfba2ff3287ece293b08d700a294a75)

    Reruns SGLang's MoE routing and experts kernels so trainer log-probs match **rollout** bit for bit. New validation: `--true-on-policy-mode` now rejects routing replay and **R3** (`--use-routing-replay`, `--use-rollout-routing-replay`).

- Fix **LoRA** routed-expert adapters to reduce over their expert weight's group, and skip stub optimizers by *Nan Jiang* [6b37c32](https://github.com/radixark/miles/commit/6b37c32541e72215ff3ce8a634b3cb6e5590667b)

    Fixes a **Megatron** MoE LoRA correctness bug. Adapter gradients were not reduced over the expert-DP group when EP > 1 or ETP != TP, so ranks could diverge. Checkpoint save, optimizer reset and checksums now skip the empty dense stub optimizers.

- Native **LoRA** now draws each A matrix whole and shards it, so initialization no longer depends on the TP/EP split by *Nan Jiang* [1946a90](https://github.com/radixark/miles/commit/1946a90f0e180116cec499ebed1550789d59cdcc)

    Initialization is now deterministic, seeded by `args.backend.seed`, and also covers **MultiLoRA**/**multi-policy** slot redraws. Initial LoRA weights will differ from earlier runs with the same seed. `LoRAConfig` gains a `seed` field.

- Keep THD-packed samples separate in DeepSeek-V4.1 attention, compressor, indexer and Engram by *Xiuyu Li (UC Berkeley)* [7944911](https://github.com/radixark/miles/commit/794491185a9e2e02489555e39a1e2c80c60d4115)

    Fixes a bug where packed samples under `--qkv-format thd` leaked into each other, including under CP. Breaking constraint: indexer replay can no longer be combined with packed THD samples. Use `--micro-batch-size 1` without dynamic batch size, or use `bshd`.

- Patch the fla 0.5.2 short-conv kernels to use int64 row offsets in all CUDA Docker images by *Fuyuan Bie* [a07a5d2](https://github.com/radixark/miles/commit/a07a5d2a5698c8398832a548a93848d5d42342d3)

    Fixes out-of-bounds reads and writes once T·D ≥ 2³¹. This corrupted long-sequence GLM-5.3-Flash KDA training in **Megatron**. Rebuild images if you run long-context KDA models.

- Save rollout state before the model **checkpoint** in `train_async`, and defer or settle the prefetched next rollout around saves by *Nan Jiang* [4cb3532](https://github.com/radixark/miles/commit/4cb3532296cd9c5d93b652b26fda170277e91671)

    Improves **fault tolerance**: a failed rollout-state write no longer leaves a published checkpoint with stale data progress, and snapshots capture the prefetched rollout together with its data cursor. Fully-async and colocate paths keep their existing behavior.

- Persist the torch_native published weight version across **checkpoint** save and resume by *Yueming Yuan* [2cc614f](https://github.com/radixark/miles/commit/2cc614f45d063c60a66cbeb6bebd1a71e18c2c61)

    FSDP and **torchtitan** actors previously reset the version to 0 on resume. That broke **async** rollout policy consistency. The version is now written atomically, and the actor refuses to start if the file is missing for the resumed rollout. Older checkpoints still load, with a warning.

- Decode both **R3** routed-experts payload formats (int32 and zstd narrow dtypes) and fetch only new rows per turn by *HEJIAN SANG* [f0b9a39](https://github.com/radixark/miles/commit/f0b9a39042025ed144567afbd52099eefccace26)

    With the zstd encoding, routing metadata shrinks from about 60 MB to about 15 MB per 32K-token sample, and multi-turn **rollout** fetches only the new rows. Custom code that assumes int32 `rollout_routed_experts` needs review. Under PD disaggregation, use zstd only with a row-merging **router**.

### 🟡 Medium Priority

- Harden disk-delta weight sync to match canonical **checkpoint** byte layouts, with stricter validation by *Nan Jiang* [5b0ffc8](https://github.com/radixark/miles/commit/5b0ffc8c56f21a7a319359236dde1513fd09508a)

    Each tensor's dtype, shape and size are now checked, and duplicate or missing tensors are errors. A failure on one rank now fails all ranks together instead of leaving the rest hanging. Mismatches surface as errors instead of silently corrupting **SGLang** weights.

- Disk-delta weight sync: support non-CUDA devices and add wave-based engine reload by *Zhichen Zeng (RadixArk)* [35f6f65](https://github.com/radixark/miles/commit/35f6f65efec3e3b5b71b396cd7ce2f405218bed6)

    The sender now uses `torch.accelerator` and gloo, and it reuses pinned host buffers between syncs. The new `--update-weight-disk-reload-wave` option limits how many engines reload at once, which bounds peak host memory. The default behavior is unchanged.

- Fix **LoRA** adapter restore so `--no-load-optim` skips the saved optimizer param scheduler, via a new `adapter_no_load_optim` flag by *Nan Jiang* [82202ca](https://github.com/radixark/miles/commit/82202ca58e78f67c8c6d4d131b2cce7d04e296c3)

    Keeps the LR schedule consistent on **Megatron** LoRA resume. `MegatronCkptLoadConfig` now has a required field, so code that constructs it directly must be updated.

- Fix rollout so compact batches get a dynamic global batch size, and reject unsupported training-side scheduling by *Nan Jiang* [5395e5f](https://github.com/radixark/miles/commit/5395e5fc79b7fde8828b47ac8595b3c61f90c388)

    With `--use-dynamic-global-batch-size`, a compact batch now trains in one step. Configurations that would split a batch's rollouts across steps now raise a `ValueError` instead of stepping incorrectly without warning.

- Retry session chat turns lost to backend transport errors, with a no-retry header once retries stop by *Nan Jiang* [af3a2d9](https://github.com/radixark/miles/commit/af3a2d902e1f5e12ac98c3f73514c8029184f7ae)

    Session turns are retried up to 60 times, 1 s apart. When the output store is in use, only connect failures before dispatch are retried. This makes long-running **agent**/**rollout** sessions more resilient to **router** or backend restarts.

- Merge a session's multi-turn samples in a single pass instead of pairwise, removing quadratic cost, by *Nan Jiang* [83017b7](https://github.com/radixark/miles/commit/83017b78dca6a90da2f77666871734a751456bed)

    Lowers CPU overhead when assembling long **agent** trajectories. Output should be the same, but the error messages for mismatched top-k fields and metadata changed.

- Skip non-numeric rewards when bucketing zero-std groups in rollout metrics by *HEJIAN SANG* [b9a8059](https://github.com/radixark/miles/commit/b9a805954557c8b4685542daf4e5f12fc5a00ef4)

    Fixes a metrics crash on OPD teacher dict rewards or `None` rewards from aborted episodes. The crash could break long-running **GRPO** runs.

- Cache per-pass weight amax and batch amax reductions in **NVFP4** fake QAT by *Ziang Li (University of Michigan)* [14508bb](https://github.com/radixark/miles/commit/14508bbc1d689a16e9565073cfcbfdd0a927619a)

    A **performance** improvement for **Megatron** NVFP4 QAT that avoids re-reading expert weights on every forward. The test comments say results match the uncached path bit for bit. It is gated by `OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG`.

- Enable fused FP32 weight gradient accumulation in the GLM-5.2 **NVFP4** W4A16 e2e test and add fused/unfused TE GroupedLinear coverage by *Ziang Li (University of Michigan)* [863ec92](https://github.com/radixark/miles/commit/863ec92c2870d1a03b859cebb7fe0dbdef6ef7a1)

    Test-only. It confirms that NVFP4 numerics match native TE bit for bit with gradient accumulation fusion on.

- Pin the TPU Docker image to newer sglang-torchtpu main commits, 1653c351bb (includes #2497) and then 2039fe8bad (includes #2545), by *HEJIAN SANG* [1fd446b](https://github.com/radixark/miles/commit/1fd446b7f5a27e14af2c48cb7a269defa5b7c5ad), [4045371](https://github.com/radixark/miles/commit/404537162a81bc9f2fc6171a0a4b7bf01ce758cc)

    Dependency bumps to the **SGLang** TPU backend. TPU users should rebuild their images, and rollout behavior may change.

- Add true on-policy rows for Qwen3-4B and Qwen3.5-2B to PR and nightly TPU CI, plus a Qwen3.5-2B TPU launcher model by *HEJIAN SANG* [f4f2281](https://github.com/radixark/miles/commit/f4f228138d80eac9402aafc0d1c04d1fa34529f6)

    Guards **torchtitan** trainer–engine log-prob equality against **regression**, including after weight sync. MoE has no true on-policy CI row yet.

### 🟢 Low Priority

- Drop the TPU patch that disabled pinned memory for **torchtitan** **FSDP2** CPU-offload shards by *HEJIAN SANG* [c2b537c](https://github.com/radixark/miles/commit/c2b537c1a9cd67528268c958056a3cab94eb7fb1)

    TPU CPU offload now uses the default pinned policy. Users who enable it should watch for the deadlock the patch originally worked around.

- Drop the sglang-torchtpu API contract CI job and its tests for the TPU path by *HEJIAN SANG* [9d91994](https://github.com/radixark/miles/commit/9d91994a0af5180c39ce18d1aa513ed17b2afb53)

    No runtime change, but pin bumps are no longer checked automatically against the TPU weight-sync and rollout API contract.

- Pin sglang-torchtpu to main commit 2cae993ed2 in the TPU Docker image by *HEJIAN SANG* [9e3a921](https://github.com/radixark/miles/commit/9e3a92165e1b081831408a30eba9b8ed782447eb)

    Changes only the TPU image build pin.

- TPU CI: run every launcher on `run-ci-tpu` PRs with a two-step recipe and a GCS-backed compile cache by *HEJIAN SANG* [a9b2ac6](https://github.com/radixark/miles/commit/a9b2ac6125a88d3e2bdc9e2da76629e8bc93ee19), and derive the TPU launcher list from the `timeout` map [fa2f6ca](https://github.com/radixark/miles/commit/fa2f6cab73dacc40db5a670db30da77ad00723f5)

    CI only. Broader TPU coverage with faster repeat runs.

- Lark CI notifications: TPU nightly fail/timeout cards, green pass cards, a fixed "miles (TPU) Nightly Test" title by *HEJIAN SANG* [db5ef16](https://github.com/radixark/miles/commit/db5ef16705cfee8d0dfb6130901fccc87acbad97), [d2b7e69](https://github.com/radixark/miles/commit/d2b7e691ed23656a26df50a8fb99fd264bbe2f43), [89e0925](https://github.com/radixark/miles/commit/89e092550d493c8243cc8dadc8f1241e65eb7e58); and a `--rerun-only` mode for `CI_STATUS_CARD=off` by *Yueming Yuan* [1f70622](https://github.com/radixark/miles/commit/1f70622647d32374bb3549634ec7584b575e6082)

    Better CI **observability**, with no runtime impact.

- CI: let runner sets on one host share GPUs through per-device flock locks by *Yueming Yuan* [f063b71](https://github.com/radixark/miles/commit/f063b71f2c7c4b5eada377578ecce90382e6c261)

    CI infrastructure only. Operators must re-add the existing runners before adding a second set on the same host.

- Fix the **torchtitan** **LoRA** **checkpoint** test (set actor args before init, add `backend.load` and `true_on_policy_mode=False`) by *Yueming Yuan* [099f9cd](https://github.com/radixark/miles/commit/099f9cd8fad7674d26bca6adc7e0718ea37bbdb6), [0f57131](https://github.com/radixark/miles/commit/0f571317b8189119e208b7821a80ab5669e827c4)

    Test-only fixes that keep torchtitan CI coverage working.

- Add an Ergo (Amazon 1.1T MoE) **LoRA** RL recipe docs page and index entries by *Yueming Yuan* [6105dd8](https://github.com/radixark/miles/commit/6105dd829f7c2657fd916ca949b46023cad8a96f)

    Documentation only. The `scripts/run_ergo.py` launcher and the `miles_plugins/models/ergo/` plugin it describes are not part of this commit.

## Newly Submitted Issues

- [#5089](https://github.com/radixark/miles/issues/5089) (open): A user reports that the `--rm-type math` reward (`grade_answer_verl`) hangs when a response boxes a large factorial such as `(10^7)!` and the ground truth is not a plain integer. sympy computes the factorial exactly during parsing, and the grader has no timeout, so the reward call can stall **rollout** reward computation indefinitely. The report includes a CPU repro with timings and notes that the earlier power-tower guard (#4454) does not cover `!`. This is a user report and has not been confirmed as a regression.
- [#5106](https://github.com/radixark/miles/issues/5106) (open): A feature request to replace miles' Megatron-fork hook, which restores selected params to FP32, with Megatron's native `mark_keep_in_fp32` marker for Qwen and Kimi. The reporter asks that both training and HF checkpoint conversion be checked to keep the intended precision.

## Stats
- **Total Commits**: 37
- **Analyzed Commits**: 37
- **Active Contributors**: 8
- **Files Changed**: 397 (summed across commits)
- **Training-Specific Commits**: 14 (37.8% of total)
- **New Issues**: 2 (2 open, 0 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
