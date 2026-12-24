# miles Weekly Digest - 2026-12-24

## Summary
This week **SGLang** moved to v1.0.1, which renames the **LoRA** server flags. A new `miles-gpu-delta` weight-transfer package landed, with `gap-zstd` now the default codec. Colocated Kubernetes runs now default to `same-pod`, and the DeepSeek-V4/Hopper **FP8** setup and DeepSeek-V4 indexer replay were fixed. Other additions: GPT-OSS/KDA **torchtitan** training on TPU, Intel XPU support for **FSDP2**, Qwen4 MoE **LoRA** on **Megatron**, and stricter config validation that can reject existing configs. Users also opened 9 issues, all still open. Several report possible silent training-correctness problems: NemotronH FSDP packing, the DeepSeek-V4 Bridge router freeze, the Qwen3-Next FP8 weight update, Inkling TP gradients, and `--get-mismatch-metrics` changing the loss. These are user reports, not confirmed regressions.

Source: [radixark/miles](https://github.com/radixark/miles), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-17T23:10:19Z through 2026-12-24T23:10:19Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

**SGLang upgrade and weight sync**

- Bump **SGLang** base image to v1.0.1 and adapt **LoRA** args, fla 0.6 imports, and weight-update APIs by *Yueming Yuan* [3b10be9](https://github.com/radixark/miles/commit/3b10be9eaa1b157c111c2137f2ee09d32f2e2bae)

    **Breaking flag rename:** `max_loras_per_batch` is now `max_device_loras` and `max_loaded_loras` is now `max_host_loras`, so the override flag is now `--sglang-max-host-loras`. The main image installs `flash-linear-attention==0.6.2`, with fallbacks to the old import paths for the cu12/rubin images, which still pin 0.5.2. The torchtitan FSDP2 compat patch is skipped on torch 2.15. Rebuild your images and rename any custom SGLang LoRA flags.

- Add **gpu-delta** weight publication and in-place receiver coordination (new `miles-gpu-delta` package) by *Ziang Li (University of Michigan)* [c6cf9c9](https://github.com/radixark/miles/commit/c6cf9c93692bc8cebdcea8188067c7e585adb3d7)

    This is a large new plugin (~32k lines, 86 files). Trainer GPUs compress lossless XOR weight deltas, and **SGLang** rollout GPUs apply them in place. The goal is cheaper weight sync for disaggregated **rollout** of large models. It covers DeepSeek V2/V4 and Kimi K3, and the e2e tests include **NVFP4** W4A16. It also adds checkpoint digest verification and trainer/receiver lifecycle coordination. The plugin is NVIDIA-specific (nvcomp, FlashInfer), and the diff shows no **ROCm** support.

- Add `gap` and `gap-zstd` sparse codecs to GPU-delta weight transfer, with fused XOR encode and direct scatter by *Nan Jiang* [42d02fa](https://github.com/radixark/miles/commit/42d02fafc659e8cd4509002d6ad0a72eac2461b5)

    The new codecs encode only the non-zero XOR positions, and the receiver scatters them straight into CUDA target layouts with no decoded HBM scratch buffer. Tensors that aren't eligible fall back to dense decode. When this commit landed the codecs were opt-in. a393d19 (next entry) makes `gap-zstd` the default.

- Optimize GPU-delta gap/gap-zstd sender and direct-scatter receiver, and make gap-zstd the default codec by *Ziang Li (University of Michigan)* [a393d19](https://github.com/radixark/miles/commit/a393d19f2aa02942ac95fb5cc34fbb98b59defcc)

    **Default change:** the codec changes from `bitcomp-zstd` to `gap-zstd`. Encoding and decoding now run in Triton kernels, and each rank scatters only its local slice. Dense cumulative diffs (resumed runs, replacement recovery, `gpu-delta` exports) can grow up to 4× before Zstd. For those cases, set `GPU_DELTA_INITIAL_SYNC_CODEC=bitcomp-zstd`.

- Back GPU-delta trainer snapshots and wire slabs with exact-size pinned mmap slabs by *Ziang Li (University of Michigan)* [5520223](https://github.com/radixark/miles/commit/552022337b9c9de70de8bb408e066d6b9c64b0cf)

    Snapshots now use one exact-size pinned slab each instead of allocator buckets rounded up to a power of two. This cuts host RAM use. **Config change:** `GPU_DELTA_KEEP_HF_BASE` now defaults to `auto`. The HF base is kept only when periodic `gpu-delta` exports are configured. Otherwise, replacement recovery re-reads `--hf-checkpoint` when it needs the base.

- Pause pipeline-parallel SGLang engines while they join the weight-update group by *Alexander Zhipa* [8de57f7](https://github.com/radixark/miles/commit/8de57f77b1f35a64b20ae2919f13c05efe69e5f6)

    Fixes a weight-sync hang for **SGLang** engines with `pp_size > 1` that join an NCCL group during `reconnect`. Rank 0 now pauses the PP engines before any sender joins and resumes them afterward, including when the join fails. This matters for long-running **Megatron** runs with PP rollout engines, especially after a **fault tolerance** reconnect.

**Training correctness and algorithms**

- Fix DeepSeek-V4 rollout indexer replay: map streams by C4 layer order, trim padding by *Jiajun Li (RadixArk)* [181067c](https://github.com/radixark/miles/commit/181067c2087786bf3c8724f69b5ca1cd8ace35ba)

    Fixes a training-correctness bug in **R3**-style indexer replay on **Megatron**. The trainer indexed streams by global `layer_id`, but SGLang packs only C4 layers into the replay tensor. **Config change:** with `--qkv-format thd`, validation now requires `--micro-batch-size 1` without dynamic batch size. Otherwise, use `bshd`. **ROCm** CI coverage for this path was removed.

- Train DeepSeek-V4 block-wise FP8 with power-of-two scales on Hopper, and align the SGLang KV quantization source by *Jiajun Li (RadixArk)* [7b9a361](https://github.com/radixark/miles/commit/7b9a361919f2e184ce100116087920f1b915a1f6)

    The launcher now sets `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=0` and `SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE=1`. This puts the trainer's **FP8** GEMMs and the engine's KV quantization on the same grid as the checkpoint and **SGLang**, improving train/rollout numerical consistency. Existing Hopper runs will behave differently.

- Consume rollout-side DP schedules in FSDP and TorchTitan torch-native backends by *Yueming Yuan* [8d587ec](https://github.com/radixark/miles/commit/8d587ecb10b1614a1f2fd95dbe1f917e58f8ba3d)

    **FSDP** and **torchtitan** can now use micro-batch schedules computed on the rollout side. Loss normalization now uses per-step counts, and `--score-untrained-samples` now works on these backends. **Breaking:** `--allow-partial-train-step` is now rejected on non-Megatron backends. Gradient and metric normalization also changed.

- Add `--dynamic-global-batch-steps` to allow multiple optimizer steps per rollout with dynamic global batch size by *pengdurice* [5041115](https://github.com/radixark/miles/commit/5041115cb09732d9f6fef95fcca210cabc46efcc)

    New flag (default `1`, so existing behavior is unchanged). It splits a rollout into N optimizer steps, and **checkpoint** resume replays the **Megatron** LR scheduler consistently. Values above 1 are rejected with multi-**LoRA**, `--async-submit-within-staleness`, `--skip-actor-forward-only`, Tinker, and a few other modes.

- Allow TorchTitan to skip the redundant actor scoring pass on single-step rollouts (auto-enabled on TPU) by *HEJIAN SANG* [9caa143](https://github.com/radixark/miles/commit/9caa1439157fd48faaa18f9ef0ce54533e52cd4f)

    `--skip-actor-forward-only` now works with **torchtitan**, removing one forward pass per step. It turns on automatically on TPU unless the run uses multiple optimizer steps, OPD, `--keep-old-actor`, or a nonzero KL. The importance log-ratio now comes from the training forward pass.

**New models, backends, and platforms**

- Add GPT-OSS TorchTitan training on TPU with attention sinks and ICI weight sync by *HEJIAN SANG* [35d6260](https://github.com/radixark/miles/commit/35d62607cba7d9b19d30d21811ce3ff8eac6125b)

    Adds a TPU flash-attention kernel with per-head sinks (including sink gradients), static-shape expert biases, and fused GPT-OSS expert export to **SGLang**. It also adds a `run_gpt_oss_20b_torchtitan.py` launcher. Ulysses context parallelism is rejected for GPT-OSS on TPU.

- Share packed delta-rule training across GDN and KDA on TPU, adding Kimi Delta Attention support by *HEJIAN SANG* [22078d1](https://github.com/radixark/miles/commit/22078d17b49525c966457c893a82c9514ca34ad5)

    Kimi-style linear-attention models can now train on TPU **torchtitan**. The **true on-policy** path now uses a shared packed kernel with segment-safe decay cumsums, which changes numerics and gradient flow. TP > 1 is still rejected for these layers.

- Add `Qwen4-35B-A3B` (`qwen4_moe`) RL support with Megatron LoRA, HF config aliasing and KV FP4 fake-quant by *Zhichen Zeng (RadixArk)* [8c1b4fc](https://github.com/radixark/miles/commit/8c1b4fc5240216c9dcbf0dd02ab6291584a11c04)

    Adds a new model family to **Megatron**. The GDN **LoRA** adapters are replicated across TP ranks and don't support sequence parallelism. Attention K/V go through FP4-style fake quantization during training to match rollout precision.

- Add Intel XPU platform support for the FSDP training backend by *JoshuaL3000 (Intel)* [7e3e9ce](https://github.com/radixark/miles/commit/7e3e9ce1a1e38d1f5fd0eff594387bb8058185a2)

    `MILES_ACCELERATOR=xpu` enables **FSDP2** training on Intel GPUs, and hard-coded CUDA/NCCL calls are replaced with platform abstractions. **Config change for all backends:** `--distributed-backend` now defaults to the platform's backend. On XPU, runs must be disaggregated: no `--colocate`, and only `broadcast`/`http-lora` weight transfer. On **ROCm**, double-check the switch from `torch.cuda.empty_cache` to `torch.accelerator.empty_cache`.

**Deployment and checkpoints**

- Add `--kubernetes-colocate-mode`, running colocated SGLang engines inside trainer pods by default by *Jiajun Li (RadixArk)* [de8d348](https://github.com/radixark/miles/commit/de8d34868ad3a0044e2e823724f9f89f8c01070f)

    **Default change:** colocated **SGLang** engines on Kubernetes now run inside the trainer pods (`same-pod`). `pairing` remains available but is no longer maintained. `same-pod` refuses multi-cell runs and train **fault tolerance**, and any rank or engine exit restarts the cell, so the run must be relaunched from its **checkpoint**. Review your Helm values (`hostedLayout`, `/dev/shm`).

- Accept Multi-Storage Client (MSC) paths for Megatron **checkpoint** loading and pin the MSC install in Docker images by *Alexander Zhipa* [ff1c778](https://github.com/radixark/miles/commit/ff1c778c4e299aa7f4c6b3329987af7a2c3ea27d)

    `--load`/`--ref-load` can now point at object-store paths. A load from an MSC path with no tracker now raises an error instead of silently training from random weights. The CUDA, cu12, and **ROCm** images now install `multi-storage-client==1.6.0`, so they need to be rebuilt.

### 🟡 Medium Priority

**Rollout, SGLang, and agents**

- Pass each **TITO** family's SGLang reasoning and tool-call parsers to the engines by *Shi-Dong* [cdaa893](https://github.com/radixark/miles/commit/cdaa8938fee0c4041826aaaf4fec12c3c059cf6b)

    Previously, missing parsers could end **agent** episodes silently after the first reply. Conflicting user values now raise an error. `kimi25`, `inkling`, `default` and external engines still need both flags set manually.

- Validate SGLang engine settings across every server group that receives weights, not just the first by *Jiajun Li (RadixArk)* [ead0a86](https://github.com/radixark/miles/commit/ead0a86987ebcfde47e7f1580c503fb659f7c75d)

    Multi-group and PD **router** setups can no longer bypass the launch checks. Heterogeneous deployments may now hit startup `ValueError`s. `enable_prefill_weight_versions` must be consistent across all prompt-running engines.

- Exclude an external engine's speculative draft from weight sync; selector now depends only on `--enable-mtp-training` by *Jiajun Li (RadixArk)* [328317e](https://github.com/radixark/miles/commit/328317e96c66dc4868b39376a0499a323cc9f071)

    Weights are no longer pushed to a draft model that isn't being trained. Callers of the old `weight_update_selector` signature need to be updated.

- Report speculative decoding metrics from SGLang responses instead of gating on launch config by *Jiajun Li (RadixArk)* [a8992b0](https://github.com/radixark/miles/commit/a8992b04a2a838b1776ab9f37dab7a2feac4ed42)

    Removes `SessionServerConfig.sglang_speculative_algorithm`. In the v2 session **agent** **rollout**, a missing or mismatched metrics payload now raises `NonRetryableError` and records the dropped samples in the **output store**.

- Decode large (≥64 KiB) HTTP JSON responses inline with orjson in `_post` by *Summer Yang (Google)* [25f26f5](https://github.com/radixark/miles/commit/25f26f56090767bc35bede7d3d4a7f1e8e3b9572)

    A **performance** gain for multi-MB **SGLang** `/generate` replies in **async** rollouts. One edge case: integers wider than 64 bits now parse as floats on this path.

- Report sandbox health telemetry from the in-process Harbor agent function by *Tao Lin (RadixArk)* [8778817](https://github.com/radixark/miles/commit/87788178df08928a6e081b68c9f0191c8143710f)

    Best-effort **observability** for agentic rollout trials: start, heartbeat, error and finish events. Trial execution and scoring are unchanged.

- Give each Kubernetes session server pod its own instance ID via a per-pod cell index placeholder by *Aishu Kamal (Google)* [011ae8e](https://github.com/radixark/miles/commit/011ae8eafb8404242c9503dcd8cd9b2b8f7bfc91)

    Previously, every session-server pod in a Helm pool got the same `instance_id`. IDs are now unique, which fixes multi-pod **rollout**/**router** deployments that use `--use-session-server`.

**TPU training and weight sync**

- Reuse engine MoE routing for both forward and backward in TPU true-on-policy torchtitan path by *HEJIAN SANG* [aa4e852](https://github.com/radixark/miles/commit/aa4e85243e6469fd9ec8c71d9e9749fa6e53ede6)

    One router decision now drives both the forward and backward passes. This removes a possible expert mismatch at BF16 ties and improves **true on-policy** consistency for Qwen3/Qwen3.5 MoE. Biased routers are now rejected early.

- Overlap TPU ICI weight packing with the previous engine load in weight updates by *HEJIAN SANG* [e2bf80d](https://github.com/radixark/miles/commit/e2bf80df3b17d04f1fceef9e0a374713f05bf10a)

    Pipelined weight sync to **SGLang** on TPU. All ranks now share pack and load failures through a gloo all-reduce, so an OOM on one rank no longer leaves a receiver blocked.

- Export single-axis non-dim-0 FSDP shards locally in tpu-sync weight update, avoiding a full-tensor gather by *Summer Yang (Google)* [b47960e](https://github.com/radixark/miles/commit/b47960eae8511e4fbbf6f7b932f0d549a1d6dc47)

    Weights such as the GDN `in_proj_qkv` are now sent as local **FSDP** shards, which cuts memory and transfer cost. Uneven or multi-axis placements still fall back to a full gather.

- Add `--engine-tp` to TPU torchtitan launcher to serve the policy as several small **SGLang** servers by *gutianyu-google* [1dce291](https://github.com/radixark/miles/commit/1dce291d3f748c2023f103bae33c3aedb90cf8ee)

    The author reports that on tpu7x with Qwen3.5-0.8B, the step time fell from 22.1 s to 14.6 s, with GSM8K unchanged. MoE launchers accept only `--engine-tp 4`.

- Size TPU torchtitan launcher's sglang running-request cap to the recipe's samples per rollout step by *gutianyu-google* [cfba0a0](https://github.com/radixark/miles/commit/cfba0a07ea8a240b588dc9df31829c3dc8f8988d)

    The cap is now derived from the batch settings instead of a fixed 128. The author reports a step time of 30.8 s → 23.8 s on a related launcher. The `sglang` and `train` commands must be given the same `--recipe`/`--extra-args`.

- Drive libtpu's tracer with `--use-pytorch-profiler` on TPU and flush partial profiler windows by *gutianyu-google* [46d7b0a](https://github.com/radixark/miles/commit/46d7b0a6f7ded81080a8d503b718a537862d3935)

    Adds TPU profiling through torch_tpu's Kineto plugin. On all platforms (including CUDA/**ROCm**), the profiler now syncs before the trace ends and writes the trace when a run ends inside the profiling window.

**Distributed execution and recovery**

- Fix FT sample identity gather across independent DP by using GeneralPGUtil.all_gather_object by *Yueming Yuan* [6161844](https://github.com/radixark/miles/commit/6161844192f3068ddd75d5b592c2cb93464ee6a6)

    The gather now works on standalone process groups (torchft), which fixes **fault tolerance** with independent DP.

- Avoid re-snapshotting weights when ServerCell initialization retries by *Summer Yang (Google)* [4bd84a7](https://github.com/radixark/miles/commit/4bd84a740544f53434d270b1ed48dcc53e1f596d)

    A retry could snapshot weights that were already scrambled, so `check_weight_update_equal` would compare against a corrupted baseline. This is now fixed.

- Retry Mooncake object-store setup for up to 10 minutes and abort init cleanly if disposed by *Aishu Kamal (Google)* [4f604bc](https://github.com/radixark/miles/commit/4f604bc91490fe599679966c6e2f18d7ac4410e2)

    Startup is more robust when the Mooncake master is slow to come up. If a sibling component fails during startup, background work no longer keeps running.

- Extend worker RPC server keep-alive to 60s so it outlasts the HTTP client's 5s expiry by *Jiajun Li (RadixArk)* [999e88b](https://github.com/radixark/miles/commit/999e88be9445610018877e36b52fa4d4335c680e)

    Fixes spurious `WorkerUnreachableError` failures caused by a race between the server and client keep-alive timeouts.

- Add `supervise_processes` to process supervisor: run distinct processes where any exit ends the pod by *Jiajun Li (RadixArk)* [6e49951](https://github.com/radixark/miles/commit/6e49951a25e7389e11517b3302ebd79a2e07278f)

    A PID-1-style supervisor for trainer and engine pods. When any process exits, the others are torn down so the orchestrator rebuilds the whole cell.

- Finish the rollout executor's tracking writers on dispose, and keep secondary MLflow writers from ending the shared run by *manav-simile (Simile)* [bf525aa](https://github.com/radixark/miles/commit/bf525aaddc049aed146c3773ed5dda5110d85214)

    Final rollout and eval W&B rows are no longer lost at shutdown, and MLflow runs are no longer ended early (an **observability** fix).

- Replace `ClusterBackend.KUBERNETES` checks with capability predicates (`provides_ray_cluster`, `launches_workers_from_driver`, `auto_resumes_cells`) by *Peng Zhang* [5805915](https://github.com/radixark/miles/commit/5805915ba7693d7c4e3689284d9be67b6a63c6de)

    Refactor with no intended behavior change for the `ray`/`kubernetes` backends. Some error messages changed.

- Refactor **Ray** worker manager launch and shutdown into the backend factory, via a new `LaunchedWorkerManager` by *Peng Zhang* [593c954](https://github.com/radixark/miles/commit/593c9546ffec2054541b2996290c63959ca7fe66)

    Backend-neutral worker-manager lifecycle. No intended behavior change.

**Models, memory, and hardware**

- Inkling2 routed experts now return bf16 rows, with the top-k combine summing in fp32 by *Alexander Zhipa* [c76e0ed](https://github.com/radixark/miles/commit/c76e0ed4e87b74b5d4fff0c3f39441b6a07ea437)

    Numerics are unchanged and memory use is lower on **Megatron**. Inkling2 configs with `expert_tensor_parallel_size` other than 1 now fail at startup.

- Add `GPU_DELTA_KEEP_HF_BASE=0` option to drop the trainer's pinned HF base after the first GPU-delta commit by *Nan Jiang* [1ecf889](https://github.com/radixark/miles/commit/1ecf889dd35ac8ca25b088eeacb3efc5b2f0cc7f)

    Opt-in. It lowers host RAM use at the cost of re-reading `--hf-checkpoint` for exports and recovery. 5520223 (High Priority) later changed the default to `auto`.

- Add DeepSeek V4.1 Flash 1214 launcher recipe, docs and tests by *Zhichen Zeng (RadixArk)* [7301ec8](https://github.com/radixark/miles/commit/7301ec8680fdc172a97ed68b49e3b3c8fbe215fc)

    New `--model-name` with a default BF16 **checkpoint** path. The ~1.2 TB checkpoint must sit on every training node's local NVMe.

- Add SAIL accelerator platform support via its CUDA-compatible runtime by *kkodoo* [c0d43bd](https://github.com/radixark/miles/commit/c0d43bd536b760a58c3f86c0d78fd4004717321c)

    miles detects SAIL hardware automatically through `/dev/alixpu`. NVIDIA systems are unaffected.

- Add PPU training Docker image (Dockerfile.ppu, SGLang patches, CI build variant) by *kkodoo* [ca2dbf8](https://github.com/radixark/miles/commit/ca2dbf8f9f0e9155f1d4b0ff285fc41b881f3b47)

    **Megatron** is the validated backend. **torchtitan** is installed but can't run because the image ships torch 2.13. Some dependencies come from rolling release assets, so builds may not be reproducible.

- Install `meteorjson` in Dockerfile.rocm for SGLang v1.0.1 compatibility by *HEJIAN SANG* [a8c5335](https://github.com/radixark/miles/commit/a8c533513808fbcf344a8000a4db8447e48a52db)

    **ROCm/AMD:** without this, **SGLang** v1.0.1 imports can fail on AMD images.

- Add wget to all training container images (CUDA, ROCm, Neuron, Rubin, TPU) with a test by *Andrew Sy Kim (Google)* [5f4ea4d](https://github.com/radixark/miles/commit/5f4ea4d6f88375ba0ef5b3611c9e5a74ab323b6c)

    Fixes readiness probes on older **Ray**/KubeRay that call `wget`, on every image including **ROCm**.

### 🟢 Low Priority

- Rewrite GLM-5.4 docs to default to the BF16 release with optional FP8 rollout by *Jiajun Li (RadixArk)* [41e0d03](https://github.com/radixark/miles/commit/41e0d03629cedf0e1c8144d0ec81edf02f31a358)

    Docs only. According to the docs, BF16 rollout cuts the log-prob gap by 2.2–3.5x but makes rollouts about 20% longer. Users of the 32xH200 **LoRA** recipe should update their launch commands.

- Add GLM-5.4 model documentation page (LoRA RL, 754B looped MoE) by *Jiajun Li (RadixArk)* [f6d18c6](https://github.com/radixark/miles/commit/f6d18c6e5fe645a6cb5af05b8024c5a9e35f4452)

    Docs only. The page says the recipe ships in the `radixark/miles:glm-5.4` image and the `jiajun/glm-5.4` branch, not on `main`.

- Add Moore Threads MUSA GPU platform guide to hardware docs by *Blink* [5857539](https://github.com/radixark/miles/commit/58575397268b7a29f4bdb3479b277e9ec7fe1a32)

    Docs only. Support is limited to the `v0.1.0` source layout, and no MUSA image has been published yet.

- Fix multi-tenant **LoRA** example to supervise only marker completion tokens by *Zhichen Zeng (RadixArk)* [00e34fc](https://github.com/radixark/miles/commit/00e34fcad4bdc15a90ce780c3f40307389ef8b8c)

    Example and test only. Makes the per-tenant isolation checks more reliable.

- Drop unused DP rank balancing (`dp_rank_context`, `dp_counts`) from legacy SGLang rollout by *Jiajun Li (RadixArk)* [907d009](https://github.com/radixark/miles/commit/907d0097689023e821d3e395fdf8c034c292928d)

    Dead-code removal. It should have no runtime effect.

- Bump miles package version from 0.2.0 to 0.2.1 in `setup.py` by *Yueming Yuan* [931b910](https://github.com/radixark/miles/commit/931b910b0a163bc004dd7bce121de87af45d290b)

    Release version bump.

- Lower SGLang static memory fraction to 0.75 in the colocated Qwen3 FSDP e2e test by *Jiajun Li (RadixArk)* [5082bc2](https://github.com/radixark/miles/commit/5082bc2a9ca7c33eab03f3be342a0304ebfbdcc2)

    CI only. Colocated **FSDP**+**SGLang** deployments may need similar memory headroom.

- Fix e2e dumper to capture SGLang `attn_q` after deferred RoPE in `RadixAttention.forward` by *HEJIAN SANG* [55a4cbd](https://github.com/radixark/miles/commit/55a4cbd6a9524f607afd48d281c904b0f391b428)

    Test only. Keeps SGLang and **Megatron** dumps comparable on v1.0.1.

- Adapt stage-b-cpu tests to SGLang v1.0.1 (new server args, chat-serving mocks) by *Yueming Yuan* [842a189](https://github.com/radixark/miles/commit/842a189fb4e44e6d3dba545b5c9013f6da2e7596)

    Test only.

- Initialize the Qwen4 tokenizer flag in the SGLang chat test fixture by *Jiajun Li (RadixArk)* [8e008dd](https://github.com/radixark/miles/commit/8e008dd4bf9f6d4ddfede0c7da50d48c455c1d35)

    Test only.

- Restore msgspec float formatting in v1.0.1 test snapshots (#5609) by *Yueming Yuan* [25553f8](https://github.com/radixark/miles/commit/25553f8c00c9eca77cbed9804a70d21591befd79)

    Test snapshot fix. The commit shows no file changes locally, so this entry is based on the commit message alone.

- Revert snapshot float formatting in Helm chart and Kubernetes launch test snapshots by *HEJIAN SANG* [a1ef99b](https://github.com/radixark/miles/commit/a1ef99b730e45abc0bd79d048d2f9739555f61a1)

    Test snapshots only.

- Cut TPU CI startup idle time, cap rollout response length, and trim the PR test matrix by *HEJIAN SANG* [30e72ae](https://github.com/radixark/miles/commit/30e72ae2131235c5156757762851cd3742510cf1)

    CI only. PR runs now cover fewer TPU rows, and nightly runs keep the full matrix.

- Fix fork CI image builds failing when the source PR run is queued or waiting, not only in_progress by *HEJIAN SANG* [afca0de](https://github.com/radixark/miles/commit/afca0de28d936cb9fedde6c64e10211d00a651fc)

    CI only.

- Override torchaudio alongside torchvision in the wheel-smoke CI workflow by *HEJIAN SANG* [e1d2ad0](https://github.com/radixark/miles/commit/e1d2ad07d323538be578a82f1b21f08bc6057264)

    CI only.

- Retry the pinned checkout once after a 60s wait when the k8s CI checkout fails by *Zhichen Zeng (RadixArk)* [8051d8b](https://github.com/radixark/miles/commit/8051d8b65a7e2ba5beb6288222bd1549f0a9313f)

    CI only.

- Retry interrupted DeepSelect and CUTLASS git fetches once in the Docker build by *Zhichen Zeng (RadixArk)* [051b595](https://github.com/radixark/miles/commit/051b59520a85961bb22524ce66204373f53c184f)

    Build robustness only. No runtime impact.

## Newly Submitted Issues

These are user reports. Unless stated otherwise, none has been confirmed as a regression or fixed on `main`.

**Possible silent training-correctness problems (user reports)**

- [#5508](https://github.com/radixark/miles/issues/5508) (open): On **FSDP**, NemotronH is supposed to reset the Mamba2 state at each packed-document boundary. The reporter says this reset never takes effect on the pinned `transformers==5.19.0`, because the patch targets a removed `cuda_kernels_forward` and the adapter passes no `seq_idx`. As a result, Mamba2 state carries over from one packed sample to the next. The reporter measured an H100 log-prob gap of about 0.034 mean (≈8× the bf16 floor) and a systematic off-policy bias, with no error or log. This affects the shipped Nemotron-3-Nano FSDP launcher. A suggested fix is included.
- [#5509](https://github.com/radixark/miles/issues/5509) (open): For DeepSeek-V4 with `--init-model-source hf` (Megatron-Bridge), the reporter says `--moe-router-freeze-gate` and `--freeze-e-score-correction-bias` never reach the model config. The router gate then trains and the expert bias is re-balanced every step, even though the docs say both freezes are required for RL. The reporter says this affects the direct-HF recipe and all MXFP4 routed-expert QAT runs, with nothing reported at runtime.
- [#5522](https://github.com/radixark/miles/issues/5522) (open): For Qwen3-Next with BF16 training and FP8 rollout, the reporter says the GDN `in_proj_qkvz` weight is sent in BF16 into SGLang's FP8 parameter, which keeps a stale checkpoint scale. By the reporter's analysis, this corrupts every linear-attention layer after a weight update. Only `--check-weight-update-equal` catches it.
- [#5547](https://github.com/radixark/miles/issues/5547) (open): In Inkling on **Megatron**, the reporter says the `q_norm`/`k_norm`, router `shared_gate` and `embed_norm` weights are copied on every TP rank, but their gradients are never summed across TP ranks under TP4+SP. Each rank therefore updates them from a partial gradient, and the copies drift apart. The reporter says this affects default full-parameter Inkling and Inkling-Small runs.
- [#5552](https://github.com/radixark/miles/issues/5552) (open): The docs say `--get-mismatch-metrics` only reports metrics. The reporter says it changes the policy loss when `--custom-tis-function-path` points at the built-in `vanilla_tis_function` (which then trains like `--use-tis`) or `icepop_function` (which applies IcePop masking). The reporter says this also affects `--use-rollout-logprobs` runs, with no warning.
- [#5557](https://github.com/radixark/miles/issues/5557) (open): With `--multimodal-token-space-processing`, the reporter says that when tool results come back out of call order, each image ends up under another result's text, in both the engine and the trainer. The TITO mismatch check doesn't catch it. A Qwen4-35B-A3B reproducer shows the model answering about the swapped images.

**Rollout and TPU problems**

- [#5541](https://github.com/radixark/miles/issues/5541) (open): On the shipped image, the documented Qwen3 dense FP8 rollout (`run_qwen3_4b.py --rollout-fp8`) reportedly crashes at SGLang init with an `AssertionError`, so the engine never starts. Qwen3-0.6B/4B/8B-FP8 all fail. BF16 and Qwen3-MoE FP8 are reportedly unaffected.
- [#5613](https://github.com/radixark/miles/issues/5613) (open): On TPU, the reporter says the `--xla_tpu_scoped_vmem_limit_kib=65472` trainer flag in `torchtitan_launch.py` causes a non-finite loss with 2 samples per micro-batch (sequence 10240) on Qwen3.5-35B/397B. Removing the flag gave finite losses and faster steps, but the speedup wasn't measured separately from a sequence-length change. The root cause is unknown.

**Tracking / feature work**

- [#5501](https://github.com/radixark/miles/issues/5501) (open): Tracking issue for multi-slice TPU v7x RL with `tpu-sync` cross-slice weight transfer. The roadmap moves from a blocking weight update to an overlapped one. Prototype numbers for Qwen3.5-35B-A3B show the engine pause dropping from ~20 s to 3.8 s. Phases 1–2 are in draft PRs that have not merged.

## Stats
- **Total Commits**: 62
- **Analyzed Commits**: 62
- **Active Contributors**: 19
- **Files Changed**: 577 (summed across per-commit shortstats)
- **Training-Specific Commits**: 15 (24.2% of total)
- **New Issues**: 9 (9 open, 0 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
