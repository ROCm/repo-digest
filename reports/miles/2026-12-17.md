# miles Weekly Digest - 2026-12-17

## Summary
This week's biggest changes were to Megatron→SGLang weight sync and to checkpointing. Weight sync can now keep EP-local experts on their own ranks, spread tensors across data replicas, use the new TPU `tpu-sync` protocol, and load custom protocols through a single registry. A new checkpoint service adds async saves and S3/GCS upload for Megatron, FSDP and torchtitan. The week also brought day-0 RL support for Inkling 2 Small, Ergo, Reflection Beam and Kimi-K3.1, plus most of the Dynamo serving integration. Users filed 16 new issues, all still open and none confirmed by maintainers. Most report possible correctness bugs in resume, LR-scheduler, KL-reference, `--keep-old-actor` and R3 handling. Three are security reports about endpoints that don't require authentication.

Source: [radixark/miles](https://github.com/radixark/miles), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-10T23:10:00Z through 2026-12-17T23:10:00Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

**Checkpointing and recovery**

- Add checkpoint service with committed steps, async saves for Megatron/FSDP/torchtitan, and S3/GCS upload by *HEJIAN SANG* [fdcd154](https://github.com/radixark/miles/commit/fdcd154fd70d685771852d724bdcdb7a9fe85b2a)

    Adds a pluggable **checkpoint** layer: a `--custom-checkpointer-path` factory, `--save-finalize-timeout-s` (default 3600s), and a `miles/utils/checkpoint_service` package with a committer, manifest, retention and an S3/GCS uploader. It also adds **async** saves for **Megatron** (requires `--use-persistent-ckpt-worker`), **FSDP** and **torchtitan**. These changes can break existing runs: FSDP RNG state is now saved per rank as `rng_rank<NNNNN>.pt` (legacy `rng.pt` can still be read). FSDP load now raises on a missing or corrupt model, optimizer or LR-scheduler checkpoint instead of skipping it, and it refuses Megatron release checkpoints. If a pending async save exceeds the finalize timeout, the trainer cell is killed and the save is lost. Operators should review the stricter loading, the host-memory cost of async saves, and the Kubernetes `--load` restriction.

- Export engine weights in any protocol format, from either checkpointer, via new `--save-engine-weights-interval` and `--save-engine-weights-format` flags by *Yueming Yuan* [d5e2ceb](https://github.com/radixark/miles/commit/d5e2ceb3a4587475675408c9a2ab6780e88cca86)

    The weights sent to the engines can now be saved next to each step's **checkpoint** (`iter_N/weights`), so an **SGLang** engine can start from that step. The default `hf` format needs a transfer that gives every rank every bucket. Incompatible placements are now rejected at startup with a `ValueError` instead of failing at runtime. The interval must be a multiple of both `--save-interval` and `--update-weights-interval`.

- Allow disk-delta weight transfer to resume from a training checkpoint, using per-run stream IDs by *Yueming Yuan* [d2de4c9](https://github.com/radixark/miles/commit/d2de4c9a2345d660f26cfe2211f62c6df405b6bb)

    `--update-weight-transfer-mode=disk-delta` can now be combined with `--load`. Each run sends a uuid `stream_id` to `/pull_weights`, and hosts holding a checkpoint from a different stream discard it and re-seed. This prevents stale deltas from being applied to the wrong base after a restart. The commit adds an e2e crash-and-resume test and updates the Neuron patch.

**Weight sync (Megatron/torchtitan → SGLang)**

- Let Megatron direct weight iterator skip the EP gather and yield routed experts from the ranks that hold them by *Yueming Yuan* [4726236](https://github.com/radixark/miles/commit/4726236240b06dcec837554045f29eac7d96d6b0)

    `HfWeightIteratorDirect` now defaults to `gather_ep=False`, which cuts collective traffic and memory during **Megatron** weight sync. It falls back to the EP gather when ETP > 1, or when PP is gathered and PP > 1. This changes which ranks send weights, so MoE runs using EP/PP/ETP combinations should check that no experts are dropped or duplicated.

- Spread gathered HF weight tensors across data replicas during Megatron weight updates by *Yueming Yuan* [851049b](https://github.com/radixark/miles/commit/851049bd615e05b69782f9bcdfb847dcc157142e)

    The new `spread_across_replicas` placement (on by default in `HfWeightIteratorDirect`) sends each gathered tensor from only one data replica, chosen by least bytes loaded. Atomic groups such as Inkling gate/shared experts and DeepSeek-V4 HC alphas stay on one replica. This reduces redundant transfer in **async** RL. The risk: a tensor assigned to the wrong replica would leave the engines with incomplete weights. LoRA adapter tensors are asserted not to be spread.

- Let disk-delta weight sync publish each tensor from a rank that holds it, so MoE experts stay on their EP rank by *Yueming Yuan* [f8e104c](https://github.com/radixark/miles/commit/f8e104cb2348d48403f02bf457f165bdbbed63e1)

    `UpdateWeightFromDiskDelta` now uses `gather_ep=False` and `spread_across_replicas=True`. The 32 GiB pinned staging budget is split among the publishing ranks, and engines pull one file per publishing rank. This affects **Megatron** MoE training with non-colocated **SGLang** rollout. A 4-GPU Qwen3-30B-A3B EP2 e2e test was added.

- Route weight transfer protocols through one registry and add a `custom` mode for user-supplied protocol classes by *Yueming Yuan* [1d7a795](https://github.com/radixark/miles/commit/1d7a795b016857690944666274b1da09da0c0347)

    Adds `--update-weight-transfer-mode custom` with `--custom-weight-transfer-protocol-path`. External `WeightTransferProtocol` subclasses can declare their own flags via `config_class` and their own checks via `validate_args`. `custom` is rejected with `--colocate`. Built-in modes resolve as before. Tests that build `Namespace` args by hand now need `custom_weight_transfer_protocol_path`.

- Add `tpu-sync` cross-slice weight transfer protocol for TorchTitan, with local FSDP/EP shard export by *Summer Yang (Google)* [e9bcc2c](https://github.com/radixark/miles/commit/e9bcc2ceab87272c5265fbbcffb0ae6fd06d1331)

    With the new `--update-weight-transfer-mode tpu-sync`, each **torchtitan** trainer rank sends its local FSDP/EP shards over DCN to the **SGLang** TorchTPU engines, with no full-model all-gather. The mode doesn't support PP. It is rejected for MoE models whose adapter splits routed experts per rank. The cross-rank failure-agreement helpers (`RanksFailedError`) move to `miles.utils.distributed_utils`.

- Stream PP-gathered **LoRA** adapter export chunk by chunk instead of buffering the full adapter on GPU by *Jiajun Li (RadixArk)* [d59373b](https://github.com/radixark/miles/commit/d59373b4ef3e49320044dd1cfea125a6a2eb6330)

    Adds `iter_adapter_tensors` and lowers peak GPU memory for **LoRA** weight sync and **checkpoint** adapter export in the **Megatron** Bridge and Direct iterators. Export is collective, so every rank must drain the iterator in lockstep. `examples/lora/run_lora_native.py` now supports PP>1.

**LoRA / MoE training correctness and memory**

- Freeze MoE router expert bias whenever LoRA is attached, not only for multi-LoRA by *Daniel Shen* [d508c93](https://github.com/radixark/miles/commit/d508c937a5c2ac173f1862abb71bbd7e38432cee)

    Fixes a correctness gap. Bridge and native single-**LoRA** runs used to keep updating the router `expert_bias`, which the adapter never exports. As a result, **SGLang** rollout routing drifted from training routing. Now any LoRA-attached **Megatron** model freezes the bias, except the LoRA critic and full-weight training.

- Make Ergo MoE dispatch backward sum per-token row gradients in a fixed order by *Alexander Zhipa* [08f49d5](https://github.com/radixark/miles/commit/08f49d5f145ffdfd43e25a36bd81cff7270ca623)

    `ordered_dispatch_gather()` replaces the atomic `index_select` backward with an ordered `embedding_bag` sum. This makes the Ergo **Megatron** MoE backward bitwise reproducible across reruns. It is skipped for fused or drop-and-pad permute.

- Keep frozen Kimi K3 routed experts packed as MXFP4 uint8 for LoRA training by *Jiajun Li (RadixArk)* [a27ec80](https://github.com/radixark/miles/commit/a27ec80bab1ce73e3d981a917c834bddfba99098)

    **Megatron** now loads compressed-tensors MXFP4 checkpoints directly, keeping the experts as frozen packed codes plus scales with **LoRA** on top. This saves a lot of expert memory. Weight sync passes the packed codes straight through to MXFP4 targets and dequantizes exactly for BF16/FP8/**NVFP4** targets. `KimiK3Bridge.load_weights` now raises an error when the expert dtype doesn't match the checkpoint format.

- Tile the MTP loss in Megatron where no linear cross-entropy kernel exists by *Asaf Gardin* [248becc](https://github.com/radixark/miles/commit/248becc2286de5f6a21c7fffaac4d03697f9463f)

    With `--enable-mtp-training --cross-entropy-fusion-impl linear`, the MTP loss now runs through the tiled `fused_lm_head` op (sized by `--log-probs-chunk-size`) instead of materializing full fp32 logits. This is a **performance** and memory win on non-Blackwell GPUs and `HybridModel`. The tiled path fails at build time with `--defer-embedding-wgrad-compute` or when **LoRA** targets the output layer.

- Torchtitan/TPU: score each CP rank's share of the logit rows instead of gathering full [T, V] logits by *HEJIAN SANG* [5427991](https://github.com/radixark/miles/commit/54279916cbd05d4e914fc4c2b2adde21eaae8b83)

    Under **torchtitan** context parallelism, the `PaddedRows` layouts compute log-probs and entropy locally and all-gather only the per-row results. This cuts peak memory for long-context CP training on TPU. `configure_loss_reduction` and `set_context_parallel` now require `gather_cp_logits`.

- Support zigzag **CP** indexer replay for DSA and FlashMLA legacy sparse forward on SM90 by *Jiajun Li (RadixArk)* [b40812a](https://github.com/radixark/miles/commit/b40812afb81f45a635c5cc29ef23784bf8f5e801)

    `--use-rollout-indexer-replay` now works with zigzag CP on **Megatron** THD. Replay now fails early for `dsv4_hybrid`, `--dsa-attention-backend megatron`, and non-tilelang DSA kernels, which breaks configs that combine those with replay. FlashMLA sparse forward uses `use_legacy=True` on Hopper so that newer builds keep working.

**New model support**

- Add day-0 RL support for the Inkling 2 Small model (Megatron model, mbridge, HF conversion, native LoRA, quantization, run script) by *Yueming Yuan* [2bf30aa](https://github.com/radixark/miles/commit/2bf30aad0e4dc42976f1214a2f45a582b8e8738a)

    Adds a **Megatron** model and mbridge plugin, an Inkling2 quantizer that reads `hf_quant_config.json`, native **LoRA** specs, **TITO** tokenizer/template support, and `run_inkling2.py`. Long-running jobs should check the changes to checkpoint IO and the quant-config path.

- Add day-0 RL support for Amazon's Ergo MoE model, with native Megatron model, LoRA, MXFP4/MXFP8 rollout and `run_ergo.py` by *Yueming Yuan* [7b67ed0](https://github.com/radixark/miles/commit/7b67ed02b62474795a913ed5d827a0216e7eb0a8)

    Adds a new model family with native **LoRA** (including `LoRAPerExpertLinear`), online **MXFP8** expert quantization on Blackwell, and MXFP4 Marlin on H200. Native LoRA now enforces `--experts-shared-outer-loras` per spec, so existing launch configs may need adjusting. Colocated LoRA skips the CPU backup unless `--offload-train` is set.

- Add Reflection Beam 1.0 (501B MoE) RL support with full-parameter and LoRA GRPO recipes by *Andy Ye (RadixArk)* [8e3f1f5](https://github.com/radixark/miles/commit/8e3f1f51f7168392e627b1fbd90c1fabd0425300)

    Adds a Megatron-Bridge plugin and a unified `scripts/run_beam.py` with full-parameter **GRPO** on 64/96 H200, a 4-node **LoRA** mode and `--resume`. Each trainer node needs about 0.5 TB of NVMe for optimizer state. Under LoRA, `--calculate-per-token-loss` is not forwarded, so loss is averaged per response. `run_beam_lora.py` is folded into `run_beam.py`.

- Add Kimi-K3.1 DSA model plugin, mbridge, HF conversion, LoRA targets, and CP CI by *Jiajun Li (RadixArk)* [f0825ff](https://github.com/radixark/miles/commit/f0825ff39ccd18450efe65c1e88aa5a51c9fc7e4)

    Adds `KimiK31Bridge`, a frozen DSA indexer, and **LoRA** targets. Kimi K3 now asserts that `--allgather-cp` is not used with CP > 1, so existing K3 launch scripts that combine the two will fail.

- Add full-model Kimi-K3.1 W4A16 LoRA RL recipes for 32xH200 and 16xB300 by *Jiajun Li (RadixArk)* [7d5fe14](https://github.com/radixark/miles/commit/7d5fe1473a73085b465fb28f09ebc4b97ff50912)

    The trainer keeps experts as MXFP4 bytes, and **SGLang** serves the same checkpoint on Marlin MXFP4 with a BF16 adapter bypass. With attention DP on K3.1, `SGLANG_DSA_TOPK_BROADCAST=1` is now set. The diff comment says this reduced the p99 rollout/trainer logprob gap from 0.54 to 0.13. `trtllm_mla` is no longer forced on K3.1.

- Add `kimi_k3` **TITO** tokenizer family for Kimi K3 / K3.1 with XTML truncation handling by *Jiajun Li (RadixArk)* [676f8a9](https://github.com/radixark/miles/commit/676f8a9788ccf6d0ad4b9b18f9c7de0f3742e0b5)

    Enables token-in-token-out **agent** **rollout** sessions on Kimi K3. It includes a repair step for turns truncated by `finish_reason='length'` and a refusal of unsupported `tool_choice` values. Tool-call turns depend on SGLang adding `<|close|>tools<|sep|>` as a stop string.

**Dynamo, router and session server**

- Launch Dynamo frontend via shared router backend, adding `--router dynamo` with startup validation by *Zhongdongming Dai (NVIDIA)* [1545675](https://github.com/radixark/miles/commit/1545675716bbb8d3cafdb8d60c47bf539b93866a)

    Adds `DynamoRouterBackend`. `--router dynamo` requires `--dynamo-config` and rejects external rollout, `--sglang-router-policy`, `--debug-skip-weight-update`, fully-async combined with colocate, multi-model setups and PD setups. Dynamo users should check their launch flags against these rules.

- Route Dynamo rollouts through standard generation and add managed per-model abort by *Zhongdongming Dai (NVIDIA)* [5f3a2d0](https://github.com/radixark/miles/commit/5f3a2d053c3214e9737e29e28c8272456ef9dba4)

    `InferenceController.abort_model` aborts only the **rollout** router's model, which leaves other policies and the eval engines running. This matters for **async**/partial rollout and **multi-policy** setups. New startup validation rejects legacy rollout v1, the session server, dedicated eval engines, `--recompute-logprobs-via-prefill` and top-k OPD under Dynamo.

- Connect Dynamo serving admission to weight updates via a pluggable serving registry by *Zhongdongming Dai (NVIDIA)* [f8a16f6](https://github.com/radixark/miles/commit/f8a16f6d7f6922daa9c986cab363c7228230b3d5)

    Cells are withdrawn from serving before a weight transfer and re-admitted with the new `weight_version`, so traffic never reaches stale or partially updated weights. Weight-update completion now runs in parallel per cell. `ServerCell` and `RolloutServer` constructors now take `serving_registry`, which affects custom integrations.

- Add authentication and route isolation to the session server (`--session-server-auth`, per-session API keys) by *Tao Lin (RadixArk)* [a993e0d](https://github.com/radixark/miles/commit/a993e0deb7a15493ad2c43287f9d2e1eeb75bbf9)

    Opt-in. Control routes require a shared token, and inference routes require a per-session API key. **Agent** functions receive `api_key` only when auth is enabled. Custom agent functions that ignore it will fail against an authenticated server. When auth is enabled, every node must be able to read the token.

- Add multimodal (image/audio/video) support to the TITO session server via token-space processing by *Linyu Wu* [19e81bf](https://github.com/radixark/miles/commit/19e81bf7d4472433ca4d948941532af5de51f44b)

    With `--multimodal-token-space-processing`, session requests can carry media that is stored in `--shared-media-dir`. Without the flag, requests with media get a 400. `_SESSION_REQUEST_TIMEOUT` rises from 120s to 300s. The commit also adjusts **R3** row counting. It needs an SGLang build that keeps message media for `input_ids` requests.

**TPU / Ray placement**

- Enable non-colocated **Ray** + **torchtitan** placement across single-host TPU slices, with a platform-driven accelerator resource by *Andrew Sy Kim (kubernetes)* [1040fde](https://github.com/radixark/miles/commit/1040fdedaff6ec6330149e419399c2f845919ee8)

    Adds `Platform.ray_accelerator_resource` and whole-slice `STRICT_SPREAD` placement groups. Whole-slice placement requires `disk-delta` and rejects `--colocate` and mixed GPU/TPU clusters. The **SGLang** engine device now comes from the platform. `_create_placement_group` now returns `PlacementGroupInfo`. GPU paths keep the `"GPU"` default.

### 🟡 Medium Priority

**Weight sync and fault tolerance**

- Gather TP shards of spread tensors only to the yielding rank in the direct HF weight iterator by *Yueming Yuan* [6f059fe](https://github.com/radixark/miles/commit/6f059fe1157de39815fa313a75fe5b3f5b9c501d)

    The yielding rank now collects TP shards with `dist.gather` instead of all ranks running all-gather. This cuts peak memory and traffic in **Megatron** weight sync with spread placement.

- Declare partial-target and sender-failover support as `WeightTransferProtocol` class attributes by *Yueming Yuan* [abbeb6b](https://github.com/radixark/miles/commit/abbeb6bd0a9c120973d40108889c9aea640a4534)

    Whether a protocol is eligible for **fault tolerance** now follows its `supports_partial_target` attribute instead of a hardcoded check for `p2p`. Protocols with `supports_sender_failover = False` get one attempt per sync. `validate_args` now runs for every protocol.

- Declare `supports_sender_failover = False` for the TPU-sync weight transfer protocol by *Summer Yang (Google)* [fd95f2e](https://github.com/radixark/miles/commit/fd95f2e10c597478dc6f37dc7da367030dcca9e7)

    A failed TPU-sync update now surfaces directly instead of being retried from another trainer cell, a retry that would itself fail.

- Add opt-in weight-update replay check that compares synced weights with a reload from an HF export by *Yueming Yuan* [799e14c](https://github.com/radixark/miles/commit/799e14c2a020e92e92d7320c44a017730fc95886)

    The debug flag `--check-weight-update-replay-dir` catches silent divergence between the transfer path and the engines' standard loader, for example with **NVFP4**. It is limited to **Megatron** with non-colocated, non-LoRA runs.

- Batch torchtitan expert conversion into one adapter call and cast each grouped tensor once during ICI weight sync by *HEJIAN SANG* [3cdb726](https://github.com/radixark/miles/commit/3cdb726e980a64ac241c00fccb8d459227e49161)

    Speeds up **torchtitan**→**SGLang** weight sync for MoE models. Per-expert dtype lookup is replaced by `engine_dtypes`.

- Only clear trainer device cache after weight sync when the engine is colocated by *HEJIAN SANG* [27061ee](https://github.com/radixark/miles/commit/27061ee164cc51247b8552901f71d5f8eb203c0c)

    In the torch-native actor, `clear_memory()` now runs only when `--colocate` is set. This removes overhead from each weight-sync step in disaggregated deployments.

- Forward `weight_updater.pop_metrics()` to perf logs in the torch-native training actor by *Summer Yang (Google)* [de6382a](https://github.com/radixark/miles/commit/de6382a4650f16d59814234d3da71d6734ce0368)

    Weight-sync timing (for example `tpu_sync/d2h_net_s`) now appears in perf logs, as it already did on Megatron.

**Checkpointing, durability and startup**

- Fsync rollout state and published weight version at write time, adding durable `fsync_tree`/`mkdir_durable` helpers by *HEJIAN SANG* [63f1504](https://github.com/radixark/miles/commit/63f15043ba5d7635eff668b7484390f26f5e5da5)

    Rollout state and the weight version are no longer lost after a crash, which could otherwise leave policy versions inconsistent on resume. Saves pay some extra I/O latency.

- Detect TorchTitan DCP checkpoints in `_holds_training_checkpoint` via a shared `latest_torchtitan_step_dir` helper by *Summer Yang (Google)* [8a07ac7](https://github.com/radixark/miles/commit/8a07ac7de1447dbc075a88d9a17ffc1e28c348c7)

    Fixes a **torchtitan** resume bug: `--check-weight-update-equal` used to stay enabled after resuming from a `step-N` checkpoint. Half-written saves are ignored.

- Free PyTorch cached memory before the LoRA adapter import's parameter all-gather by *pengdurice* [48441ce](https://github.com/radixark/miles/commit/48441ce4dcad847c8676386f0123da93d1bc40a1)

    Fixes an NCCL OOM seen on all 16 ranks when resuming multi-**LoRA** **Megatron** runs on 16×H200.

- Add `--load-download-range-concurrency` flag to tune S3 byte-range download concurrency on checkpoint resume by *Tao Lin (RadixArk)* [d51bdd7](https://github.com/radixark/miles/commit/d51bdd7e01b5e9cdcc8242ef257ec83767b5208d)

    The number of concurrent ranged GET streams (default 32) is now configurable for `s3://` resume. The flag is rejected for local paths and `gs://`.

- Remove `--save-retain-interval` Megatron checkpoint retention from launch scripts by *Tao Lin (RadixArk)* [9e4afec](https://github.com/radixark/miles/commit/9e4afec8f720f73d1a791dfe8a6fbd505fefc7f3)

    Many launch scripts (DeepSeek, GLM, Qwen3, Joy AI, and the **AMD** scripts) no longer keep periodic checkpoints under the old retention setting. Add the flag back if you rely on retained checkpoints.

- Preinstall S3 and GCS **checkpoint** upload dependencies in all training images by *Tao Lin (RadixArk)* [dab649a](https://github.com/radixark/miles/commit/dab649a25dc70ed1992f8a44567c69bf434edb70)

    Installs `miles[checkpoint-upload]` into the CUDA, Rubin, **ROCm**, TPU and Neuron images and adds import smoke checks. Remote checkpoint upload now works without a runtime `pip install`.

- Load HF config and tokenizer one rank per node at a time in train actor startup by *gutianyu-google* [fcac19c](https://github.com/radixark/miles/commit/fcac19cdebbbdfcd39909349d63b45e570b481ee)

    Shortens **Ray** actor startup on large multi-node jobs that use a local `hf_checkpoint`. Hub-id checkpoints keep the old global turn order.

**Megatron training**

- Fix **Megatron** bridge mode to honor the MoE router-loss flags (`--moe-router-load-balancing-type`, `--moe-z-loss-coeff`) by *EllaNeimanAI21 (AI21 Labs)* [2d591b2](https://github.com/radixark/miles/commit/2d591b265fa86881d5630144b3ac75455b916ac5)

    Explicitly set router-loss flags are now applied in bridge mode, and omitted ones keep the provider's values. Before this fix, bridge-mode MoE training wasn't applying the load-balancing and z-loss settings correctly.

- Fix Megatron bridge-built models to run with `--mtp-num-layers` > 1 and `--mtp-use-repeated-layer`, and log per-depth MTP losses by *Asaf Gardin* [64e4e90](https://github.com/radixark/miles/commit/64e4e903d0a92d403e54c6f6ff2f156ce561ca9c)

    `mtp_loss` is now the mean over depths, and `mtp_loss_depth_N` is logged for each depth, so reported values will shift. CI gates were added, including **AMD** variants.

- Add `--no-moe-permute-fusion` toggle for Megatron and Bridge MoE models, wired into model scripts via `MODEL_ARGS_MOE_PERMUTE_FUSION=0` by *Alexander Zhipa* [ddcf9ff](https://github.com/radixark/miles/commit/ddcf9ffc5ac1057bc0f45c441bf1370db7b0afd5)

    Turns off permute fusion on both the raw **Megatron** and Bridge/**LoRA** paths, which helps isolate a suspicious `grad_norm` or numerical mismatch. Fusion stays on by default.

- Add opt-in `--train-gc-freeze` flag so the Megatron actor calls `gc.freeze()` after init by *Zhichen Zeng (RadixArk)* [43fc1b7](https://github.com/radixark/miles/commit/43fc1b7e1ae493f3cb9c76a587b2394048ebd0f8)

    Should shorten GC pauses in colocated training that offloads often. Off by default.

- Add `--custom-megatron-train-step-log-function-path` hook for custom Megatron train-step logging by *EllaNeimanAI21 (AI21 Labs)* [9866db8](https://github.com/radixark/miles/commit/9866db8691f74d14d27d988a6b3f475cf6abf142)

    An opt-in callback that runs on every rank, for extra **observability** without patching the backend.

- Fix MFU FLOPs sizing for GLM-5.3-Flash by mapping `indexed_attention` layers to full attention by *pengdurice* [d2e1888](https://github.com/radixark/miles/commit/d2e188887d9affc2839031cdc94829ff45e65db8)

    MFU computation used to fail for GLM-5.3-Flash. It now works for both loaded and on-disk configs.

**TPU / torchtitan**

- Add sliding-window attention to the TPU flash attention kernels (torchtitan backend) by *HEJIAN SANG* [09b4017](https://github.com/radixark/miles/commit/09b40176562c1d039a1030725d4b671bd4db6937)

    Adds a Pallas `band_attention` kernel so sliding-window models can train on **torchtitan** on TPU. True on-policy mode on TPU now raises a `ValueError` for sliding-window attention.

- Share packed attention between TorchTitan TPU training and true on-policy via `bind_packed_attention` by *HEJIAN SANG* [1d53581](https://github.com/radixark/miles/commit/1d53581bbc7193b38707a88d9a1735bac8a31a8a)

    Training and true on-policy now share one packed-attention helper. The commit adds MLA-style padding for mismatched Q/K and V widths and fixes the fake-op output shape.

- Cap the torchtitan AllGatherTokenDispatcher buffer with a new `--titan-moe-capacity-factor` and combine via scatter-add by *HEJIAN SANG* [914d4b0](https://github.com/radixark/miles/commit/914d4b003c6f21963c3a4e1c1200da484e4ff2b7)

    Optional cap on EP buffer rows. When the cap is set, tokens from the latest positions are dropped. Combine now uses an fp32 scatter-add. The default (unset) is unchanged.

- Enable FP32 LM head for score-centering on TPU and warn when external engines omit it by *HEJIAN SANG* [395b037](https://github.com/radixark/miles/commit/395b037330a757737b2521d4fed48df8a2dcbe11)

    Adds a `--score-centering` launcher flag. External **SGLang** engines are now checked for `enable_fp32_lm_head`, with an advisory warning if it is missing.

- Add TPU on-policy distillation recipe for Qwen3-4B and wait for OPD teacher health at startup by *HEJIAN SANG* [96a9e09](https://github.com/radixark/miles/commit/96a9e0941b807ed2ad6f319d27dcca17001822fc)

    Enables `--use-opd` on the torchtitan loss path. Startup now polls teacher `/health` for up to 1800s.

- Add multi-slice TPU `tpu-sync` ScriptArgs launcher (`run_multislice_tpu_sync.py`) for TorchTitan trainer and SGLang rollout by *Summer Yang (Google)* [de0f1bd](https://github.com/radixark/miles/commit/de0f1bd69fe1ba2fd5571bd7158eef1f2605ea7b)

    New launcher and docs for running the trainer and engines on separate slices over DCN, with presets and a `--fully-async` option.

- Update the TPU Docker image to a torch 2.14 build of tpu-sync-torch and a torch_tpu wheel that includes upstream ad9aef807 by *HEJIAN SANG* [aa39f1d](https://github.com/radixark/miles/commit/aa39f1daaf6432b8dfc8c91d1db40d6b83ab7e59)

    Fixes an **FSDP2** fused AdamW failure on ranks with empty shards. Rebuild TPU images to pick it up.

- Bump pinned sglang-torchtpu commit in TPU Dockerfile to pick up the tpu-sync receiver by *HEJIAN SANG* [ee10095](https://github.com/radixark/miles/commit/ee10095b76c60ecfc967f78a32f6904d6b591fae)

    TPU images now include the **SGLang** `tpu-sync` receiver. Rebuild to use it.

- Bump the pinned sglang-torchtpu commit in the TPU Dockerfile for BF16 expert loading by *HEJIAN SANG* [a0282a9](https://github.com/radixark/miles/commit/a0282a92301e8bab33a0c67ef8dee144223bfcfb)

    Picks up BF16 expert loading for MoE models in **SGLang** on TPU. Rebuild TPU images.

**Rollout, SGLang and Dynamo**

- Abort managed SGLang rollout requests through the inference controller, not only for Dynamo, by *Jiajun Li (RadixArk)* [3bc377a](https://github.com/radixark/miles/commit/3bc377a49df9fefa77aaaf97fb0424cb12c5ef84)

    **Async**/partial **rollout** aborts now go through `abort_model` for the matching model. Ambiguous or unresolved routers raise a `ValueError`.

- Add Dynamo sidecar admission client with weight-version checks (9/13) by *Zhongdongming Dai (NVIDIA)* [9358ba8](https://github.com/radixark/miles/commit/9358ba8d519731238994880708f068ca2da0fc8c)

    Adds `DynamoServingRegistry`, which re-admits an engine only after it reports the trainer's weight version. The lifecycle wiring landed later in [f8a16f6](https://github.com/radixark/miles/commit/f8a16f6d7f6922daa9c986cab363c7228230b3d5).

- Respect explicit SGLang load-balance policy and allow `over_sampling_batch_size` below `rollout_batch_size` by *Jiajun Li (RadixArk)* [99aa8fb](https://github.com/radixark/miles/commit/99aa8fbe36b136cd307444cd447c2b54cec03f39)

    An explicit `--sglang-load-balance-method` is no longer overridden under attention DP or prefill/decode. Smaller oversampling batches now refill in smaller steps.

- Make the external SGLang engine discovery timeout configurable via `--rollout-external-engine-discovery-timeout` by *gutianyu-google* [52dfdaa](https://github.com/radixark/miles/commit/52dfdaa22ffee71dc2b921e3875ae4cfe631221d)

    The default stays at 600s. Under the RPC worker backend, the effective ceiling is 3600s.

- Add `--inline-media` to carry token-space multimodal media as base64 data URLs instead of shared paths by *Linyu Wu* [b73dcb2](https://github.com/radixark/miles/commit/b73dcb251a482d03e5c89e1ce683c40e71611e7b)

    Removes the need for a shared filesystem in distributed and K8s VLM **rollout**, at the cost of larger requests and samples.

- Keep malformed tool-call messages in the stored Inkling turn by *Nhckdvrl* [5d46476](https://github.com/radixark/miles/commit/5d464765ab67f9f034d438b7fc947a639e543618)

    Malformed tool calls are now stored, which keeps **TITO** token merging consistent with the sampled tokens in multi-turn **agent** rollout.

- Reinstall flash-attn-4 (4.0.0b37) in the Docker image after the SGLang v1.0.0 base dropped it by *lihancom-mt (Meta)* [10f63bf](https://github.com/radixark/miles/commit/10f63bfa88d10d732339784d14e2ecca1fed9bc6)

    Without this, **FSDP2** `flash_attention_4`, the Inkling attention ops and the Qwen3.5 vision tower on Blackwell would fail to import or train.

**Distributed infrastructure (Ray / workers / K8s)**

- Refactor worker manager into a backend-neutral `WorkerManager` core behind a `WorkerRuntime` interface by *Peng Zhang* [4f76aba](https://github.com/radixark/miles/commit/4f76aba6e13fcba861d069568efd19b4e905c4d7)

    The refactor is meant to preserve behavior, but long-running deployments should verify **fault tolerance** and liveness-driven teardown. `PortAllocator.alloc` now takes a probe callable.

- Extract backend-neutral ManagerWorkerProvider, ManagerCellOperations and ManagerBackendCapability for sharing with Monarch by *Peng Zhang* [186b04f](https://github.com/radixark/miles/commit/186b04f30afd09e9992d07489e5b341c0bd777a7)

    `RayWorkerManagerClient` replaces `RayWorkerProvider` and `RayCellOperations`. Behavior should be unchanged for **Ray** users.

- Let reconcile `key_map` return a set of parent keys so one object can belong to several parents by *Jiajun Li (RadixArk)* [4998bbe](https://github.com/radixark/miles/commit/4998bbe87cfd6486f2567a9422c4b27b1f3e4708)

    The `key_map` return type changes to `frozenset[ParentKey]`, so out-of-tree `ReconcileLoop` users must update.

- Pass Ray token auth settings to ssh-joined workers and document Ray token authentication by *Tao Lin (RadixArk)* [1f72154](https://github.com/radixark/miles/commit/1f721549802b8cf90ec370fe3e8af329e2d47b75)

    `--join-ray-workers` can now join a **Ray** head that requires token auth. Setting `RAY_AUTH_TOKEN` inline is rejected.

**Examples and CI security**

- Add experimental Beam SWE training example through OpenEnv, with data prep, rollout agent, launcher and tests by *Andy Ye (RadixArk)* [46c3f3a](https://github.com/radixark/miles/commit/46c3f3ad4044f2cde102c075e1a343434f37c59c)

    Agentic SWE-Gym **rollout** example with LoRA (48×H200) and full-parameter (B300) recipes. The README notes that the recorded mypy scores are inflated.

- Let the Harbor example launcher run on an external **Ray** cluster, with resumable model download and `--extra-args` by *Tao Lin (RadixArk)* [1e4eccd](https://github.com/radixark/miles/commit/1e4eccd49983798e9506b969171674f6d27be81b)

    With `MILES_SCRIPT_EXTERNAL_RAY=1`, the launcher no longer kills Ray daemons on clusters it didn't start.

- Scope CI workflow credentials, pin commits used for tests and releases, and tighten CODEOWNERS by *HEJIAN SANG* [6efe7ae](https://github.com/radixark/miles/commit/6efe7ae9e8d17f226f066405bfe71d932b5f86d2)

    Replaces `secrets: inherit` with explicit secrets and stops persisting git credentials. This also touches `pr-test-rocm.yml`.

- Run publishing, release and Neon CI jobs in GitHub deployment environments, and harden workflow inputs by *HEJIAN SANG* [a89c10b](https://github.com/radixark/miles/commit/a89c10b4e2a2523f5c53c878c4f72b00e76fe61c)

    Maintainers must make sure the `release`, `publish` and `neon` environments exist and have reviewers. Neon access now requires the maintain or admin role.

- Restrict the `/run-lint` CI slash command to write users on open same-repo PR branches by *HEJIAN SANG* [7780d4a](https://github.com/radixark/miles/commit/7780d4afbb6b50a4ec465a0b027cbc5efb826753)

    Fork contributors must now run `pre-commit run --all-files` locally.

### 🟢 Low Priority

- Add TPU v7x Qwen3-4B math RL example (sync and fully async GRPO with **TIS**) and an `epoch` launcher recipe by *HEJIAN SANG* [6a304fe](https://github.com/radixark/miles/commit/6a304fee62123f5ae8fa467aab260170cd75c040)

    Mostly docs. The example reports similar AIME 2024 accuracy (about 0.48–0.49) for sync and fully async GRPO with TIS. The larger-model figures are an unfinished snapshot.

- Add Kimi-K3 4-layer NVFP4 W4A16 Megatron E2E test with DSPARK speculative decoding by *Ziang Li (University of Michigan)* [6f1a779](https://github.com/radixark/miles/commit/6f1a779b2a9df7b8198e4329e3f6bb5f000c51bc)

    B200 CI coverage for **NVFP4** fake-QAT, **R3**, the **router** and packed weight broadcast. Test-only.

- Add on-policy distillation (**OPD**) smoke row `qwen3_4b+opd` to TPU CI by *HEJIAN SANG* [a1591d6](https://github.com/radixark/miles/commit/a1591d6ac4234c3b7c56a38f97168a4fe8a29d32)

    CI-only. The smoke test now fails if the engine or the teacher dies before training finishes.

- Add e2e test verifying DP-aware routing on an attention-DP SGLang engine by *Jiajun Li (RadixArk)* [b85e101](https://github.com/radixark/miles/commit/b85e101958d7de7cf7bedf137a31d601adcdda6f)

    Test-only. Guards **router** `round_robin` routing across attention-DP ranks.

- Enable `--enable-witness` on the fault-tolerance e2e no-failure baseline so baseline and target train the same rows by *Jiajun Li (RadixArk)* [daa739a](https://github.com/radixark/miles/commit/daa739af0fe31a6f28aa5c503161f274d36e7d85)

    Makes the **fault tolerance** e2e comparison more reliable. Test-only.

- Fix Megatron checkpoint init test fixtures for per-node HF checkpoint loading by *Yueming Yuan* [dac8497](https://github.com/radixark/miles/commit/dac84975df4c035bd08b12c1e6b3458a6c498b04)

    Test-only fixture update.

- Seed test `_make_args` in `tests/fast/test_train.py` from shared `parser_defaults` by *Jiajun Li (RadixArk)* [1df0289](https://github.com/radixark/miles/commit/1df0289f1700dc9b067f37435929877ebb757988)

    Test-only refactor that reduces fixture drift.

- Add an autouse `isolated_timer` fixture so every test gets fresh Timer singleton state by *Jiajun Li (RadixArk)* [de6e11f](https://github.com/radixark/miles/commit/de6e11fefe7fc8573b32b2073dcfec11e46be12a)

    Test-only. Reduces flaky leakage between tests.

- Add a boolean sweep candidate to the SGLang server-args test for custom-typed arguments by *Jiajun Li (RadixArk)* [95743c3](https://github.com/radixark/miles/commit/95743c38a416d39bc176cc91c39856f6f51d78bc)

    Test-only coverage increase.

- Update test snapshots to record sglang-miles' unset strict-thinking and a2a defaults by *Jiajun Li (RadixArk)* [6595fb7](https://github.com/radixark/miles/commit/6595fb7badfcaea427b6aff9a60186d2fa72b366)

    Snapshot-only update. No runtime change.

- Skip the SGLang rust extension build when syncing sglang-miles in the ROCm CI by *Jiajun Li (RadixArk)* [94d2a39](https://github.com/radixark/miles/commit/94d2a399d9ef8db809ae92374177ad7c5085b4b2)

    **ROCm** CI only. Makes the AMD CI image's SGLang sync more reliable.

- Harden the `/run-lint` slash-command CI workflow so it rejects commands posted before the PR head by *HEJIAN SANG* [03a37e2](https://github.com/radixark/miles/commit/03a37e296fd87619dcdc5a224d7fe212638d37c9)

    Contributor CI only. Stale commands can no longer push lint fixes onto rewound branches.

- Add a read-only checker script and runbook for moving the CI App key into protected environments by *HEJIAN SANG* [47b850b](https://github.com/radixark/miles/commit/47b850bf7f5d06b1675fc22e92d9f0e9417e72e4)

    CI/release hygiene only. A repository admin still has to change the GitHub settings by hand.

## Newly Submitted Issues

All 16 issues are user reports or requests and were still open at collection time. A report is not a confirmed regression, and none of these issues has a fix on `main` yet.

**Reported training-correctness bugs on resume and restart.** Most of these reports say they were found by a formal-verification agent and reviewed by a human, and they include CPU reproductions. Maintainers have not confirmed them.

- [#5366](https://github.com/radixark/miles/issues/5366) (open): On **Megatron**, resuming a full-model checkpoint with `--no-load-optim` reportedly rebuilds the LR scheduler at `iteration * global_batch_size`. That leaves out the checkpoint's own rollout and the steps-per-rollout factor. With non-constant schedules, warmup and decay would replay. The reporter says shipped recipes all use a constant LR and are unaffected.
- [#5367](https://github.com/radixark/miles/issues/5367) (open): On **FSDP** with `--no-load-optim`, the first optimizer step after a resume reportedly uses the schedule's step-0 LR. With warmup that means lr=0; with cosine decay it means peak LR. The default constant schedule is unaffected.
- [#5418](https://github.com/radixark/miles/issues/5418) (open): With `--ref-update-interval`, the KL reference reportedly reverts to `--ref-load` for up to N rollouts after a resume, on both Megatron and FSDP. The report includes a GPU run where KL loss was about 4–9× higher than in the uninterrupted run.
- [#5419](https://github.com/radixark/miles/issues/5419) (open): In `train_async.py`, `--keep-old-actor` reportedly scores `old_log_probs` with the wrong weights when `--update-weights-interval` > 1, and on the first step after a resume. On those steps the PPO ratio is 1, so the off-policy correction is silently skipped.
- [#5420](https://github.com/radixark/miles/issues/5420) (open): For Megatron **LoRA** runs resumed with `--lora-adapter-path` and KL enabled, the reference model reportedly includes the trained adapter. KL would then anchor to the resumed policy instead of the base model. Shipped LoRA recipes run with KL off.

**Reported algorithm, numerics and rollout-correctness bugs**

- [#5416](https://github.com/radixark/miles/issues/5416) (open): The `--true-on-policy` launcher always adds `--recompute-logprobs-via-prefill`. The report says SGLang's prefill log-probs ignore temperature, so with `--rollout-temperature` ≠ 1 every response token would mismatch and IS/**TIS** ratios would be corrupted. Shipped scripts use T=1.
- [#5417](https://github.com/radixark/miles/issues/5417) (open): **R3** (rollout routing replay) reportedly does nothing for GLM-4.7-Flash on the FSDP backend with the pinned transformers 5.19, because the hooked method is never called. Training would then silently route tokens with its own top-k, and the CI test would pass without checking anything.
- [#5368](https://github.com/radixark/miles/issues/5368) (open): `--tis-batch-normalize` reportedly normalizes IS weights per micro-batch and per DP rank, not across the batch as documented. The reporter estimates the gradient effect is small (about 1% in realistic cases) and offers either a docs fix or step-level normalization.
- [#5397](https://github.com/radixark/miles/issues/5397) (open): Tinker losses are reportedly divided by `global_batch_size` outside multi-LoRA. That would scale down gradients for full-parameter Tinker `forward_backward`.
- [#5370](https://github.com/radixark/miles/issues/5370) (open): The `rm_type: gpqa` scorer reportedly gives full credit to hedged answers after a keyword (for example, "Answer: B or C"). In shipped configs this affects GPQA eval scores, not training.
- [#5369](https://github.com/radixark/miles/issues/5369) (open): The Triton RoPE kernel (`miles/kernels/position/rope.py`) reportedly uses int32 row offsets that overflow at 2^31 elements. That would leave rows unrotated and write out of bounds. It affects only DeepSeek-V4.1 long-context runs at low TP without CP; shipped configs are about 128× below the threshold. A similar pattern is suspected in `mhc.py`.

**Security reports.** These three reports come from the same reporter, were verified only by reading the code, and have not been tested against a live deployment. Maintainers have not confirmed them.

- [#5411](https://github.com/radixark/miles/issues/5411) (open): The worker RPC server reportedly binds `0.0.0.0`, and its boot-UUID check runs only when the client sends the header. Any cluster peer could then call exposed RPCs such as `kill_self` or the fault-injection hooks. The reporter rates it CVSS 8.8 for adjacent-network attackers.
- [#5412](https://github.com/radixark/miles/issues/5412) (open): The Tinker gateway reportedly decompresses zstd request bodies with no output cap, which would allow a decompression-bomb memory DoS. The API-key check reportedly accepts any non-empty value.
- [#5413](https://github.com/radixark/miles/issues/5413) (open): The Miles router's worker-management endpoints (`/add_worker`, `/workers`, and others) reportedly have no authentication. That could allow SSRF, theft of forwarded credentials, and redirection of inference traffic to an attacker-registered worker.

**Performance report**

- [#5434](https://github.com/radixark/miles/issues/5434) (open): Decoding large `/generate` replies with per-token logprob lists reportedly triggers Python garbage collection on the rollout event loop. In a synthetic 160k-token test this added about 12 ms per decode, 29–42% of decode time. The reporter suggests requesting flat arrays and did not measure real rollouts.

**Feature requests and RFCs**

- [#5327](https://github.com/radixark/miles/issues/5327) (open): RFC for an opt-in mode in the FSDP backend (`--no-fsdp-shard` + `--use-actgra`) for full-parameter MoE RL without sharding. It combines low-rank gradient projection with a 4-bit stochastic-rounding remainder. The authors report fitting full-parameter RL of Qwen3.5-35B-A3B on a single 141 GB GPU and propose splitting the work into four PRs.
- [#5330](https://github.com/radixark/miles/issues/5330) (open): Request to temporarily reuse idle trainer GPUs as inference replicas during evaluation in synchronous separated training, without changing the total GPU allocation.
- [#5360](https://github.com/radixark/miles/issues/5360) (open): Proposal to add a `tpu-sync` smoke row to TPU CI. Option A is a single-host loopback test with no extra quota; option B is a multi-slice JobSet. It depends on related open PRs.

## Stats
- **Total Commits**: 85
- **Analyzed Commits**: 85
- **Active Contributors**: 20
- **Files Changed**: 1095 (sum of per-commit file counts)
- **Training-Specific Commits**: 36 (42.4% of total)
- **New Issues**: 16 (16 open, 0 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
