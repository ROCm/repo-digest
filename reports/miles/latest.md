# miles Weekly Digest - 2026-12-10

## Summary
The highest-impact work this week went into MoE **R3** routing-replay correctness: decode-time routes now survive **retract** turns, tool observations at the end of a turn get padded replay rows, and an experimental routing replay forcing mode was added. Two default-behavior changes reduce Megatron training compute: zero-gradient samples are skipped, and the redundant actor forward-only pass is skipped by default. Other notable work covers TPU **torchtitan** (expert parallelism and host AdamW, about 40–48% faster training phases as reported), **LoRA** resume and BF16 stochastic-rounding fixes, and Kubernetes/Mooncake **fault tolerance**. Ten new issues came in. Seven are still open, including user reports of int32 overflow in the QSA Triton kernels on long sequences (T > 92,681) and of `--log-correct-samples` crashing at DP > 1. These are reported problems; none is a confirmed regression.

Source: [radixark/miles](https://github.com/radixark/miles), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-03T23:22:18Z through 2026-12-10T23:22:18Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

- Preserve decode-time **R3** routing across retract turns by always requesting only new rows by *Jiajun Li (RadixArk)* [22de66f](https://github.com/radixark/miles/commit/22de66fe8db743394708bd49879035460de06ff8)

    The `uses_addition_r3` gate is removed, so `routed_experts_start_len` is now sent in every `--pause-generation-mode`, including `retract`. Earlier turns keep the routes they were decoded with instead of routes recomputed at re-prefill, and the very large full-payload responses go away. Tokens of a turn retracted mid-decode still replay routes recomputed at its re-prefill, and a validation warning now says so. This affects **SGLang** session-server runs using `--use-rollout-routing-replay`.

- Add experimental routing replay forcing (`--use-rollout-routing-replay-forcing`) for session-server **R3** by *xjk* [9db9f7d](https://github.com/radixark/miles/commit/9db9f7d8e40211d2c69aca44faad6f4b334e9b28)

    This is opt-in and requires session server v1. Each engine holds a session's first-computed MoE routes and reuses them when tokens are recomputed, so the KV the engine builds matches what the trainer replays. Constraints:
    - A session must stay on one engine (`--router sglang` with `manual`/`consistent_hashing`).
    - Refused turns drop their group.
    - Held routes take host memory on every TP rank, with LRU eviction.
    - Engines without the `routed_experts_forcing` capability fail at `mark_weights_ready`.

    The limits are tracked in [#5150](https://github.com/radixark/miles/issues/5150).

- Pad **R3** replay rows for a final tool observation that no forward ran, in multi-turn **rollout** by *andreas-inherent (Inherent Laboratories)* [7b97547](https://github.com/radixark/miles/commit/7b975473b98bca3db86ec6b39d88b46b91da39e9)

    When a rollout ended right after a tool call, the observation tokens had no replay rows. They now get -1 padded rows for `rollout_routed_experts`/`rollout_indexer_topk`, and the next incremental fetch overwrites the padding. The **output store** plan raises `StorePlanError` if a forward would skip unforwarded rows. This fixes a training-correctness gap for **agent** workflows on MoE models.

- Leave zero-gradient samples (no loss tokens or zero advantage) out of training, with an optional `--score-untrained-samples` flag by *Yueming Yuan* [24becb8](https://github.com/radixark/miles/commit/24becb851ee8eef0ae4050ad0c7da5610b6d3d3d)

    The DP schedule now drops rows whose loss is identically zero, which cuts wasted **Megatron** compute under `--use-dynamic-batch-size`. Per-rollout metric means and token counts now cover only trained rows, so expect changed denominators in **GRPO**/**async** dashboards. `--score-untrained-samples` scores the dropped rows forward-only to keep the log-prob metrics complete. It has several restrictions: no PP, critic/**PPO**, or replay.

- Skip the **Megatron** actor's forward-only pass by default when it is redundant (`--no-skip-actor-forward-only` to opt out) by *Yueming Yuan* [e766ab2](https://github.com/radixark/miles/commit/e766ab2c7b52b9fc0a934504c543a61c856cd037)

    `--skip-actor-forward-only` is now tri-state. When unset, the pass is skipped automatically for single-step `policy_loss` runs with no option that reads the pass. It is kept for KL, multi-step, `multi_lora`, custom hooks and similar setups. This changes default training behavior: the log-ratio is exactly 0 when the pass is skipped, which affects `rollout/log_probs` and **TIS**/mismatch metrics. Users who rely on those metrics should pass `--no-skip-actor-forward-only`.

- Add expert parallelism to the **torchtitan** trainer on TPU with a static-shape all-gather token dispatcher by *HEJIAN SANG* [a930e20](https://github.com/radixark/miles/commit/a930e20a51576797e344e049195269f70b717e94)

    A new `AllGatherTokenDispatcher` lets TPU fullgraph compiles run MoE with EP. `--expert-model-parallel-size` must be 1 or the trainer's total rank count. It is refused on platforms without `grouped_mm` and in `--true-on-policy-mode`. The weight-sync path now checks that each rank holds whole experts, to stay consistent with **SGLang** EP ranks.

- Add TPU-only `--titan-params-on-device`: fp32 params and grads stay in HBM while AdamW runs on the host by *HEJIAN SANG* [aaf8129](https://github.com/radixark/miles/commit/aaf81294617aaedf1074d0ddd24e8587fe1c11f3)

    A new `HostAdamW` path in **torchtitan** cuts the reported training phase from 268 s to 140 s on Qwen3-30B-A3B (about 40% on Qwen3.8-27B). It cannot be combined with `--stream-optimizer-state-to-disk`, `--offload-train`, or a KL reference model. The Qwen3-30B-A3B and Qwen3.8-27B TPU launchers now enable it by default.

- Wire **Megatron** chunked optimizer-state offload lifecycle hooks into the train, save, load and offload paths by *Ziang Li (University of Michigan)* [c6facb7](https://github.com/radixark/miles/commit/c6facb7b8aa984e9f8b83488ac867b2e74f11ce5)

    `--chunked-optimizer-state-offload` is now usable in long-running colocated RL, with a lower GPU memory footprint. **Checkpoint** and weight-sync paths synchronize the offloaded state. Breaking: configs that combine chunked offload with `--enable-witness` or `--stream-optimizer-state-to-disk` now fail validation.

- Optimize fused **NVFP4** fake-QAT QDQ kernels and integration overhead by *Ziang Li (University of Michigan)* [e0b7692](https://github.com/radixark/miles/commit/e0b7692e7f777ead5b784310bc03b0f0db3fbbc2)

    This is a **performance** rework of the CUTLASS QDQ kernels: full occupancy at 32 regs/thread, cache-hinted vector I/O, and a bit-exact FMA divide-by-6. A direct FP4→BF16 convert is used on **CUDA** 13.2+. Numerics are intended to stay bit-exact, but long QAT runs are worth re-validating.

- Fix **LoRA** resume so rollout state and the published weight version are restored from the adapter's own save by *Nan Jiang* [5cacd73](https://github.com/radixark/miles/commit/5cacd735f94e52405d49effe10e0d57f42059fbf)

    Rollout state is now restored from `{save}/iter_N/adapter` instead of the frozen base `--load`. The **torchtitan** actor persists `weight_version`, which keeps **async** sample and policy versions consistent after a restart. `LoraCheckpoint.save` now requires `weight_version`. Adapters saved before this change fall back to the old behavior.

- Fix **LoRA** adapter saves and resume to keep BF16 stochastic rounding, including with partial CPU offload by *Nan Jiang* [c791e2d](https://github.com/radixark/miles/commit/c791e2d1633b879f0566880528ffaba6a14a8888)

    Valid adapter **checkpoint** saves failed the export check under stochastic rounding. The new `matches_master` check accepts them. Resume on hybrid-device optimizers now resolves the optimizer step correctly, which keeps the Philox stream right. A related medium-priority change extends this to MultiLoRA slots ([27a7966](https://github.com/radixark/miles/commit/27a796648d27abcf094755a3ed8a33c8f6ed5f42)).

- Add native shared-outer routed-expert **LoRA** for DeepSeek-V4.1 and reject partial exclusions of wildcard LoRA targets by *Nan Jiang* [7a84978](https://github.com/radixark/miles/commit/7a8497889cdfdca3c898f1fc869c91582fb6cad1)

    The opt-in `--experts-shared-outer-loras` adapts `ffn.experts.*.w1/w2/w3` on **Megatron**. Stricter validation may break existing configs: gate/up/down must be selected together, numeric expert indices are rejected, and partial `--exclude-modules` matches now assert. Serving the expert targets depends on **SGLang** MoE LoRA support.

- Bump the Tinker SDK pin to 0.39.2 and add `kind="inflight"` sampling with in-place **LoRA** adapter upserts by *Yueming Yuan* [5e2ea0c](https://github.com/radixark/miles/commit/5e2ea0c77188be2d66b48fd86ca4d28c15f11849)

    Breaking: the gateway now accepts only `tinker==0.39.2` clients, so update both server and client. Inflight saves replace each model's adapter in place on the **SGLang** engines. Running generations then switch weights mid-sequence, so samples become off-policy but the prefix cache is kept. This requires engines without pipeline parallelism.

### 🟡 Medium Priority

**Training backends and correctness**
- Mark replicated `Glm5NextKDA` parameters for TP gradient averaging by *Fuyuan Bie* [67a2a14](https://github.com/radixark/miles/commit/67a2a14040e9f07be01f35916f93016a48fcf4e9)

    This prevents replica drift across TP ranks in GLM-5-Next **Megatron** training. It addresses the concern in [#5146](https://github.com/radixark/miles/issues/5146).

- Make **MultiLoRA** slots honor BF16 stochastic rounding in the optimizer copy-back and adapter export check by *Nan Jiang* [27a7966](https://github.com/radixark/miles/commit/27a796648d27abcf094755a3ed8a33c8f6ed5f42)

    Multi-adapter slots no longer fall back to round-to-nearest. This improves low-precision numerical stability for `--bf16` multi-adapter training.

- Support built-in **TIS** (`--use-tis`) on padded microbatches in the static-shape (TPU) response-layout loss path by *HEJIAN SANG* [226d224](https://github.com/radixark/miles/commit/226d22408932c5dbccc6f13edcdaa0bec9e8ba48)

    `--use-tis` was previously refused on this layout. Now only `--custom-tis-function-path` is rejected there. The dynamic-shape path should be numerically unchanged.

- Finalize the **Megatron** async **checkpoint** save on all ranks before the post-save hook by *Yueming Yuan* [24e5c89](https://github.com/radixark/miles/commit/24e5c893c5228266d4a19f3ac8661ed3afdf3033)

    Previously only rank 0 ran the collective finalize when `custom_megatron_post_save_hook_path` was set, which could hang or desync multi-rank jobs.

- Auto-disable `--check-weight-update-equal` when a trainer resumes from a training **checkpoint** by *HEJIAN SANG* [50268a8](https://github.com/radixark/miles/commit/50268a81a0a086ebd0dd2b650fbb0b9b3d3416a2)

    This avoids false failures on resume. In **multi-policy** setups, one resumed policy disables the check for all trainers. Colocated **LoRA** sync also stops resending frozen base weights once the check is off.

- Release the trained rollout in the background in `train_async`, overlapping it with the weight update by *alisachen-google (Google)* [eeff042](https://github.com/radixark/miles/commit/eeff042b41e91243a815320e44dc720f1c844587)

    This removes seconds-to-tens-of-seconds stalls under fully-**async** producers. `settle_release()` keeps **checkpoint** and shutdown ordering correct.

- Add `--offload-train-retain-host-backup` to keep the pinned host buffer across **Megatron** train offloads by *Zhichen Zeng (RadixArk)* [a2ff031](https://github.com/radixark/miles/commit/a2ff03127d405dd6bbba614a4a213834862ec026)

    This opt-in flag should speed up offload/onload. The cost is pinned host RAM equal to the trainer state for the whole run.

- Forward cross-entropy loss fusion settings to Megatron-Bridge-built models by *Asaf Gardin* [b8a4a14](https://github.com/radixark/miles/commit/b8a4a14ac65da6be6725bf504d0e724a4c74d3e8)

    With `linear` fusion, MTP layers no longer materialize fp32 logits, which saves memory for `--enable-mtp-training`.

**Weight sync and TPU topology**
- Allow `broadcast_packed` weight transfer for every non-colocated backend, not only **Megatron** by *Zhichen Zeng (RadixArk)* [a53848c](https://github.com/radixark/miles/commit/a53848ce0d3e5e4667ab04437f273f97632464f9)

    Disaggregated **FSDP2** runs can now use one NCCL broadcast per bucket. This depends on **SGLang** mixed-dtype bucket support, and the error text changed.

- Fix colocated **CUDA** IPC weight updates by allocating weight buckets outside expandable segments by *Jiajun Li (RadixArk)* [2fa86de](https://github.com/radixark/miles/commit/2fa86de9628e081f24060c4cf0df8cbf889a9cf1)

    This fixes weight sync to engines in a different PID namespace, such as separate k8s pods. **ROCm**: the fix does not apply on torch < 2.12, as in the ROCm image.

- Let TPU ICI weight sync feed multiple rollout engines of any size from the trainer by *HEJIAN SANG* [673921b](https://github.com/radixark/miles/commit/673921bcf7395c9ce2c9177da834dc6007dea085)

    Engine and trainer sizes no longer have to match. MoE models still need `--sglang-ep-size` equal to the trainer rank count, and this is now validated.

- Route HSDP expert weights to the matching engine EP rank during ICI weight sync in **torchtitan** by *gutianyu-google* [06c7b69](https://github.com/radixark/miles/commit/06c7b6910c998e3d69227aefa639eeb2052466e6)

    Validation is stricter, so some previously accepted HSDP/EP configs now fail fast instead of leaving experts stale.

- [TPU] Replace scatter ops in the **torchtitan** `AllGatherTokenDispatcher` with row gathers by *HEJIAN SANG* [3c351bf](https://github.com/radixark/miles/commit/3c351bf62a116d19d9d7f51d1e1fc6b4d7515af7)

    Expected to improve TPU MoE **performance**. The change also masks NaNs before the score multiply and sums in fp32.

- Support multi-host shared TPU slices: order **Ray** placement-group bundles by `MILES_RAY_NODE_RANK` and validate host/device at slice join by *gutianyu-google* [ac6965d](https://github.com/radixark/miles/commit/ac6965df14b3078dfe57d49295aeedfbc88aba85)

    Misplaced ranks now raise clear errors instead of hanging. The trainer also stops overwriting `LOCAL_RANK`.

- Bump the pinned sglang-torchtpu commit in the TPU Dockerfile for the ICI sender choice by *HEJIAN SANG* [a3bbb4c](https://github.com/radixark/miles/commit/a3bbb4c263b20e8de57d99e5460f9c7e7121bd7f)

    Rebuild the TPU image to pick up the new ICI sender behavior.

**Rollout, sessions, and routing**
- Add opt-in `--session-fit-max-seq-len` so the v2 session server fits each agentic turn to `max_seq_len` by *Asaf Gardin* [68f6c66](https://github.com/radixark/miles/commit/68f6c66783807294ee35e9ebb774726f2dea4551)

    Turns with no room left get an OpenAI-style 400 before reaching **SGLang**, so **agent** harnesses can stop cleanly at the limit.

- Recognize **SGLang** aborts via the `meta_info` finish type, not just OpenAI `finish_reason` by *Jiajun Li (RadixArk)* [d3d012c](https://github.com/radixark/miles/commit/d3d012c12b4aa01599d1a927245ae8dc30c095ba)

    This keeps aborted partial generations (for example Kimi-K3 `server_interrupted`) out of training data, and it avoids spurious `StorePlanError`s.

- Propagate per-group `request_priority` from `Sample` to **SGLang** requests across rollout paths by *Nan Jiang* [a860354](https://github.com/radixark/miles/commit/a86035488d5a4b2fb7a7d3bbd461b70902b71230)

    This is opt-in per-group scheduling priority, and it requires SGLang priority scheduling to be enabled.

- Stop forcing SGLang custom all-reduce v2 off for colocated multi-GPU engines, and document the Hopper fusion flag by *Zhichen Zeng (RadixArk)* [0d2e70c](https://github.com/radixark/miles/commit/0d2e70cdd0d70ccb0a64ebb27c3d3316a6ddf6e3)

    Colocated TP>1 **rollout** engines now use custom all-reduce v2 again, so check stability after upgrading. In the commit's benchmark on H200, the documented flag cut a Qwen3.8-27B TP4 rollout from 66.5 s to 60.0 s.

- Launch Dynamo sidecars alongside Miles-managed SGLang engines (7/13) by *Zhongdongming Dai (NVIDIA)* [61557bd](https://github.com/radixark/miles/commit/61557bd17ba768440763b192a7fd2a7e991b7e8d)

    Opt-in and active only when `dynamo_config` is set. Sidecar env is now sent as a delta across **Ray** nodes.

- Assemble native incremental Dynamo generation responses into complete results (6/13) by *Zhongdongming Dai (NVIDIA)* [996f19c](https://github.com/radixark/miles/commit/996f19c1d5edf1a10c9094ec7d2e3667d30dbbd2)

    The Dynamo **router** path now requires `return_logprob=True`. `request_timeout_seconds` now defaults to no total deadline instead of 600 s.

- Add timers for host phases around a rollout batch (data fetch/prepare, convert/store train data) by *gutianyu-google* [3809ad6](https://github.com/radixark/miles/commit/3809ad6e8316e73d9ab1b329cfb1c9981152c15f)

    New `perf/rollout_data_*` metrics improve **observability**. The executor timers are visible only on the **dashboard**.

**Fault tolerance and the Mooncake object store**
- Require `--mooncake-replica-num` of at least 2 when trainer **fault tolerance** runs on the Mooncake store by *Jiajun Li (RadixArk)* [27d0381](https://github.com/radixark/miles/commit/27d0381bccdf4c140aa7b16a2d5abeb0de54a20f)

    **Breaking configuration**: Kubernetes deployments using `--ft-components train` with the default single replica now fail at startup.

- Retry Mooncake object store transfers for up to 120 s after a segment dies by *Jiajun Li (RadixArk)* [39f7c42](https://github.com/radixark/miles/commit/39f7c42342db6a68f7485c82958d751a019be063), *Yueming Yuan* [f999a3d](https://github.com/radixark/miles/commit/f999a3d082e71f6798a016d4dda6f5f52628e02c)

    Puts now retry regardless of replica count, and replicated reads get time to fail over. Together these make recovery after a trainer kill more reliable.

- Fix the mini FT controller re-suspending auto-resuming cells, and start the retry deadline at the first failure by *Jiajun Li (RadixArk)* [ddf3bd1](https://github.com/radixark/miles/commit/ddf3bd1b06422093479aee7c4055fca357da5a48)

    Pods that are still starting are no longer deleted. Transfers that block on a vanished peer still get their failover retry.

- Fix the colocate guard to compare `--num-gpus-per-node`, and make `run_qwen3_4b` `--ref-load` the converted **checkpoint** by *Jiajun Li (RadixArk)* [b3cbc6e](https://github.com/radixark/miles/commit/b3cbc6ec33b897cf480aaf276a41b9b4de1a8b36)

    Resumes are no longer mistaken for rollout 0 of the converted weights.

**Kubernetes, launcher, and Ray/k8s parity**
- Enable `--use-output-store` (Mooncake) under `--cluster-backend kubernetes` via a pod-IP reachable host by *Jiajun Li (RadixArk)* [1cc8b88](https://github.com/radixark/miles/commit/1cc8b8818a040b1fb19e1614d5a637ea9a77876c)

    The **output store** now works on k8s. Custom launch-context callers must supply `reachable_host`.

- Strip brackets from IPv6 `MILES_HOST_IP` overrides and document Kubernetes Mooncake store config by *Jiajun Li (RadixArk)* [c8ccfc5](https://github.com/radixark/miles/commit/c8ccfc541a95695edd2c9863e051357763064baa)

    On k8s, `protocol`/`metadata_server` must be set in `--mooncake-store-init-kwargs`.

- Add the `infra.rdmaResource` Helm option so GPU pool pods request RDMA devices by *Jiajun Li (RadixArk)* [cf6d5d5](https://github.com/radixark/miles/commit/cf6d5d54a9b0d864d1697d5deee6e58abed55a2c)

    Without it, RDMA weight transfer cannot start in pods. The default is empty, so existing pods are unchanged.

- Fix the k8s Helm launcher so each worker pod gets the same `OMP_NUM_THREADS` that **Ray** gives its actor by *Jiajun Li (RadixArk)* [c4c393f](https://github.com/radixark/miles/commit/c4c393fa010c5f44c19e682c024923a0fbae53c6)

    This avoids CPU oversubscription on Kubernetes.

- Stringify Helm pool resource quantities so `helm upgrade` stops rewriting unchanged pools, and re-enable the **hot restart** e2e tests on k8s by *Jiajun Li (RadixArk)* [4369428](https://github.com/radixark/miles/commit/4369428529e66a8fca34e07afe920118768280f1)

    Hot restarts and upgrades no longer churn unchanged LeaderWorkerSet pools.

- Add `extra_python_paths` to the launcher (Ray and Helm) by *Jiajun Li (RadixArk)* [c1fc61c](https://github.com/radixark/miles/commit/c1fc61c1c5069fc2e9e1dc5463997885de1435bd)

    Scripts that set `PYTHONPATH` via `extra_env_vars` should switch to the new argument.

- Add `command_env_vars=` to the command-utils exec/convert APIs by *Jiajun Li (RadixArk)* [1957e87](https://github.com/radixark/miles/commit/1957e87ff0ffbf764c48397453f4078321e81ae2)

    Env vars set through `os.environ` never reached k8s pods or remote Ray nodes. Callers that relied on that should move to this parameter.

- Pass `NCCL_NVLS_ENABLE` via `extra_env_vars` and give layer-sliced model variants their own types by *Jiajun Li (RadixArk)* [d39d4a1](https://github.com/radixark/miles/commit/d39d4a13f9d91ac4728eeaeb3990c1a7864c6c07)

    Custom launchers that export `NCCL_NVLS_ENABLE` or `MODEL_ARGS_*` should migrate. **ROCm/AMD**: the AMD launchers now set `NCCL_NVLS_ENABLE=0` through `extra_env_vars`.

- Add cluster-backend parity rules and a `backend-parity` lint by *Jiajun Li (RadixArk)* [02536db](https://github.com/radixark/miles/commit/02536dbe93e6059a59623cfc749153385655e0b4)

    `run_mcore_fsdp.py` no longer probes `nvidia-smi` for `NCCL_NVLS_ENABLE`. **ROCm/AMD**: the AMD launchers keep their setup, now marked as Ray-only exemptions.

- Run the **Ray** cluster backend on the Kubernetes CI runner; the workbench chart gets `/dev/shm` and RDMA when it holds GPUs by *Jiajun Li (RadixArk)* [b054a30](https://github.com/radixark/miles/commit/b054a306d73a28d4e9484c9e426aca63437edae8)

    GPU workbenches get the shared memory NCCL needs, and Mooncake uses RDMA instead of silently falling back to TCP.

- Scope Kubernetes CI cleanup to the runner and stop cancelled jobs from leaking Helm releases by *Jiajun Li (RadixArk)* [2f8ec53](https://github.com/radixark/miles/commit/2f8ec53fc8e28271549ebacd9f8c45194a30dc6e)

    CI/deployment infrastructure only. Several runners can now share a namespace safely.

- Pin the K8s CI image tag to its current Docker Hub digest by *Jiajun Li (RadixArk)* [c7738ff](https://github.com/radixark/miles/commit/c7738ffe63df3a48fbcf27e9c545004178e50739)

    CI only. Pods no longer start on stale cached `dev` images.

**Dependencies and images**
- Cap `opentelemetry-api` below 1.46 in requirements by *Jiajun Li (RadixArk)* [8ead30f](https://github.com/radixark/miles/commit/8ead30ff72c45120e79da4fd6fc10163833fbc38)

    Version 1.46 breaks FastAPI telemetry, which makes every request fail once a logger provider is set.

- Reinstall `sglang_router` with `--no-deps` in the Docker image and add an OpenTelemetry import smoke check by *andreas-plesner (Handshake)* [bdbb09a](https://github.com/radixark/miles/commit/bdbb09a1be1224d16246f41a7827297208fb5bf5)

    The dev images of 2026-12-04/05 shipped a mismatched OpenTelemetry API and SDK that broke `ray start`. Rebuild or re-pull the image.

### 🟢 Low Priority

- Document that **SGLang** caps running requests at 48 under speculative decoding unless set explicitly by *Zhichen Zeng (RadixArk)* [01317ff](https://github.com/radixark/miles/commit/01317ff04b4ddf618304e223ec70c5e64834b35f)

    Set `--sglang-max-running-requests` explicitly when using MTP or draft-model speculation.

- Add a Qwen4-35B-A3B cookbook page and Qwen overview entry by *Zhichen Zeng (RadixArk)* [7df82a5](https://github.com/radixark/miles/commit/7df82a5be21b73b4c82859d35ad2d6ac4eefb860)

    The page says model support lands in PR #5141, which is not part of this window, so Qwen4 training should not be treated as shipped.

- Log `self.name` instead of `{self=}` in **Ray** worker manager shutdown logs by *Fuyuan Bie* [6ef874c](https://github.com/radixark/miles/commit/6ef874cd159e2eeb2930cd2d811db99c83a59199)

    Shutdown logs no longer dump the full dataclass repr. This addresses the concern in [#5143](https://github.com/radixark/miles/issues/5143).

- Simplify the `MILES_RAY_NODE_RANK` node sort-key helper by *HEJIAN SANG* [cc8f500](https://github.com/radixark/miles/commit/cc8f50098918cfa4ef9815c8c1973ae21dc1cca3)

    Behavior is unchanged. The error text for partially set ranks changed.

- Bump the pinned sglang-torchtpu commit for the one-copy top-k logprob path by *HEJIAN SANG* [fd10fd9](https://github.com/radixark/miles/commit/fd10fd942d31a7b841bfc5427d94d0251839b217)

    TPU image builds only.

- TPU CI: add a `qwen3_30b_a3b+ep` row by *HEJIAN SANG* [0eb4f71](https://github.com/radixark/miles/commit/0eb4f71fc6939227f73987a897c757744ec747ea) and a `qwen3_4b+fp8` row by *HEJIAN SANG* [200245f](https://github.com/radixark/miles/commit/200245f1300ce4534e3f394f5f23b5712a8b30b7)

    These add regression coverage for **torchtitan** EP and channelwise FP8 on TPU.

- Kubernetes CI stage and backend selection by *Jiajun Li (RadixArk)* [53abc28](https://github.com/radixark/miles/commit/53abc28e49c10b0f58d064ab66889a5875eb25df), [eb7b10b](https://github.com/radixark/miles/commit/eb7b10b6367110241b690de54045cde5982aae95), [f1fc019](https://github.com/radixark/miles/commit/f1fc01982773dbe31db35396ae4cfb86f7b539fa), [44bd082](https://github.com/radixark/miles/commit/44bd08250a8a543f5f1e6a5a060df30d8b5d33e9), [29a4c47](https://github.com/radixark/miles/commit/29a4c479a4a6863f48b9a78b40e62aa0fe59524d)

    These commits add a k8s 8-GPU H200 stage and make the Ray-vs-Kubernetes backend a property of each run. They add `--cluster-backend` to `/rerun-test`, and manual dispatch now requires `labels`. **ROCm**: `pr-test-rocm.yml` gains the same required `labels` input, and ROCm file reruns cannot take a backend selector.

- Move e2e tests to the Kubernetes CI stage and recalibrate estimates by *Jiajun Li (RadixArk)* [911f271](https://github.com/radixark/miles/commit/911f2710af532f065542032c7241e5fc02bc868f), [ee96658](https://github.com/radixark/miles/commit/ee966586877224b647e72a795f8c598d404d8212), [4735872](https://github.com/radixark/miles/commit/47358724903aefe9f255dada4bdaa246ece2aae4), [e902d20](https://github.com/radixark/miles/commit/e902d20a8096655d439ffe6e9eccd34b945bb38a)

    CI scheduling only. The ROCm (MI350) registrations are unchanged.

- Add a backend-parity e2e test on Ray and Kubernetes; Kimi K3 and Qwen3-Next CI now run on both by *Jiajun Li (RadixArk)* [2fffe4c](https://github.com/radixark/miles/commit/2fffe4cf1101220cbb297a1e205c9e852fee2d31)

    Test-only.

- CI docs: split by pipeline phase with per-platform (CUDA/**ROCm**/TPU) pages, and clarify the k8s workbench, `cluster_backends` and the Megatron Bridge pin by *Jiajun Li (RadixArk)* [2d66fc1](https://github.com/radixark/miles/commit/2d66fc1b20140c5ae4563d0f8fdefdb6c9c38a30), [c82cc59](https://github.com/radixark/miles/commit/c82cc59c1f8d0920ed0fd113a3cdf93c8b1d8201), [8696b55](https://github.com/radixark/miles/commit/8696b556c12ffbbd14f1f8db9488f614c48e6d71)

    Docs-only. A new `platforms/rocm.md` documents the AMD CI.

- Test fixes for **R3**, **checkpoint**, and parity checks by *Jiajun Li (RadixArk)* [9931984](https://github.com/radixark/miles/commit/99319841553026d95ba14afc09613989eba3f224), [fd0d1c3](https://github.com/radixark/miles/commit/fd0d1c354322610a3d9d8164a315ee5e4cb11099), [53d9e5d](https://github.com/radixark/miles/commit/53d9e5d247f2a2f690fe4264665125f97a6d847a), [1aa03dc](https://github.com/radixark/miles/commit/1aa03dc34a1b3b101b973fd15f8e7513eb5bfcd1), [c6405bc](https://github.com/radixark/miles/commit/c6405bc8d998b5f2c1a4da962bd96c94d69b0b2b)

    These adapt the tests to zero-gradient sample skipping and the new forward-only default, fix an env leak, and update the chart snapshot. There is no runtime impact.

- Update rollout timer naming tests for convert/store timers by *HEJIAN SANG* [1fc3d66](https://github.com/radixark/miles/commit/1fc3d6606dbef04e36d388b4eda939564ccfe73d)

    Test-only. They document the per-policy timer prefixes in **multi-policy** runs.

- Fix the soak scheduler so covered fault kinds wait while another kind is still uncovered by *Yueming Yuan* [640f3dd](https://github.com/radixark/miles/commit/640f3dddafaed2c34d1cc04647fee775cd54fd1d)

    Test tooling only. It unblocks **fault tolerance** soak coverage.

## Newly Submitted Issues

- [#5239](https://github.com/radixark/miles/issues/5239) (open): A user reports int32 pointer-offset overflow in the Triton QSA attention kernels (`block_sparse_attention.py`, `sparse_attention.py`) at long sequence lengths, for example T ≥ 92,682 with `BLK=4`. The report includes measurements showing silent output and gradient corruption, or `cudaErrorIllegalAddress`, on main at `c6facb7`. It also notes possible NaNs from `exp` overflow in the backward kernels. This could silently corrupt long-context training. It is reported, not yet confirmed by maintainers.
- [#5207](https://github.com/radixark/miles/issues/5207) (open): A user reports that `--log-correct-samples` metrics never reach wandb/tensorboard. With DP > 1, the report says they raise `IndexError` or pair rewards with the wrong rows, and the mis-pairing also happens at DP = 1 with dynamic batch packing. A CPU repro is included.
- [#5210](https://github.com/radixark/miles/issues/5210) (open): A user reports that `tools/convert_torch_dist_to_hf.py` cannot export Inkling torch_dist checkpoints. It fails on the nested shared experts and on the split `linear_qkv.weight.q/k/v/r` keys. In the report, if the shared-expert count is mismatched, shared-expert weights are silently dropped with exit code 0. The Ray-based tool reportedly has the same problem.
- [#5177](https://github.com/radixark/miles/issues/5177) (open): A user reports that `generate_hub.multi_turn` can return samples longer than `--max-seq-len`, because tool observations are never truncated. The sample can then be marked `COMPLETED` at the turn limit, and downstream code such as torchtitan rotary and output-store sizing assumes the limit holds.
- [#5175](https://github.com/radixark/miles/issues/5175) (open): A user reports that eval `zero_std/*` metrics treat the whole eval dataset as one group, because eval samples lack `group_index`. This gives misleading eval zero-std percentages. The report says other eval metrics are unaffected.
- [#5150](https://github.com/radixark/miles/issues/5150) (open): A maintainer opened a tracking issue for the limits of experimental R3 routing replay forcing, which shipped this week in [9db9f7d](https://github.com/radixark/miles/commit/9db9f7d8e40211d2c69aca44faad6f4b334e9b28). It lists the routing/topology, SGLang argument, model, request, capacity, and Miles-side constraints. It also reports about 21% lower train–rollout log-prob gap and 35% lower KL versus incremental R3.
- [#5178](https://github.com/radixark/miles/issues/5178) (open): A user is asking what license applies to the Hugging Face drafter weights `RadixArk/Qwen4-35B-A3B-Dflash2`, which have no LICENSE file. They want to convert the drafter for an AMD RDNA inference engine. This is a licensing question, not a code issue.
- [#5146](https://github.com/radixark/miles/issues/5146) (closed): A user reported that replicated `Glm5NextKDA` parameters lacked `average_gradients_across_tp_domain`, which risks TP-replica drift. The same change was merged this week in [67a2a14](https://github.com/radixark/miles/commit/67a2a14040e9f07be01f35916f93016a48fcf4e9).
- [#5144](https://github.com/radixark/miles/issues/5144) (closed): A user reported that the GLM-5.3-Flash HF export writes `hc_attn_fn`, `hc_ffn_fn` and `index_kpool_compress_ape` as FP32 while the serving checkpoint stores them as BF16. This could cause dtype mismatches during weight sync or serving-checkpoint export. No matching commit falls in this window, and the closed state alone does not show that a fix has shipped.
- [#5143](https://github.com/radixark/miles/issues/5143) (closed): A user reported that `{self=}` in the `ray_worker_manager.py` shutdown logs recursively dumps the full trainer config. The same change was merged this week in [6ef874c](https://github.com/radixark/miles/commit/6ef874cd159e2eeb2930cd2d811db99c83a59199).

## Stats
- **Total Commits**: 81
- **Analyzed Commits**: 81
- **Active Contributors**: 14
- **Files Changed**: 763 file changes summed across commits
- **Training-Specific Commits**: 19 (23.5% of total)
- **New Issues**: 10 (7 open, 3 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
