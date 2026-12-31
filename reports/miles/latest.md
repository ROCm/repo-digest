# miles Weekly Digest - 2026-12-31

## Summary
The 10-part **trie packing** series is now complete on `main`. With the opt-in `--trie-packing` flag, **FSDP2** trains shared GRPO prompt prefixes once per micro-batch, and the series adds **R3** routing-replay support, multimodal inputs and GatedDeltaNet models. Weight sync also changed a lot: TPU transports moved to a custom protocol interface (**breaking configuration change**), PD weight updates are now checked by protocol and require `in_place` pause mode (also breaking), the gpu-delta pipeline was overhauled for **performance**, and a **Megatron** MoE **LoRA** grad-norm correctness bug was fixed. Among the new issues, users reported an R3 `KeyError` crash during async **rollout** abort, NaN/Inf gradients that FSDP applies to the weights instead of stopping, and a Kubernetes split-trainer **fault tolerance** gap. None of these is confirmed yet.

Source: [radixark/miles](https://github.com/radixark/miles), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-24T23:11:08Z through 2026-12-31T23:11:08Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

**Trie packing for FSDP (shared-prefix training)**

- Add `--trie-packing` on FSDP: train shared token prefixes once per micro-batch, responses included, for attention models by *lihancom-mt (Meta)* [19534c0](https://github.com/radixark/miles/commit/19534c0bb5ff6a4875b8740cf7931ee7982f7f4c)

    Opt-in flag (off by default) for the **FSDP** backend. A **GRPO** group's shared prompt is stored and trained once, which cuts memory and compute. It requires `thd` qkv format, `--use-dynamic-batch-size`, a precomputed DP schedule and a flash-attn `attn_implementation`. It is refused for unsupported models such as NemotronH, and it does not support CP, multi-LoRA slots, witness ids or mrope. Check numerical parity before enabling it on long-running jobs.

- Add trie-packed attention for HF models on flash-attn in the FSDP backend (trie_packing 4/10) by *lihancom-mt (Meta)* [3d11ac6](https://github.com/radixark/miles/commit/3d11ac6eafeb8c25109c96717dc99aa580866cda)

    Registers a `miles_trie` attention implementation. Full attention uses FA4 with a custom trie mask and block-sparse tiles, and sliding-window layers use `flash_attn_varlen_func`. Backward accumulates in fp32. It supports head dims 32/64/96/128/256 only. It is **CUDA**-only, so **ROCm**/**AMD** users cannot use it.

- Add opt-in `--response-only-logits` for FSDP, computing logits only at rows that predict response tokens by *lihancom-mt (Meta)* [79165ec](https://github.com/radixark/miles/commit/79165ec9e776fafc6e5643e4116913d7723af6a9)

    Passes `logits_to_keep` so logits and their gradients shrink with the prompt share of the batch, which saves memory and compute on long-prompt RL/SFT. It requires `thd` format and no CP. It is refused with `--true-on-policy-mode`, `--multi-lora-n-adapters`, `--enable-witness` and `custom_loss`.

- Support rollout routing replay on trie-packed micro-batches (`--trie-packing` with `--use-rollout-routing-replay`) by *lihancom-mt (Meta)* [c312c03](https://github.com/radixark/miles/commit/c312c03a655e1092a8d7b5f68d5d2fa3678a5e23)

    **R3** can now be combined with trie packing for MoE RL. A Qwen3-MoE FSDP test checks that scores and gradients match per-sample runs. `--balance-by-flops` and `--multimodal-keys` are still incompatible with trie packing.

- Make trie packing exact under rollout routing replay by sharing a token only where routing agrees by *lihancom-mt (Meta)* [74dceeb](https://github.com/radixark/miles/commit/74dceebd47a75fd3d44d58b6e65602f8e20c33ad)

    Training-correctness fix. Packing keys now hash the token id together with its recorded `rollout_routed_experts`, so each sample replays its own routing on **Megatron**/**FSDP2**. **Breaking:** `--trie-packing` + routing replay + `--use-output-store` now raises `ValueError`.

- Support images and videos on trie-packed micro-batches in token space, enabling the FSDP backend by *lihancom-mt (Meta)* [7508ca7](https://github.com/radixark/miles/commit/7508ca79449c2a1df54a733ec38fc7f5e9d832a1)

    `--multimodal-token-space-processing` is no longer Megatron-only. Shared media is fed once per trie row, which reduces redundant vision-encoder work for VLM RL. It needs an **SGLang** build that supports `return_item_rows`.

- Add trie packing support for GatedDeltaNet linear-attention layers (Qwen3.5, Qwen3-Next) in the FSDP backend by *lihancom-mt (Meta)* [e46a3c0](https://github.com/radixark/miles/commit/e46a3c01978bd2ba2e30756efe1b0ade05299339)

    Hybrid linear-attention models can now use `--trie-packing` on **FSDP2**. The convolution runs per chain, and delta-rule states pass from each segment to its children. Results can differ in the last bit because of fla autotuning. The path is **CUDA**-only (`causal_conv1d`, fla), with no **AMD** support.

**Weight sync, PD disaggregation and colocation**

- Move TPU ICI and tpu-sync weight transfers behind a generic custom protocol interface, with the transports now living in the external `tpu-weight-sync` package by *HEJIAN SANG* [380e6eb](https://github.com/radixark/miles/commit/380e6eb05ad40dc4cc8704984a117c53a111309e)

    **Breaking configuration change** for TPU users. The `ici`/`tpu-sync` modes are replaced by `--update-weight-transfer-mode custom` plus `--custom-weight-transfer-protocol-path`. The commit adds protocol lifecycle hooks and pending weight-update handling in the torch-native actor. `Dockerfile.tpu` now installs a pinned `radixark/tpu-weight-sync`.

- Let weight transfer protocols declare PD support via `supports_pd`, and validate PD weight updates at startup and before each dispatch by *Jiajun Li (RadixArk)* [b9060c3](https://github.com/radixark/miles/commit/b9060c3896506e02c3c5df093cf4124bdd9389c3)

    **Breaking configuration change** for PD **rollout**. Only `broadcast` and `cuda_ipc` opt in. **SGLang** prefill/decode engines that receive weights now require `--pause-generation-mode in_place`, and `retract` is rejected. The early check keeps a misconfiguration from marking a healthy trainer cell failed during **async** training.

- Assign p2p weight-update engine ranks per engine layout, with new PD e2e tests by *Jiajun Li (RadixArk)* [667cfc4](https://github.com/radixark/miles/commit/667cfc402eea97bb5917c11e587271e28f423534)

    Fixes weight-sync correctness when PD **SGLang** engines use different TP sizes. Before, a TP4 prefill shard and a TP8 decode shard could be grouped together. The commit adds PD e2e tests (CUDA IPC, remote broadcast, **async** `broadcast_packed`) and a `run-ci-pd` label.

- Optimize the gpu-delta weight-update sender pipeline (SWAR XOR kernel, streaming publish, NUMA binding) and the receiver host-arena headroom policy by *Ziang Li (University of Michigan)* [5cdfa9c](https://github.com/radixark/miles/commit/5cdfa9c055a2ec8440615ab7d96de82f64cb6285)

    Substantial **performance**/memory rewrite. The XOR kernel reads 64-bit words, and Zstd, D2H copies, SHA-256 and writes are streamed in chunks of about 256 MiB. Receiver tmpfs arenas get adaptive headroom. This should speed up weight sync and lower peak host memory. Because the encoder was rewritten, watch production runs for correctness regressions. It is **CUDA**-targeted.

- Admit DeepSeek-V4.1 block-32 UE8M0 FP8 release checkpoints in GPU delta and relabel U8 scales by *Zhichen Zeng (RadixArk)* [18d2bcb](https://github.com/radixark/miles/commit/18d2bcb6efd203bae630095a6c62b4dac0f2de98)

    RL runs can now use the V4.1 FP8 release **checkpoint** directly, without converting it to BF16 first. It serves the FP8 bytes and scales unchanged or uses FlashInfer's **MXFP8** view. The commit also tolerates the `sglang-miles` v1.0.1 module move.

- Keep colocated KV cache offloaded through weight updates, deferring router admission until resume by *Zhongdongming Dai (NVIDIA)* [21fa0a7](https://github.com/radixark/miles/commit/21fa0a71e858e5fcd423e61581f639f0a2ba7f21)

    Fixes hangs in colocated weight sync, where pause/continue went to **SGLang** engines whose KV cache had already been released. **Router** registration is now deferred until generation resumes. New validation: Dynamo colocation requires `--update-weights-interval 1`.

- Support synchronous prefill-decode disaggregation in the Dynamo router backend by *Zhongdongming Dai (NVIDIA)* [26061d2](https://github.com/radixark/miles/commit/26061d2d6a214f2cdf53ba9df11f33fd6a9fd8f9)

    Dynamo now accepts one **SGLang** prefill pool plus one decode pool. This requires synchronous training on dedicated rollout GPUs (`fully_async` and `colocate` are rejected) and `SGLANG_RUST_SERVER=1` in the `sidecar.env` of `--dynamo-config`.

**LoRA / multi-policy**

- Fix native LoRA MoE expert adapters so EP-replicated params are marked `shared` off EP rank 0, correcting grad-norm by *Yueming Yuan* [b172f06](https://github.com/radixark/miles/commit/b172f060d457f98d347e5609fd88c66ed1add77f)

    Training-correctness fix for **Megatron** MoE **LoRA** with EP > 1. Replicated params were counted on every EP rank, which inflated `grad_norm` and could distort clipping. It affects both **multi-policy** per-slot optimizers and single-LoRA runs.

- Add native multi-LoRA slots for grouped routed experts, with independent and shared-outer factors, on Megatron raw mode by *Kailash Ranganathan (Modal)* [dfc0edb](https://github.com/radixark/miles/commit/dfc0edb1787ca4318ceda93d4238b8c8cfd93a3e)

    **MultiLoRA** can now adapt grouped routed MoE experts under `--megatron-to-hf-mode raw`. It requires expert TP=1, `moe_permute_fusion=False` and BF16 only. It changes the expert forward path and the adapter slot layout, so validate long-running jobs before relying on it.

**Models, rollout and agents**

- Add DeepSeek-V4.1 multimodal support: image routing bias, Engram rules and frozen vision tower by *Kangrui Du* [17a49bb](https://github.com/radixark/miles/commit/17a49bb9aa1e2f76cca0b7873f3dbd34e463d70d)

    New multimodal **Megatron** path. Image tokens get their own frozen routing bias (`bias_vl`). Vision tower weights are covered by **checkpoint** loading and **SGLang** weight sync. Checkpoints without vision tensors default to text-only.

- Support **R3** routing replay forcing in session server v2 by *Zhichen Zeng (RadixArk)* [2c0bdf3](https://github.com/radixark/miles/commit/2c0bdf3070f6d53008b7a56a0755cf6dd1477a3b)

    `--use-rollout-routing-replay-forcing` now works with session server v2, which keeps MoE routes consistent across re-prefilled multi-turn **agent** turns. If a session violates the forcing contract, its sample is aborted. It requires `--router sglang` with the `manual` or `consistent_hashing` policy, plus `--namespaced-radix-cache`.

- Switch the rollout HTTP client from httpx to aiohttp for high-concurrency **rollout** traffic by *Summer Yang (Google)* [2becfd6](https://github.com/radixark/miles/commit/2becfd62409872efb4d89ced451ff0478678f2b7)

    Fixes event-loop stalls of tens of seconds at thousands of concurrent requests, a **performance** gain for large **async** rollout. It requires aiohttp ≥ 3.13.4. Watch for differences in retry, timeout and keepalive behavior on long jobs.

### 🟡 Medium Priority

**Trie packing groundwork and refactor**

- Trie packing parts 1–3: compressed token trie and builder, best-fit-decreasing bin packing (`pack_trie_bins`), and the `TriePackedLayout`/`build_trie_layout` model-ready row by *lihancom-mt (Meta)* [ea512ae](https://github.com/radixark/miles/commit/ea512ae931f55511ca3a646956ba6fe736679929), [4b14fb5](https://github.com/radixark/miles/commit/4b14fb5c1c0c804b5dd5d3fcbca2090e28016f1c), [f58a321](https://github.com/radixark/miles/commit/f58a321837ddb462e72f8218724ef5cb099756f8)

    These are helpers for shared-prefix **GRPO** packing, with a reference attention whose outputs and gradients are tested against per-sample packing. Nothing called them when they were added. They are now wired in by the high-priority trie-packing commits above.

- Reorganize trie packing modules into `trie/` subpackages and extract `trie_schedule_keys` by *Yueming Yuan* [dbe9ee4](https://github.com/radixark/miles/commit/dbe9ee48c43ea1189e4b0447b0d90f7799f04697)

    The old module paths (`trie_attention`, `trie_batch`, `trie_packing`, `compressed_trie`, `token_trie_builder`) were removed, so external imports must be updated. The commit adds rollout-side packing keys that fold in routed experts and unprocessed media.

**Weight sync and distributed infrastructure**

- Fix weight-update: carry engine worker types to the trainer and keep remote receivers in the hybrid CUDA IPC session by *Jiajun Li (RadixArk)* [34e6e9e](https://github.com/radixark/miles/commit/34e6e9e5d2709ca017043a947f12d182adba91e9)

    Fixes hybrid colocated + remote **SGLang** deployments, keeping policy weights consistent across all receivers. Invalid GPU-0 topologies now fail fast with `ValueError` instead of hanging.

- Fix gpu-delta host cache to allow local ext4/xfs and avoid cuMemcpyBatchAsync on the default stream by *Zhichen Zeng (RadixArk)* [4983483](https://github.com/radixark/miles/commit/49834839dd4445465f09badc700203767f9a4757)

    `GPU_DELTA_HOST_CACHE_DIR` can now be on local disk (NFS, CIFS and FUSE are still rejected). A failed `cuMemHostRegister` now falls back to pageable reads instead of raising.

- Fix torchtitan weight iterator to gather routed experts when `gather_fsdp=False` and the adapter splits experts by *HEJIAN SANG* [c3e0c8b](https://github.com/radixark/miles/commit/c3e0c8b4737f46e6aea546e4729b1b4deeb80d46)

    Prevents incomplete or inconsistent MoE weight updates from **torchtitan** to **SGLang** through disk-delta.

- Default Mooncake handshake backlog to 4096 and connect timeout to 30s across trainer, engine and output-store paths by *Yueming Yuan* [1cdd5f6](https://github.com/radixark/miles/commit/1cdd5f6af25b563fa61e34c3c7fa7eecfb9f2060)

    Avoids handshake overflow at large trainer scale (for example, 768 simultaneous handshakes). Values set by the user, by `--dynamo-config` or by Helm take precedence.

- Move launch gate port from 13000 to 18000 and retry Mooncake TCP bind conflicts by *Jiajun Li (RadixArk)* [e2c56e9](https://github.com/radixark/miles/commit/e2c56e9755da6989b9c56f8b648c21d489317f81)

    Makes concurrent Mooncake startup more reliable. **Deployment note:** firewalls and configs that allow port 13000 for the launch gate must now allow 18000.

- Fix object-store retry so a read whose later attempt blocks past the deadline is still retried by *Jiajun Li (RadixArk)* [457faf9](https://github.com/radixark/miles/commit/457faf9ec923ca564714b7a38380036cc042583d)

    Improves **fault tolerance**: when a peer pod dies, Mooncake reads can now reach a surviving replica instead of failing.

- Add opt-in S3 Transfer Acceleration for checkpoint resume downloads by *Tao Lin (RadixArk)* [a971fdd](https://github.com/radixark/miles/commit/a971fdda4e7c53ca35453429832b252a45630fb2)

    Setting `MILES_CHECKPOINT_DOWNLOAD_S3_ACCELERATE=1` can speed up cross-region **checkpoint** resume. It is skipped when a custom S3 endpoint is set.

- Let Kubernetes CI runners share a node via per-runner `/dev/shm` subPath and cleanup by *Jiajun Li (RadixArk)* [b2db19d](https://github.com/radixark/miles/commit/b2db19d41dc0d74daefa5f63950950b313409cad)

    Adds the Helm option `infra.devShm.subPath`. Runners that share a node must set it, and PR trees with older charts fail on runners that set it.

- Unify metrics-rank check for rollout and perf logging, adding backend CP rank for torchtitan by *Tao Lin (RadixArk)* [2dc6035](https://github.com/radixark/miles/commit/2dc603591304f72b1586cec72227fd8d00492df7)

    Removes duplicate **rollout**, perf and W&B metrics from non-zero CP peers on **torchtitan**.

**Agentic rollout and sessions**

- Start subproc agent processes with Popen/vfork instead of forking the rollout process by *Ella Neiman (AI21 Labs)* [93f1d4b](https://github.com/radixark/miles/commit/93f1d4b04e418c340fb80f041f3aaecfbe501014)

    Agent startup time no longer grows with rollout process memory (about 20 ms/GB under **Ray**/uvloop).

- Watch subprocess agent processes through pidfds instead of one thread each in agentic rollout by *Ella Neiman (AI21 Labs)* [1811433](https://github.com/radixark/miles/commit/1811433e91097f903eede426df2611359f1b57dc)

    Lowers thread use in high-concurrency **agent** rollout. It falls back to threads where pidfds are unavailable.

- Add `--custom-agent-function-mode forkserver` to fork agent processes from a preloaded server by *Ella Neiman (AI21 Labs)* [707b7d3](https://github.com/radixark/miles/commit/707b7d34e4b79ae26968dd727253e50163b67595)

    Opt-in mode that avoids re-importing the agent stack for every sample. Preloaded modules should open connections lazily.

- Pass in-cluster `cluster_base_url` to agent functions so host-side Harbor agents skip the external session URL by *Tao Lin (RadixArk)* [2520408](https://github.com/radixark/miles/commit/25204089315c7e40277f84f1bfd5805d84c0858c)

    Fixes multi-node failures when an external session host is configured.

- Store child node seq ids in v2 session trees so deleted sessions are freed without cyclic GC by *Jiajun Li (RadixArk)* [47a655d](https://github.com/radixark/miles/commit/47a655de27d4e55ac9c352a0559f1cff96f01f97)

    Memory is now released predictably in long-running session workloads. Code that reads `node.children` must index `tree.nodes[seq]`.

- Add `gemma4` TITO tokenizer family and fixed chat template for Gemma 4 by *Jiajun Li (RadixArk)* [166e86f](https://github.com/radixark/miles/commit/166e86f0e787efa1bc4658538c9c51aa35e1b2a4)

    Gemma 4 multi-turn **TITO** rollout with **SGLang** no longer needs a hand-patched template.

**Models, examples and TPU**

- Support DeepSeek-V4.1 multimodal image rows under allgather context parallelism by *Kangrui Du* [29e7536](https://github.com/radixark/miles/commit/29e7536cc81576c3df10137de621e8500fffdda1)

    Multimodal **Megatron** training can now use CP > 1 with `--allgather-cp`. Zigzag CP is still rejected.

- Add geo3k multi-turn VLM example driven through the TITO session server by *Kangrui Du* [beeb681](https://github.com/radixark/miles/commit/beeb681bc3e7939e3825394e40c0067b63d31512) and DeepSeek-V4.1 geo3k multi-turn **LoRA** launcher by *Kangrui Du* [f3ed4ce](https://github.com/radixark/miles/commit/f3ed4ce87866ffad5935994714ce2e20a9ca7abe)

    Reference recipes for token-space multi-turn VLM **agent** rollout with **R3**. The commit reports a 50-step V4.1 run on 8× B300 in which reward rose from 0.842 to 0.929 with low train/rollout KL.

- Support external or standalone on-policy distillation (OPD) teachers and larger TPU torchtitan models by *HEJIAN SANG* [ea0a008](https://github.com/radixark/miles/commit/ea0a008e70b5cd6718def95fc95adff82758ef38)

    Adds `--opd-teacher-url` and `--opd-teacher-standalone` to the TPU scripts. `--true-on-policy` combined with `--opd` is now rejected.

- Bump pinned sglang-torchtpu commit in TPU Dockerfile for the tpu-delta receiver by *HEJIAN SANG* [514f0eb](https://github.com/radixark/miles/commit/514f0ebe46a7b055ff4814c5997a81ec16fb1f4e)

    Rebuilt TPU images pick up the new **SGLang** tpu-delta receiver.

### 🟢 Low Priority

- Add TPU CI rows for `ici`, `tpu-sync`, and `tpu-delta` weight-sync protocols, with metric gating by *HEJIAN SANG* [13d4a4f](https://github.com/radixark/miles/commit/13d4a4f59e23335d3e3f15a02478555be3b3483c)

    Adds fully **async** GRPO CI with **TIS** on TPU, with five RL metrics gated against history for **regression** detection.

- Allow overriding the tpu-weight-sync ref in the TPU CI workflow by *HEJIAN SANG* [ffc5cd0](https://github.com/radixark/miles/commit/ffc5cd02977b4478513c8685d4d63bacc65255e9)

    CI-only. Contributors can test tpu-weight-sync changes without rebuilding the image.

- Run TPU CI pods without privileged mode by *HEJIAN SANG* [79c8130](https://github.com/radixark/miles/commit/79c813098e1105bd0c9586a39332f5e079dba46b)

    CI security hardening, with no runtime effect.

- Bump TPU weight-sync pin to 152ffce and document TPU weight-sync ownership rules by *HEJIAN SANG* [785bfcb](https://github.com/radixark/miles/commit/785bfcbb876be56882d863774339fde4212da5b9)

    The new pin points to an unmerged `fix/ici-use-pack` branch commit of `tpu-weight-sync`. The documented rules keep TPU transports out of `miles/`.

- Document on-policy distillation (OPD) recipe and TPU v7x results in new examples/tpu/opd.md by *HEJIAN SANG* [ae87010](https://github.com/radixark/miles/commit/ae87010da3a6342f47d30ec733a296595aa51d81)

    Docs only. The guide reports that one-step async training cut step time by about 34%.

- Document how to drop thinking between user turns in **TITO** sessions by *Jiajun Li (RadixArk)* [dba5b90](https://github.com/radixark/miles/commit/dba5b906930b4f198aa23306a25a4b5fcf09d598)

    Docs only. Helps multi-turn **agent** RL avoid HTTP 500 errors and stale-thinking reuse.

- Session verify agent now stops the sample as unfinished when a reply is cut after a tool message that answers no call, instead of failing the run by *Jiajun Li (RadixArk)* [3b820dc](https://github.com/radixark/miles/commit/3b820dcb703bfc15633d09b448efbe90a810b0ad)

    Test utility only. Fewer false failures for reasoning models.

- Pass context window to mini-swe-agent so v3 works with custom models by *Tao Lin (RadixArk)* [1275a95](https://github.com/radixark/miles/commit/1275a95c0bc017102db89ceac7897126c048a6c1)

    Example only. mini-swe-agent v3 now works with custom models missing from LiteLLM's registry.

- Update LoRA HF weight iterator test to accept `yields_rank_local_experts` kwarg by *Zhichen Zeng (RadixArk)* [16b558d](https://github.com/radixark/miles/commit/16b558dc8249c598d6c16dbebba42d1b76901ce5)

    Test-only signature update.

- Extract the device-specific varlen flash-attention selection into a shared helper by *Kangrui Du* [74ad604](https://github.com/radixark/miles/commit/74ad604ba3effdf10ee6e2f11e5edac605705a88)

    Refactor with no behavior change. The helper is **CUDA**-only (FA3/FA4).

- Install `wget` in the PPU training Docker image by *Jiajun Li (RadixArk)* [693d7cb](https://github.com/radixark/miles/commit/693d7cb74c022d1805981407df33bc5cef7fc663)

    Affects PPU image builds only.

## Newly Submitted Issues

- [#5664](https://github.com/radixark/miles/issues/5664) (open): A user reports that multi-turn **async** RL with **R3** (`--use-rollout-routing-replay`, Megatron + SGLang, colocated) can crash the whole training job with `KeyError: 'prompt_tokens'` in `_merge_routed_experts`. The reporter says this happens when `abort()` drains in-flight requests whose responses carry routed experts but no token counts. They propose a guard and offer a PR. This is a user report, not a confirmed regression.
- [#5738](https://github.com/radixark/miles/issues/5738) (open): A user reports that the **FSDP** backend's `_apply_step` never checks whether the gradient norm is finite. According to the report, a single NaN/Inf gradient on one rank silently corrupts the weights on all ranks while training continues, whereas Megatron and torchtitan raise or skip the step. The reporter found this by reading the code and reproduced it on CPU only, not in a real GPU run. They suggest raising before `optimizer.step()`.
- [#5751](https://github.com/radixark/miles/issues/5751) (open): A user reports that on Kubernetes, a split `--deploy-component trainer` with `--use-fault-tolerance --ft-components train` passes validation, but no api server or mini **fault tolerance** controller runs. As a result, a hung trainer cell would only be reported and could wait up to an hour on an RPC timeout. The reporter found this by reading the code and rendering manifests, not on a live cluster. They propose either running the controller in the trainer release or refusing the configuration.
- [#5671](https://github.com/radixark/miles/issues/5671) (open): An RFC proposes an opt-in, session-wide generated-token budget (`--session-max-generated-tokens`) for long-horizon **agent** rollouts such as SWE. Budgets would then be independent of inference throughput, and agents could not get around them through context compaction. The authors say they have a draft implementation and are asking for maintainer alignment.
- [#5686](https://github.com/radixark/miles/issues/5686) (open): A user asks about the AWS Trainium/Neuron roadmap. The questions cover which release will include the Neuron Dockerfile, upgrading the base image to SDK 2.34.1, whether fully **async** rollout (`train_async.py --fully-async`) works on `trn3`, and when an official versioned Neuron image will be published.

## Stats
- **Total Commits**: 54
- **Analyzed Commits**: 54
- **Active Contributors**: 12
- **Files Changed**: 501 (summed across commits)
- **Training-Specific Commits**: 23 (42.6% of total)
- **New Issues**: 5 (5 open, 0 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
