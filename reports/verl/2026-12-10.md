# verl Weekly Digest - 2026-12-10

## Summary
This week brought several breaking upgrades: training engines now require `use_remove_padding=True`, the **SGLang** rollout moved to 1.0.0 with torch 2.14, tensordict is pinned to 0.14.3, and `LLMServerManager` was rewritten as a rollout control plane. Several **training correctness** fixes also landed, covering fused linear cross-entropy log-probs, the V1 trainer's **rollout correction** `loss_mask`, packed `cu_seqlens` for Qwen3.5, and mRoPE position IDs. The 18 newly submitted issues are user reports, not confirmed regressions. The main ones are an in-reward **KL** gradient concern, legacy `reward_model.*` overrides that V1 PPO silently ignores (which turns off the **DAPO** overlong penalty in shipped launchers), and a 27-item control-plane bug audit.

Source: [verl-project/verl](https://github.com/verl-project/verl), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-03T23:13:38Z through 2026-12-10T23:13:38Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

**Breaking changes and dependency upgrades**

- [BREAKING] Remove non-`use_remove_padding` (BSHD) branches from all training engines by *Joel (ByteDance)* [e48b74c](https://github.com/verl-project/verl/commit/e48b74c56b61b1b7e4be33a40e2a4689b717d5e5)

    The **FSDP**, **Megatron**, VeOmni, TorchTitan and Automodel engines now accept only packed inputs. Setting `use_remove_padding=False` (or `RM_PAD=False` in scripts) now raises `ValueError`, so remove these settings before upgrading. Megatron hardcodes `data_format="thd"` and drops the BSHD helpers, including the BSHD branch of the distillation top-k KL loss. CI drops the no-rmpad e2e steps, including the **ROCm** (MI300) Megatron workflow. The diff has no AMD-specific runtime change.

- Upgrade the **SGLang** rollout to 1.0.0 and unify the cu130 stack on torch 2.14, dropping the `native-cu130torch213` extra, by *Joel (ByteDance)* [4f35088](https://github.com/verl-project/verl/commit/4f35088dd0e9ff4b914a42db3f6b1ba05e07628e)

    New pins: `sglang==1.0.0`, `torch==2.14.1`, `transformers==5.18.0`. Training backends now require `torch>=2.14.0,<2.15`. Remove `--extra native-cu130torch213` from your environment sync, CI and Docker setups. The SGLang adapter now uses `begin/end_weight_update` and an auto-generated `admin_api_key`, and the pre-1.0 `sglang_patch.py` shim was removed. Validation was single-node with Qwen3-0.6B only. The change targets CUDA 13.0 only, with no ROCm changes.

- Upgrade tensordict to 0.14.3, remove `tensordict_utils.contiguous()`, and batch-restore finished trajectories by *Joel (ByteDance)* [b3be630](https://github.com/verl-project/verl/commit/b3be63074d09f54bdd7921e7a1b2cf6832caeab8)

    `verl-core` now pins `tensordict==0.14.3`, so upgrade your environment first. Custom code that calls `verl.utils.tensor.tensordict_utils.contiguous` must switch to `td.contiguous()` or `td.consolidate()`. `scripts/install_vllm_sglang_mcore.sh` is deleted. The pin fixes jagged `NestedTensor` handling for mRoPE `position_ids`. The **PPO** v1 streaming restore path now fetches **trajectory** data with batched `kv_exists`/`kv_batch_get` calls instead of one read per trajectory.

- Refactor the rollout control plane into one actorized `LLMServerManager` per job, with hybrid and standalone pools behind an embedded load balancer, by *HaoWang113* [a49f53b](https://github.com/verl-project/verl/commit/a49f53b0313fb8d14a30bdf8fdb374d924a6b2a8)

    This breaks internal APIs. `LLMServerManager.create()` now only creates the actor, and you add replicas with `init_hybrid_pool`/`init_standalone_pool`. `build_client` replaces `get_client`, and `get_replicas`/`get_inflight_count`/`create_empty` were removed. `RolloutReplica.init_hybrid*` now takes worker handles. Router plugins must be plain classes. `CheckpointEngineManager` gains a `rollout` pool-handle argument. End-to-end validation covered only NPU with **vLLM**/**Megatron**. **SGLang**, TRT-LLM, multi-node and non-`naive` **checkpoint** backends were not tested end to end.

- Move the QAT FP4/FP8 kernels to `verl/workers/qat/kernel/` and add Ascend NPU TileLang backends by *Joel (ByteDance)* [d8814ac](https://github.com/verl-project/verl/commit/d8814ac5e55beeec3515701962c44224f47a9560)

    Code that imports the old `verl/workers/qat/{fp4,fp8,nvfp4}` module paths must be updated. Kernels now dispatch by device type to CUDA or Ascend backends, which extends FP8/FP4 QAT to Ascend 950. No config changes are needed, and there is no AMD path.

**Training correctness fixes**

- Keep `loss_mask` in sync with the rejection-sampled `response_mask` in the V1 trainer, and clamp the `token-mean` denominator in `agg_loss`, by *Wentao Xu* [16b9826](https://github.com/verl-project/verl/commit/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1)

    With decoupled **rollout correction** and rejection sampling, the loss was scaled down by the number of rejected tokens. Expect different loss magnitudes, and therefore a different effective learning rate, in RS runs after upgrading. A mini-batch where every token is rejected now gives a zero loss instead of NaN.

- Fix the fused linear cross-entropy kernels so log-probs stay non-positive and large-offset cancellation is avoided (TileLang and Triton, **CUDA** and Ascend) by *Joel (ByteDance)* [6e66ef7](https://github.com/verl-project/verl/commit/6e66ef71e17522d5c5254267f4d4924d9988f0f2)

    This fixes #9087, where log-probs above 0 appeared on confident tokens. The target logit is now read from the same GEMM tile, and `(max, sum_exp)` are kept separate. **PPO**/**GRPO** log-prob and **entropy** values from fused kernels will shift slightly, and should be more accurate. There are no API changes.

- Support lm_head bias, logit scaling and softcap in the fused `linear_cross_entropy` kernels across **FSDP**, VeOmni and **Megatron** by *Joel (ByteDance)* [a36088e](https://github.com/verl-project/verl/commit/a36088ec1cc5d5d7c5752876ce67df1a54da1adb)

    Softcapped and MuP-scaled heads now get correct log-probs with `use_fused_kernels=True`. This also fixes a Triton **CUDA** epilogue underflow on strongly negative rows. Unsupported cases now fail closed: the `liger` backend with bias or softcap, a LoRA-wrapped `lm_head`, `final_logits_bias`, and tensor `logit_scale`. Configs that previously ran on these paths may now raise errors.

- Fix an Ascend 910 UB overflow and lock serialization in the Triton linear cross-entropy kernel by *Joel (ByteDance)* [6b7718c](https://github.com/verl-project/verl/commit/6b7718cbe4a6f38971d7f96f29ff3c6ce9e17794)

    Fixes an Ascend-only **regression** that broke tests and serialized all vector cores. Correctness (32/32 tests passing) and throughput are restored. CUDA and ROCm are unaffected.

- Fix packed `cu_seqlens` handling and patch the text-only model types for Qwen3.5 / Qwen3.5-MoE in the FSDP engine by *Arunkumar Eli* [86ffcab](https://github.com/verl-project/verl/commit/86ffcab9fd15a23542824acf9a230943382fccb3)

    Without this fix, sequences packed by remove-padding could leak state into each other in the conv1d/DeltaNet layers. The fix also covers `qwen3_5_text` and `qwen3_5_moe_text`, and the fused-kernel, PEFT and FSDPTurbo wrappers. On Transformers >= 5.20, training no longer fails when `causal_conv1d`/`fla` are not installed. This addresses the problem reported in #9063.

- Fix the mRoPE position-ID layout with TransferQueue and the VeOmni streaming-load keyword by *Feng (Huawei)* [c32d2e9](https://github.com/verl-project/verl/commit/c32d2e927982eca01b98de06f6b892ceb2ba0644)

    Fixes 3D mRoPE `position_ids` for VLMs under micro-batch slicing. VeOmni streaming **checkpoint** loading works again, but requires a VeOmni revision that accepts `extra_parallel_stream_load`. Only CPU unit tests were run, and full distributed training was not rerun.

- Preserve causal masks on Ascend FIA graph replay by skipping the legacy shim when `FIAParamProvider` exists, by *MinjieZhang* [e0cfa4d](https://github.com/verl-project/verl/commit/e0cfa4d9d9423ebea6b7cdf5ab553f35f53a54d9)

    Fixes distorted target log-probs in the Ascend **vLLM** **rollout** with variable query lengths, such as DSpark verification. In the author's run, the rollout/actor mismatch dropped from about 0.32 to about 0.012. Requires vllm-ascend v0.30.x.

**Algorithm and backend features**

- Add score centering for the bypass-mode PPO-clip loss (`loss_type=ppo_clip`) and tighten config checks by *vOv* [3c450bf](https://github.com/verl-project/verl/commit/3c450bfdbb0bf682d5392e2457078cc9fe3e58c7)

    Marked [BREAKING]. Score centering now works with **PPO**/**GRPO**/**DAPO**-style clipping through the new `bypass_ppo_clip_sc()` preset. When `score_centering=True`, startup now raises `ValueError` if `rollout_rs` is set, if the loss mode is not `bypass_mode`, or if `loss_type` is anything other than `reinforce`/`ppo_clip`. Existing configs must be migrated.

- Add **SGLang** rollout support for bypass-mode REINFORCE score centering (top-k log-probs and sampling-mask paths) by *邓伟键* [402ea4c](https://github.com/verl-project/verl/commit/402ea4c89370a3887139f99d70ff5ff9ff43b33d)

    Score centering was previously limited to vLLM. Untruncated sampling needs `sglang>=0.5.20`, and positive `top_k` needs `>=0.5.21`, otherwise it fails with `RuntimeError`. Setting `top_k<=0` together with `top_p<1` or `min_p>0` now raises `ValueError`. Prefill-decode disaggregation requires `SGLANG_ENABLE_DISAGG_SAMPLING_MASK=1`. DFlash/DSPARK speculative decoding is incompatible with the sampling mask.

- Support compressed-tensors MXFP8 rollout and Megatron-to-vLLM weight refit on Ascend by *kyle-zhangchi* [03b3027](https://github.com/verl-project/verl/commit/03b3027d236ac1fa130a9b3bbddba0c64a69df15)

    In the author's Qwen3-30B-A3B **GRPO** test, throughput rose 9.5% compared with BF16. However, `update_weights` time rose about 132%, `rollout_corr/kl` increased, and the mean score dropped from 0.214 to 0.170. Check convergence before adopting it. This is Ascend-specific.

### 🟡 Medium Priority

- Fix a **vLLM** **rollout** weight-sync failure by disabling per-bucket completeness checks for all unquantized, non-LoRA bucketed syncs, by *Zhang Lei* [ebbb6a8](https://github.com/verl-project/verl/commit/ebbb6a8c76dd6e48e1b2c2dfc9e5fdc714ca43bf)

    Fixes failures when shards of a fused projection land in adjacent buckets on non-MTP models. Disk loading, LoRA sync and quantized models keep their checks.

- Support recursive nested dict overrides in `update_model_config` by *Zhang Lei* [8fe1cc2](https://github.com/verl-project/verl/commit/8fe1cc2a81fb97858342081de4aec0ecb7b3f3cd)

    Overrides such as `+actor_rollout_ref.model.override_config.rope_scaling.factor=4.0` now merge into the existing dict instead of raising `AttributeError`.

- Deduplicate image placeholders in **SGLang** rollout requests to fix prompt-logprob length mismatches by *yqin* [056ac8e](https://github.com/verl-project/verl/commit/056ac8ecb22b7af49cb6ed5daabf7fe7252c362d)

    Fixes assertion failures in image-only Qwen **multi-turn** and on-policy **distillation** runs. No config change is needed. A full H20 validation run was still pending at merge time.

- Register Mooncake checkpoint-engine buffers in a single ACL huge-page region on Ascend NPU by *lxb007981* [9326c6e](https://github.com/verl-project/verl/commit/9326c6ee8c988e35461a8ca9550ffa678492938f)

    Fixes IPC export failures during **checkpoint**-engine weight sync on NPU. It requires `torch_npu` and pyACL, and uses slightly more memory. Non-NPU paths are unchanged.

- Add a Qwen3-30B-A3B 32K score-centering recipe, an EOS reward manager, and AIME/DAPO-Math data guides by *Shawn/Yuxuan Tong* [4220bd9](https://github.com/verl-project/verl/commit/4220bd9c3e0b98994e50949fd3256b8b6a954ec1)

    Adds an **RLOO** recipe that runs on Megatron, VeOmni or FSDP2, with optional TIS/MIS **importance sampling**, plus `EOSNaiveRewardManager`, which penalizes trajectories that never emit EOS. The change is purely additive and was validated on 64×H100. It has no ROCm testing.

- Fix the TPU SFT recipe by enabling SimpleFSDP sharding in the torchtitan example script by *Jialei Chen (Google)* [506f2fa](https://github.com/verl-project/verl/commit/506f2fae7c7bd3edb5e795433817c1c35250cf03)

    `examples/tpu/sft/run_qwen3_0_6b_torchtitan.sh` no longer fails during engine init with a `fully_shard` `ValueError`.

- Add Ascend v0.10.0 release Docker images (A2/A3/A5) and replace the v0.9.1 builds by *wjz* [727af8a](https://github.com/verl-project/verl/commit/727af8a720ad3576bea874dc6fbd2be7176dc235)

    The new images require CANN 9.2.1 (with vLLM 0.30.0). The v0.9.1 images will no longer be rebuilt.

- Bump MindSpeed-Bridge to 26.3.0_v0.5.0 in the Ascend Dockerfiles, install script and docs by *wjz* [07943ee](https://github.com/verl-project/verl/commit/07943ee524d6ba39c15b8edc202e01b0be04be57)

    Fixes an FLA NPU incompatibility. Ascend users should rebuild their images or reinstall.

- Upgrade SGLang to v1.0.0 in the Ascend A2/A3 Docker images by *fangweii1* [24385f9](https://github.com/verl-project/verl/commit/24385f9dea3c6a746e6e71cff1751fe0352348a7)

    The images build on CANN 9.1.0 with the new `mfcli kernel install` flow and pin Transformers to 5.12.1. Rebuild the images and verify them on A2/A3 hardware.

- Publish the CANN 9.1.0 SGLang Ascend images under the standard `latest-sglang-910b-ubuntu` and `latest-sglang-a3-ubuntu` tags by *fangweii1* [de8f154](https://github.com/verl-project/verl/commit/de8f154dfbff7d66305b4fb6a15911338fbfb024)

    The `latest` tags will move to CANN 9.1.0. Pin a versioned tag if you need CANN 8.5.

### 🟢 Low Priority

- Add docs and an example script for zero-mismatch DeepSeek-V4/V4.1 LoRA **GRPO** with RL-Kernel by *Kai-Jie Lin* [60b4816](https://github.com/verl-project/verl/commit/60b4816db71ea890d50886d07c77895456a3421a)

    Docs and example only. The guide targets NVIDIA Hopper and pins verl to a commit from PR #7483.

- Add Step 0 baseline points to the score-centering AIME 32K trajectory figure by *Shawn/Yuxuan Tong* [8ab98b9](https://github.com/verl-project/verl/commit/8ab98b9b57fc120fa336309b140d13cb46c5f59c)

    Docs-only figure update.

- Correct the Ascend tutorial docs (parameter paths, install steps, CI guide and example configs, in English and Chinese) by *renjunying2 (Huawei)* [b4f5250](https://github.com/verl-project/verl/commit/b4f52505b4ea215ac98b680bdd93a3eb99d604e6)

    Docs only. Also adds a 950PR/950DT install guide.

- Fix the Ascend docs by pinning the Qwen3.5 Megatron NPU guides to the v0.9.1 install script by *renjunying2 (Huawei)* [33b54d4](https://github.com/verl-project/verl/commit/33b54d4359bd8e59d9c4b4f5a9b0286cdfbc1917)

    Docs only. The multi-node guides now warn that the startup script clears Python processes and **Ray** state.

- Add new verl logo SVGs, remove the legacy `logo.png`, and update the README header by *Joel (ByteDance)* [045312e](https://github.com/verl-project/verl/commit/045312e3c18124a0343c38c40eaf4031464e6830)

    Branding only.

- Add PNG versions of the verl icon and light/dark logos by *Joel (ByteDance)* [71f2736](https://github.com/verl-project/verl/commit/71f2736112a0b8605302b5016f3da2136cc040fc)

    Static assets only.

- Recommend Ascend PR CI workflows from nightly coverage maps, replacing the static path filters for three workflows, by *lxb007981* [acaee21](https://github.com/verl-project/verl/commit/acaee214fc1a9af4802718effb02e6995a30dfab)

    CI only. Contributors touching Megatron, SFT or reward-model code will see a different Ascend CI selection on their PRs.

- Split the Ascend NPU CI unit tests across a new 2-NPU job and the existing 16-NPU job by *lxb007981* [43c0585](https://github.com/verl-project/verl/commit/43c0585761a976b722151ae353dc71a35c1140da)

    CI only.

- Move selected vLLM Ascend CI tests to a new 2-NPU runner and measure abort latency on a warm batch by *lxb007981* [27f5353](https://github.com/verl-project/verl/commit/27f535375513cd42974114b78c5a87dd7a3eb4cf)

    CI only. The **rollout** abort timing check should be less flaky.

- Move CPU-only unit tests off the NPU runners by renaming them to `*_on_cpu.py` by *lxb007981* [9531a1d](https://github.com/verl-project/verl/commit/9531a1d26a4c0532682c09bfce4d30618587c065)

    CI and tests only.

- Use generic Ascend A3 runner labels (dropping the `800i` qualifier) across the Ascend CI workflows by *lxb007981* [626b055](https://github.com/verl-project/verl/commit/626b055407dd74a9a2cd5115fb753e48f2ea90b1)

    CI only.

- Reduce retained storage for Ascend CI coverage artifacts by *lxb007981* [9af93f5](https://github.com/verl-project/verl/commit/9af93f5a4517791cad6ee9ba5cc3ef573d003fe0)

    CI only. Workload archives are now kept for 2 days instead of 14.

- Fix the Ascend NPU precision-test CI by setting `coverage-dir: ./coverage` by *lxb007981* [2e0b1ba](https://github.com/verl-project/verl/commit/2e0b1ba5378e1c2ef2c90d838aaf66f646ccf0d5)

    CI only. Workflow recommendations are no longer hidden.

- Create the pytest temp directory before the Ascend model engine CI tests by *lxb007981* [9f1491d](https://github.com/verl-project/verl/commit/9f1491d942859d2bd75034c03a363deaeb96e69f)

    CI only.

- Fix the Ascend doc-translation CI workflow so it syncs with upstream and builds a clean PR by *zery00568* [b75dd5f](https://github.com/verl-project/verl/commit/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37)

    CI only.

- Fix the translate_ascend doc workflow so it no longer fails when Actions can't create the PR by *zery00568* [da2978e](https://github.com/verl-project/verl/commit/da2978ea1dff19a50f3e19606c31db41f785eb78)

    CI only.

## Newly Submitted Issues

These are user reports. Unless noted otherwise, none of them is a confirmed regression.

**Training and RL algorithms**

- [#9032](https://github.com/verl-project/verl/issues/9032) (open): The reporter shows that with `algorithm.use_kl_in_reward=True`, only `kl_penalty=kl`/`k1` produces the reverse-**KL** policy gradient. The `abs`, `mse` and `low_var_kl` options (and their `+` variants) give gradients that are nearly orthogonal to the KL gradient and much weaker near the reference, so the penalty barely pulls the policy back. The reporter proposes rejecting these options in config validation, which would be a breaking change.
- [#9086](https://github.com/verl-project/verl/issues/9086) (open): The FSDP non-fused log-prob path divides bf16 logits by a temperature that has also been rounded to bf16. At temperature != 1, actor log-probs then differ from vLLM's. This affects OTB, FSDP score centering and per-sample temperature setups that rely on this path.
- [#9087](https://github.com/verl-project/verl/issues/9087) (closed): The fused TileLang log-prob kernel, the default on NVIDIA, returned positive log-probs for 21.6% of tokens on v0.10.0. Merged commit [6e66ef7](https://github.com/verl-project/verl/commit/6e66ef71e17522d5c5254267f4d4924d9988f0f2) above references this issue.
- [#9064](https://github.com/verl-project/verl/issues/9064) (closed): `linear_cross_entropy` with `impl_backend="triton"` reportedly reads uninitialized memory (producing NaN sums) and gives non-zero log-probs and gradients for `-100` labels. No merged commit in this window explicitly references it.
- [#9063](https://github.com/verl-project/verl/issues/9063) (closed): Qwen3.5 / Qwen3.5-MoE packed FSDP training dropped `cu_seqlens`, so sequences leaked into each other. Merged commit [86ffcab](https://github.com/verl-project/verl/commit/86ffcab9fd15a23542824acf9a230943382fccb3) above addresses the same problem.
- [#9075](https://github.com/verl-project/verl/issues/9075) (open): A performance report on Megatron MoE R3 (`routed_experts`) with TransferQueue. At long sequence lengths, repeated CPU jagged copies (3× host memory) and redundant pulls reportedly dominate the data-plane time. Companion PR #9076 is open and is not part of this digest.

**Rewards, examples and configuration**

- [#9059](https://github.com/verl-project/verl/issues/9059) (open): V1 PPO accepts legacy `reward_model.reward_manager`, `reward_model.reward_kwargs` and `custom_reward_function` overrides without error, but never applies them. According to the report, shipped launchers that configure **DAPO** this way silently train with the naive reward manager and no overlong penalty.
- [#9070](https://github.com/verl-project/verl/issues/9070) (open): The GDPO example and two Qwen3.5 **GRPO** example launchers point to reward files that don't exist, so they fail with `FileNotFoundError`. The reporter attributes the GDPO case to #8978.
- [#9138](https://github.com/verl-project/verl/issues/9138) (open): A nested `size` in `data.mm_processor_kwargs` reaches Transformers as an OmegaConf `DictConfig`, which fails the processor's validation for multimodal inputs.

**Distributed execution, checkpoints and memory**

- [#9052](https://github.com/verl-project/verl/issues/9052) (open): A tracking issue listing 27 control-plane and lifecycle bugs the reporters reproduced on v0.9.1 and main. They cover **checkpoint** publishing races, a missing FP16 GradScaler state, worker-group liveness hangs, SGLang/TRT-LLM rollout lifecycle problems, and agent-loop metric errors. The reporters say 9 have local patches ready.
- [#9071](https://github.com/verl-project/verl/issues/9071) (open): `max_actor_ckpt_to_keep` / `max_critic_ckpt_to_keep` are not enforced across resumes in the PPO trainer, so each restart leaves old checkpoints behind and disk usage grows.
- [#9178](https://github.com/verl-project/verl/issues/9178) (open): On a single rank with FSDP1 (`use_orig_params=False`), `offload_fsdp_model_to_cpu` reportedly frees no parameter memory until a forward pass runs, so two copies can stay allocated during colocated **rollout**.
- [#9144](https://github.com/verl-project/verl/issues/9144) (open): FSDP2 initialization reportedly fails in two cases: with nested embeddings, because a parent and its child are both sharded, and on Transformers 5.26, which auto-enables hub kernels on meta tensors. Seen in a downstream Qwen4-MoE SFT setup.

**Rollout backends**

- [#9065](https://github.com/verl-project/verl/issues/9065) (open): SGLang sparse delta weight sync (`apply_delta`) reportedly applies the transform twice to parameters that are transformed at load time, such as Mamba's `A = -exp(A_log)`, which corrupts unchanged values.
- [#9163](https://github.com/verl-project/verl/issues/9163) (open), [#9162](https://github.com/verl-project/verl/issues/9162) (closed, duplicate): Multi-node SGLang DP Attention startup can fail because verl reserves only the rendezvous port, not the auxiliary ports derived from it. The reporter says there is no clean upstream reproduction yet. #9162 was a repost from the wrong account.

**Community and docs**

- [#9022](https://github.com/verl-project/verl/issues/9022) (open): The "Ask AI" chatbot on the readthedocs documentation site has stopped responding.
- [#9161](https://github.com/verl-project/verl/issues/9161) (open): The Slack invite links in the README and docs reportedly no longer work for non-corporate emails. The user is asking for an invitation.

## Stats
- **Total Commits**: 41
- **Analyzed Commits**: 41
- **Active Contributors**: 19
- **Files Changed**: 347 (summed over per-commit `--shortstat` counts; a file touched by several commits counts each time)
- **Training-Specific Commits**: 9 (22.0% of total)
- **New Issues**: 18 (14 open, 4 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
