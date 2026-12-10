# slime Weekly Digest - 2026-12-10

## Summary
Two training-correctness fixes landed this week. Built-in **TIS**/IcePop functions no longer change `pg_loss` and gradients when only `--get-mismatch-metrics` is set. The **Megatron** teacher server (**distillation**) no longer returns another request's log-probs after a **Ray** worker retry. Among newly submitted issues (reported, not confirmed or fixed), the most serious concerns are rollout log-prob errors under the documented reproducibility setup (FlashInfer 0.6.18), stale L3 HiCache KV blocks surviving **weight sync**, and a 38-item control-plane/lifecycle audit.

Source: [THUDM/slime](https://github.com/THUDM/slime), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last 7 day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): 2026-12-03T23:05:10Z through 2026-12-10T23:05:10Z. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

- Keep `--get-mismatch-metrics` metrics-only for built-in **TIS** functions (`vanilla_tis_function`, `icepop_function`) by *Junda Su* [7df01ea](https://github.com/THUDM/slime/commit/7df01ea056d34e0e04fbb43a575bff7608d8bc11)

    Fixes a policy-loss bug in the **Megatron** backend. Before this fix, `pg_loss` was multiplied by the TIS weights whenever `--get-mismatch-metrics` was set, even without `--use-tis`. That silently changed the loss and gradients, including in `use_rollout_logprobs` runs. The weights are now applied only with `--use-tis`, and the `tis`, `tis_clipfrac` and `tis_abs` metrics are still reported. **Runs that enabled mismatch metrics only for monitoring will see different training dynamics after upgrading.**

- Fix `megatron_server` returning the wrong request's log-probs after a **Ray** worker retry by *Junda Su* [238f6a2](https://github.com/THUDM/slime/commit/238f6a2fc8d6cdf7b2636f47b8d5e0eed9e816cb)

    Fixes log-probability correctness in the Megatron teacher server (**distillation** path). `SampleManager` now tracks in-flight batches by `batch_id` and tags each loop with an attempt id, so it no longer matches results by arrival order. Calls from a dead loop are rejected and late results are dropped. Requests orphaned by a restart now raise `RuntimeError` instead of silently returning wrong data, so callers of `get_result` should be ready to handle it.

### 🟡 Medium Priority

**Megatron teacher server robustness (distillation / weight sync).** Together with 238f6a2 above, these commits harden `megatron_server.py`:

- Fix Megatron teacher server startup crash by adding `SampleManager.register_training_actors` by *Junda Su* [d3be5dc](https://github.com/THUDM/slime/commit/d3be5dc13c74503ac3e46262fb01fdc8ece0fb18)

    `RayTrainGroup` registers every rollout manager, but the teacher server's `SampleManager` lacked this method, so startup crashed. The method now returns `update_weight_start_version` (default 0). This unblocks **distillation** setups and keeps **weight sync** versioning consistent with `RayTrainGroup._disk_weight_version`.

- Shield `megatron_server` disk weight updates from client disconnects by *Junda Su* [1b7af29](https://github.com/THUDM/slime/commit/1b7af295dcabbb56fc0fa451183517aac6826192)

    `update_weights_from_disk` now runs behind `asyncio.shield`. A client disconnect no longer cancels a **Megatron** **checkpoint** load partway through, and it no longer leaves the server stuck returning 503. The commit also fixes an `UnboundLocalError` on the cancellation path. Cancelled updates now report "update_from_disk cancelled" with status 503.

**Rollout and HTTP resilience:**

- Retire colocated **SGLang** engines whose **Ray** actor died, and keep the **rollout** health monitor running, by *Junda Su* [8361143](https://github.com/THUDM/slime/commit/83611437cca3de3acfd05e44c3a0d00c77224b7c)

    `ActorDiedError` during shutdown is now treated as a confirmed exit, and engine slots are always cleared after `ray.kill`, so `recover()` can refill them. The `RolloutHealthMonitor` thread survives failed retires. An unconfirmed server exit is raised at the next boundary check, so the GPU handoff to training still stops safely. Colocated runs with health checks enabled should see fewer stalls and fewer monitor-thread deaths after an engine crash.

- Stop retrying HTTP 4xx client errors (except 408/429) in `_post` by *morluto (repoprompt)* [8ec3d9e](https://github.com/THUDM/slime/commit/8ec3d9edd9d19ac08e989770dad502f9e3d4db89)

    `slime.utils.http_utils._post` now fails immediately on 400/404/422 and similar errors. Before this change, it retried up to 60 times. 408, 429 and 5xx responses are still retried. Malformed or rejected **rollout**/**SGLang** requests now surface errors quickly instead of stalling.

### 🟢 Low Priority

None. Each commit above also adds CPU-only tests that are wired into PR CI.

## Newly Submitted Issues

**Correctness concerns (reported, not verified by maintainers):**

- [#2609](https://github.com/THUDM/slime/issues/2609) (open): The reporter says the documented reproducibility setup (`--sglang-attention-backend flashinfer` on `slimerl/slime:latest`, SGLang 0.5.21 / FlashInfer 0.6.18) zeroes some attention rows on Qwen2.5. According to the report, an upstream FlashInfer bug causes **rollout** log-probs to be off by up to 12.8 nats and raises the rollout-vs-train mismatch KL in **GRPO** about 18x. Suggested fixes: move to SGLang ≥ 0.5.22 or FlashInfer ≥ 0.7.0, or use `fa3` on H100 in the meantime.
- [#2625](https://github.com/THUDM/slime/issues/2625) (open): `SGLangEngine.flush_cache()` reportedly clears only L1/L2 cache, not the L3 HiCache storage backend. If so, rollouts after a **weight sync** could reuse stale KV blocks computed under old weights, which would corrupt rollout log-probs and **R3** routing data for users who enable hierarchical cache with a storage backend. The reporter says a fix PR is coming.

**Health monitoring / lifecycle:**

- [#2599](https://github.com/THUDM/slime/issues/2599) (closed), [#2601](https://github.com/THUDM/slime/issues/2601) (open): Duplicate reports. In long-running jobs, a health check scheduled during an earlier paused **rollout** cycle reportedly fires after the engine resumes. It then returns `503 Service Unavailable` on `/health_generate`, and later requests fail with disconnects on some engines. The failure is intermittent, and no environment details were given.
- [#2612](https://github.com/THUDM/slime/issues/2612) (open): `AsyncRolloutWorker.close()` in fully-async rollout reportedly always uses a hard-coded 35 s join and ignores `--rollout-cleanup-timeout`. Shutdown can then fail with `TimeoutError` even when cleanup would finish within the configured budget. A CPU timeout check reproduces it; the end-to-end GPU fix is not verified.
- [#2605](https://github.com/THUDM/slime/issues/2605) (open): Tracking issue from an external audit listing 38 reproduced control-plane and lifecycle bugs (v0.4.0 → `main`). They fall into three areas: (1) weight sync, offload rollback, and checkpoint persistence (15); (2) distributed process groups, placement, and configuration (10); (3) rollout server, `ServingCluster`, and async lifecycle (13). Examples include a skipped `sleep()` rollback on exceptions under `--offload-train`, stateless-Adam checkpoint resume problems, and a `--ref-update-interval` reference model that isn't checkpointed. The authors ask maintainers how to split the work into issues and PRs.

**Configuration transparency:**

- [#2620](https://github.com/THUDM/slime/issues/2620) (open): The `--moe-token-dispatcher-type allgather` → `alltoall` rewrite in **Megatron** `validate_args()` reportedly runs even on dense models and is logged only at info level. The args dump then silently differs from the CLI. A fix is proposed in PR #2584.
- [#2621](https://github.com/THUDM/slime/issues/2621) (open): In-process **SGLang** engines reportedly override explicitly passed server args without warning. In one example, `--sglang-max-total-tokens 65536` became 262144. The issue proposes a warning for overridden explicit args (PR #2585).

**Performance requests (pipeline parallelism):**

- [#2627](https://github.com/THUDM/slime/issues/2627) (open): Proposes skipping loading and CP-slicing of score-centering and top-p replay tensors on non-last PP stages. This would save `(PP-1)/PP` of the related host RAM and storage I/O with identical numerics.
- [#2628](https://github.com/THUDM/slime/issues/2628) (open): Proposes slicing **R3** `rollout_routed_experts` to the local PP/VPP `layer_ids`. This would cut pinned host memory and copy volume by `(PP-1)/PP` per rank (for example, 4x at PP=4) for MoE routing replay.

## Stats
- **Total Commits**: 6
- **Analyzed Commits**: 6
- **Active Contributors**: 2
- **Files Changed**: 14 unique files (24 file changes across commits; +940 / −81 lines)
- **Training-Specific Commits**: 4 (66.7% of total)
- **New Issues**: 10 (9 open, 1 closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
