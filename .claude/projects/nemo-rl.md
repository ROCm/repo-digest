# NeMo-RL Project Configuration

## Repository
- **name**: NeMo-RL
- **path**: nemo-rl
- **url**: https://github.com/NVIDIA-NeMo/RL
- **branch**: main
- **issue_scope**: created

## Output
- **directory**: digests
- **filename_prefix**: digest

## Commit Scope

Only report commits already merged into `NVIDIA-NeMo/RL`'s `main` branch.
Use the checked-out `main` history as the source of truth. Exclude open or
draft PRs, closed-but-unmerged PRs, and commits only present on unmerged branches.
Do not describe proposed changes as available in NeMo-RL.

The generator uses `git log main --no-merges`: it analyzes the underlying
commits from merged branches, including commits landed through squash and
rebase merges, while skipping merge wrapper commits to avoid duplicate entries.
The rolling time window is based on commit timestamps, not PR creation dates.

## Issue Scope

Also summarize issues newly submitted to
[NVIDIA-NeMo/RL/issues](https://github.com/NVIDIA-NeMo/RL/issues) within
the same rolling time window, based on `created_at`. Include both open and
closed issues, with their state at collection time. Exclude pull requests
and older issues that were only updated during the window.

Read the collected issue data from `summaries/issues.json`. Keep issue reports
and feature requests separate from merged code changes: a reported problem is
not a confirmed regression, and a closed issue does not prove a fix has shipped.
Summarize each issue in English with its number, link, state, and user impact;
group related issues when helpful, retaining all issue links. Prioritize the
focus areas below, but include all newly submitted issues in the coverage.

## Focus Areas

Focus areas guide prioritization, not commit inclusion. Determine priority by
user impact; matching a path or keyword alone does not make a change High or Medium.

**Training and RL Algorithms** (highest priority):
- `nemo_rl/algorithms/*`
- `nemo_rl/models/policy/*`
- `nemo_rl/models/value/*`
- `nemo_rl/config/*`
- `examples/configs/*`
- `examples/run_*.py`

**Training Backends, Models, and Precision**:
- `nemo_rl/models/automodel/*`
- `nemo_rl/models/megatron/*`
- `nemo_rl/models/huggingface/*`
- `nemo_rl/modelopt/*`

**Generation, Rollout Recovery, and Agent Workflows**:
- `nemo_rl/models/generation/*`
- `nemo_rl/environments/*`
- `nemo_rl/experience/*` (rollout checkpointing and prefix recovery)
- `nemo_rl/evals/*`
- `examples/nemo_gym/*`
- `examples/swe_bench/*`

**Distributed Execution, Weight Synchronization, Data Plane, and Checkpoints**:
- `nemo_rl/distributed/*`
- `nemo_rl/data_plane/*` (NIXL data plane and SSD offload)
- `nemo_rl/weight_sync/*`
- `nemo_rl/utils/*`
- `nemo_rl/telemetry/*`

**Data, Deployment, Examples, and Compatibility**:
- `nemo_rl/data/*`
- `docker/*`
- `examples/*`
- `3rdparty/*`
- `pyproject.toml`
- `uv.lock`
- `ray.sub`
- `default_runtime_env.yaml`

## Keywords
PPO, GRPO, REINFORCE, RLOO, DAPO, GDPO, GSPO, SAPO, CISPO, DPO, MPO, SFT, reward model, distillation, on-policy distillation, cross-tokenizer distillation, off-policy, async, rollout, rollout correction, importance sampling, router replay, R3, multi-turn, agent, agent loop, trajectory, NeMo Gym, SWE, sandbox, advantage, KL, entropy, length penalty, AutoModel, Megatron, Megatron Bridge, FSDP, DTensor, tensor parallelism, pipeline parallelism, context parallelism, expert parallelism, sequence packing, dynamic batching, vLLM, SGLang, TensorRT-LLM, Dynamo, speculative decoding, EAGLE3, DFlash, DSpark, PD disaggregation, KV cache, Ray, SingleController, colocated, streaming, LoRA, MoE, VLM, multimodal, FP8, MXFP8, NVFP4, ModelOpt, quantization-aware training, weight synchronization, refit, NCCL reshard, sparse delta refit, checkpoint engine, NIXL, data plane, offload, token capture, checkpoint, rollout checkpointing, prefix recovery, fault tolerance, performance, memory, OOM, regression, Docker, uv, dependency, CUDA, NCCL, ROCm, AMD

## Emphasis
Explain what changed and what a NeMo-RL user needs to know before upgrading:
training correctness, algorithm and loss behavior, training/generation backend
compatibility, asynchronous rollout and policy consistency, weight synchronization,
throughput, memory use, precision, configuration migrations, and checkpoint recovery.
Include changes to agent environments, data pipelines, evaluation, and deployment
when they affect user workflows. Call out ROCm/AMD implications only when supported
by the diff; do not infer hardware support from generic GPU changes.
Include changes outside the focus areas when they matter to users.

Monitor `NVIDIA-NeMo/RL` only. Report dependency or submodule pointer updates
when present, but do not claim to monitor separate NeMo, AutoModel, Megatron,
Gym, or inference-backend repositories. Model support announced only on an
unmerged feature branch is not available on `main`.

## Language
Write summaries and impact paragraphs in English. Preserve code
identifiers, author names, links, and the required PRIORITY/ENTRY markers and
priority headings used by the agents.

## Priority Rules
- 🔴 **High**: Breaking APIs/configuration, training correctness regressions or fixes, major algorithm/backend features, substantial performance or memory changes, incompatible checkpoints or dependencies.
- 🟡 **Medium**: Other functional fixes, backend compatibility improvements, distributed execution changes, and refactors that affect user workflows.
- 🟢 **Low**: CI, tests, documentation-only updates, contributor tooling, formatting, and minor cleanups without runtime impact. Changes limited to CI, tests, or documentation remain Low even when their paths or keywords match a focus area.

## Digest Template

```markdown
# NeMo-RL {FREQUENCY} Digest - YYYY-MM-DD

## Summary
[Summarize the most important developments in 1–2 sentences.]

Source: [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL), branch: `main`.
Coverage: commits already merged into `main`, with commit timestamps in the last {days} day(s). Open and unmerged PRs are excluded.
Issues: newly submitted issues in the same window, including open and closed issues. Reported concerns and requests are not shipped changes.
Window (UTC): [start timestamp] through [end timestamp]. Issue states reflect collection time.

## Key Changes

### 🔴 High Priority

[High-priority entries, or "None" if there are no changes in this category.]

### 🟡 Medium Priority

[Medium-priority entries, or "None" if there are no changes in this category.]

### 🟢 Low Priority

[Low-priority entries, or "None" if there are no changes in this category.]

## Newly Submitted Issues

[English summaries of the collected issues, with links and open/closed states, or "No issues were submitted in this window" if the collected list is empty.]

## Stats
- **Total Commits**: X
- **Analyzed Commits**: X
- **Active Contributors**: X
- **Files Changed**: X
- **Training-Specific Commits**: X (Y% of total)
- **New Issues**: X (Y open, Z closed at collection time)

---
*Generated by [Claude Code](https://claude.ai/code). Verify key conclusions against the linked commits and issues.*
```

### Entry Format Rules
- Replace `{days}` with the requested number of days.
- Start each commit entry with `- `, followed by an English summary, `by *Author Name (Org)*`, and `[short-hash](full-commit-url)`.
- After a blank line, write one impact paragraph indented by four spaces.
- Count Analyzed Commits from the per-commit summaries. If it is below Total Commits, explicitly state that the report is incomplete; missing analyses do not imply no changes.
- If there are no commits, state "No commits already merged into main have commit timestamps within the last {days} day(s)" and use zeroed commit stats. Still summarize newly submitted issues and populate issue stats.
- Format issue entries as `- [#number](issue-url) (open/closed): English summary and reported impact.` Do not count issues as commits or imply that closing an issue means its fix was merged.
