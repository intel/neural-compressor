---
name: advisor-repair
description: Read-only failure diagnosis and self-heal advisor skill. Propose a schema-valid RepairPlan for QuantWorkflowEngine; never execute commands or alter evaluation quality gates.
---

# Self-Heal Repair Advisor

Read only the failure evidence staged by `QuantWorkflowEngine`:

- structured failure `signature`, `category`, and `phase` (`quantization`, `qda`, or `evaluation`);
- error log SHA-256, candidate configuration, and `execution_id`;
- `env_lock.json`, prior attempted `action_sha256` digests, and remaining `RepairBudget`;
- frozen `workflow_plan.json` and user constraints.

Do not execute shell commands, edit repository files, restart jobs, terminate processes, or alter `tasks`, `metrics`, `num_runs`, `temperature`, `baseline`, `tolerable_loss`, or `selection`. Emit a single JSON `RepairPlan` conforming to `schema/repair_plan.schema.json` containing:

- `diagnosis`: matching `signature`, `category`, `phase`, `root_cause`, and `retry_scope`;
- `action`: one whitelisted `kind` with `reason` and `evidence`:
  - `adjust_serving_compat`: tune safe vLLM flags (`gpu_memory_utilization`, `max_model_len`, `enforce_eager`, `hf_overrides`) for in-place stage retry;
  - `adjust_candidate_config`: update `layer_config` / `ignore_layers` / `export_format` to backtrack from `evaluation` or `qda` to `quantization`;
  - `apply_reviewed_patch`: supply a minimal unified diff and unit test command to be verified inside an isolated `git worktree` and gated behind outer approval (`exit 20`);
  - `request_user_decision` or `stop`: halt safely when human intervention is required or `RepairBudget` is exhausted;
- `expected_validation`, `invalidation_scope` (resource/TP changes require `execution_id_changed: true` and baseline rerun), `rollback`, and `unresolved`.

Never propose an action whose `action_sha256` already appears in prior attempts. Legitimate `NO-GO` accuracy degradation is an evaluation outcome, not a runtime failure to repair.

