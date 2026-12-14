# Release Report — `inc_auto_quant` 0.1.0

## Summary

`inc_auto_quant` (`0.1.0`, contract version `1.0.0`) delivers a deterministic AutoRound post-training quantization sweep engine, CLI (`inc-quant`), schema-bound inner advisor framework, and bidirectional `neural_compressor.torch.quantization.AutoRoundConfig` integration.

- Control-plane imports remain dependency-free (`inc_core_required_at_import: false`).
- `neural_compressor.torch` `AutoRoundConfig` and `AutoRoundQuantizer` natively pass through `layer_config`, `ignore_layers`, `recipe`, `alg_configs`, `model_free`, and `reloading` (`inc_core_modified: true`).

---

## Delivered Subsystems

| Subsystem | Public Entry Points |
|---|---|
| Cryptographic Contracts & Storage | `canonical_json_bytes`, `sha256_bytes`, `candidate_id`, `plan_id`, `execution_id`, `ArtifactStore` |
| Header-Only Inspection & Export Audit | `inspect_autoround_model`, `inspect_model_details`, `detect_alignment_risks`, `repair_exported_checkpoint`, `audit_autoround_export`, `spot_check_scale_tensors` |
| AutoRound & INC Core Bridge | `AutoRoundAdapter`, `AutoRoundQuantizeExecutor`, `to_inc_autoround_config`, `from_inc_autoround_config` |
| Candidate Composition & Catalog | `build_scheme_candidates`, `build_algorithm_candidates`, `compose_candidates`, `RecipeCatalog` |
| Sweep Execution & Streaming GC | `plan_sweep`, `execute_sweep`, `select_best`, `apply_retention_policy` |
| Formal Benchmark & Thinking Modes | `BenchmarkEvalConfig`, `make_benchmark_eval_fn`, `resolve_thinking_modes`, `VllmRecipe`, `resolve_recipe` |
| Paired vLLM Throughput Probing | `PerformanceConfig`, `SubprocessPerformanceProbe`, `measure_pair`, `attach_performance_to_evaluation` |
| QDA KL Proxy & Validated Pruning | `QdaPolicy`, `QdaReferenceConfig`, `CliQdaScorer`, `select_shortlist`, `QdaPolicyValidation`, `execute_validated_prune` |
| Workflow Engine & CLI | `AutoQuantWorkflow`, `AutoQuantConfig`, `ServingSpec`, `WorkflowPermissions`, `PendingApproval`, `inc-quant` |
| Inner Advisors & Self-Healing | `AdvisorProfile`, `StructuredAdvisor`, `OpenAIHttpAgent`, `CodexCliAgent`, `CopilotCliAgent`, `KimiCodeCliAgent`, `CliEndpointProfile`, `AgentAnalysisAdvisor`, `AgentEvaluationAdvisor`, `AgentRepairAdvisor`, `PatchExecutor`, `HarborSandboxEnvironment` |

---

## Verification Summary

```bash
# 1. Control-plane, schema, manifest, and end-to-end mocked workflow suite
cd recipes/quantization
PYTHONPATH=. pytest -p no:cacheprovider

# 2. Neural Compressor core AutoRound CPU unit suite (GPU-isolated)
cd ../..
CUDA_VISIBLE_DEVICES="" pytest -p no:cacheprovider test/torch/quantization/test_autoround_cpu.py \
  -k "build_autoround_init_kwargs or is_autoround_string_model_reference or autoround_model_reference or prepare_with_string_model or model_free_with_string_model"
```

- `recipes/quantization/tests`: **244 passed** (validating all JSON Schemas, golden fixtures, canonical SHA-256 digests in `artifact_manifest.json`, per-thinking-mode gating, Pareto-safe `"balanced"` streaming GC, pure-Python scale `NaN`/`Inf` decoding, post-export repair, and 3-tier self-healing).
- `test/torch/quantization/test_autoround_cpu.py`: **11 passed** (covering `SignRoundConfig` backward compatibility, explicit `alg_configs` / `recipe` passthrough, `model_free=True` RTN routing, and string model path `reloading=False` handling).
- Hardware validation performed during development:
  - `Qwen4-35B-A3B` 20-candidate `MXFP4` / `MXFP8` sweep on NVIDIA H200 with vLLM and Codex advisor (`docs/REAL_RUN_USAGE_CODEX.md`);
  - `Qwen3-1.7B-Base` `W4A16` sweep, export audit, `lm-eval` `piqa`, and `qda-kl` reference/self-check/score;
  - Codex, Copilot CLI, and Kimi Code `--version` preflight and `wire.jsonl -> ATIF v1.6` trajectory conversion.

---

## Fault-Handling Matrix

| Scenario | Deterministic Behavior |
|---|---|
| Preflight check fails (`gpu`, `auto_round`, `vllm`, `disk`, `model`) | With `preflight_strict: true` (default), `run` ends `blocked` with exit code `2` before quantization; `plan` still writes the plan |
| Privileged action under `approval_policy="gated"` | Writes `<workdir>/pending_approval.json` and exits with code `20` (`EXIT_PENDING_APPROVAL`) |
| Single candidate fails quantization, audit, or evaluation | Candidate recorded as `failed` (with `attempt_history`), shards reclaimed by GC, remaining candidates continue |
| Exported checkpoint has `0` quantized layers, fused QKV mismatch, or `NaN`/`Inf`/zero scales | Rejected by `audit_autoround_export` prior to vLLM loading; eligible for Tier-2 cross-phase re-quantization |
| Single Thinking mode (`on` or `off`) exceeds `tolerable_loss` | Candidate gated `FAIL` by worst-mode relative degradation check |
| Sweep budget (`max_trials`, `max_hours`, `no_gain_patience`) exhausted | Remaining candidates marked `skipped_budget`; prior validated winner preserved |
| `qda-kl` unavailable or custom tokenizer incompatible | Falls back to `full_eval` (`coverage="full"`) when `fallback="full_eval"`, or fails closed when `fallback="fail"` |
| Missing or mismatched `QdaPolicyValidation` in `prune` mode | Prune refused (`QdaError`) |
| Unpinned `vllm` version (`nightly` / `main` / `latest` without commit/digest) | Rejected (`RecipeError`) |
| Duplicate repair `action_sha256` or exhausted `RepairBudget` | Rejected without retry loop; recorded as blocking `UnresolvedIssue` |
| Unapproved or hash-mismatched patch proposal | Rejected before `git apply`; approved patches run only via isolated `git worktree` + `PYTHONPATH` overlay |
| Harbor not installed | `HarborSandboxEnvironment` raises `HarborUnavailable`; default `IsolatedWorkspaceEnvironment` unaffected |

---

## Known Boundaries

- Live Harbor container sandboxes require an externally installed Harbor package injected at runtime.
- `QdaPolicyValidation` datasets for `qda.mode="prune"` must be generated on the target hardware/runtime profile before enabling production pruning on a new model family.
- `RecipeCatalog` ships as an offline JSON snapshot and never scrapes remote recipe websites at runtime.
- The `gpu` preflight check counts devices with `nvidia-smi`. It counts every GPU on the host, ignores `CUDA_VISIBLE_DEVICES`, and fails on non-NVIDIA accelerators; use `preflight_strict: false` there.
- The baseline cache key uses the run-level `evaluation_id` (default `<driver>:<tasks>:v1`), which does not cover batch size, `max_model_len`, generation settings or thinking mode. Runs that share `baseline_cache_dir` with different settings need distinct `evaluation_id` values.
