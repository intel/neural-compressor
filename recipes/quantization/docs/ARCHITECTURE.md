# Architecture

`inc_auto_quant` runs a post-training quantization sweep with AutoRound through
Intel Neural Compressor. For one model it builds a list of candidate
quantization configurations, quantizes them one at a time, evaluates each against
the unquantized model on a fixed benchmark, and selects one checkpoint. Every step
writes a JSON artifact with a SHA-256 record, so an interrupted run can be
resumed and a finished run can be audited.

This document describes the components, the order in which a run executes them,
the files a run writes, and the rules that keep results comparable. Field
reference and usage are in [`USAGE_GUIDE.md`](USAGE_GUIDE.md).

## 1. Components

```mermaid
flowchart LR
    CLI["inc-quant CLI<br/>(cli.py)"] --> ENG["AutoQuantWorkflow<br/>(engine.py)"]
    ENG --> INS["Model inspection<br/>(inspection.py)"]
    ENG --> CAN["Candidate composition<br/>(candidates.py, recipe_catalog.py)"]
    ENG --> SWP["Sweep executor<br/>(sweep.py)"]
    SWP --> ARA["AutoRound adapter<br/>(backends/autoround.py)"]
    SWP --> EXC["Export repair and audit<br/>(export_check.py, inspection.py)"]
    SWP --> QDA["KL proxy scoring<br/>(qda.py, prune.py)"]
    SWP --> EVL["Benchmark evaluation<br/>(benchmark_evaluator.py, thinking.py)"]
    SWP --> PRF["Throughput probe<br/>(performance.py)"]
    SWP --> GC["Checkpoint retention<br/>(gc.py)"]
    ENG -. optional .-> ADV["Advisors and repair<br/>(advisor/, repair.py, patch.py)"]
    ENG --> ART["ArtifactStore<br/>(artifacts.py, contracts.py)"]
```

| Component | Responsibility |
|---|---|
| `cli.py` | `inc-quant` subcommands: `inspect`, `audit`, `plan`, `run`, `resume`, `status`, `gc`. |
| `engine.py` | `AutoQuantConfig` (the run specification), preflight, plan freezing, approval pause/resume, repair dispatch. `AutoQuantWorkflow` is the only entry point that executes a run. |
| `sweep.py` | Per-candidate execution, baseline cache, accuracy gate, budget, selection, streaming checkpoint retention. |
| `inspection.py` | Reads `config.json`, the safetensors index and the safetensors headers (locally or through HTTP range requests) without loading weights; classifies module families; audits an exported checkpoint. |
| `candidates.py`, `recipe_catalog.py` | Built-in candidate presets per scheme and the catalog of curated AutoRound recipes. |
| `backends/autoround.py` | Runs AutoRound for one candidate, records the effective arguments in `quantization_run.json`, converts to and from `neural_compressor.torch.quantization.AutoRoundConfig`. |
| `export_check.py` | Deterministic fixes to an exported checkpoint (missing `config.json` keys, index `total_size`, `chat_template.jinja`) and a NaN/Inf/zero scan of scale tensors. |
| `qda.py`, `qda_cli.py`, `prune.py` | KL-divergence proxy score against the source model, used to observe or to prune candidates before the full benchmark. |
| `benchmark_evaluator.py`, `thinking.py` | `lm_eval` and `evalscope` drivers against a vLLM runtime; thinking-mode resolution and per-mode scoring. |
| `performance.py` | Paired offline vLLM generation throughput for baseline and candidate, run in a subprocess. |
| `gc.py` | Deletes candidate weight files according to `checkpoint_retention`, keeps all JSON. |
| `advice.py`, `advisor/`, `evaluation_advisor.py`, `repair.py`, `patch.py` | Optional LLM advisors, their request/response validation, the failure classifier, the repair budget and the `git worktree` patch executor. Disabled by default. |
| `artifacts.py`, `contracts.py` | Canonical JSON, SHA-256 identities, atomic writes and the per-directory `artifact_manifest.json`. |

The package imports with the Python standard library only. `torch`,
`auto-round`, `vllm`, `lm_eval` and `evalscope` are imported when a stage needs
them, or run in subprocesses. `inspect`, `plan`, `status` and `audit`
therefore work on a machine without a GPU.

## 2. Run sequence

### 2.1 `inc-quant plan`

1. Load and validate `AutoQuantConfig`. Unknown top-level fields and non-boolean
   flags are rejected.
2. Inspect the source model (header-only) and write `inspection.json`.
3. Compose the candidate list. Explicit `candidates` are used as given; otherwise
   built-in presets are generated for `schemes`. `ignore_layers` is merged
   into every candidate's `ignore_layers`.
4. When `candidate_order` is `"scheme"`, sort candidates by scheme
   (`MXFP8`, then `FP8`/`FP8_STATIC`, `W8A16`, `MXFP4`, `NVFP4`, `W4A16`, others),
   then RTN before tuned, then recipe-derived before ad hoc, then input order.
5. Run preflight (GPU count from `nvidia-smi`, `auto-round` and `vllm` installed,
   free disk against an estimate, model reachable) and write `preflight.json`
   and `env_lock.json`.
6. Freeze `workflow_plan.json`, which carries `plan_id` and `execution_id` (§4).

### 2.2 `inc-quant run`

1. Re-read the frozen plan. If `preflight_strict` is true and preflight did not
   pass, end with status `blocked`.
2. For each permission the plan needs (`trust_remote_code`, a reviewed code
   patch): under `approval_policy: gated`, write `pending_approval.json` and exit
   with code 20; under `deny`, end with status `blocked`; under `auto`, continue.
3. Evaluate the baseline once per evaluation protocol and cache it (§3.3).
4. For each candidate, in plan order, run the stages in the table below. A
   candidate's `result.json` is written after each stage, so `resume` restarts
   at the first incomplete candidate.
5. Select the winner (§3.4), write `sweep/sweep_report.json` and
   `sweep/best_recipe.json`, apply the final retention policy, and write
   `workflow_report.json`.

| Stage | What happens | Output in `sweep/candidates/<id>/` |
|---|---|---|
| `quantize` | AutoRound with the candidate's arguments | `quantized/`, `quantization_run.json` |
| `audit` | Export repair, then structure audit: shard coverage, byte offsets, at least one packed layer, consistent schemes across fused `qkv_proj`/`gate_up_proj`, scale-tensor scan | `export_repair.json` (when a repair was applied) |
| `qda` | Optional KL proxy score; in `prune` mode only the shortlist continues | `qda/` |
| `evaluate` | Benchmark per thinking mode, gate against the baseline; optional throughput probe | `eval/`, gate in `result.json` |
| `close` | Record the final state; stream retention deletes weights the policy no longer needs | `result.json` |

A candidate ends in one of `done`, `failed`, `deferred`, `skipped_budget` or
`skipped_incompatible`.

### 2.3 Failure handling

When a stage raises, the engine classifies the error (for example
`kv_cache_oom`, `vllm_block_alignment`) and, if `heuristic_repair` is true or
a repair advisor is configured, proposes one repair action within
`repair_budget`:

| Action | Effect | Requires approval |
|---|---|---|
| `adjust_serving_compat` | Change serving arguments (memory utilization, max length, eager mode) and retry evaluation on the same checkpoint | no |
| `adjust_candidate_config` | Change the candidate's quantization arguments, delete its weights and re-quantize | no |
| `apply_reviewed_patch` | Apply a code patch in a temporary `git worktree`, test it there, and expose it to child processes through `PYTHONPATH` | yes |

A repair action may not change the evaluation protocol: `tasks`, `driver`,
metrics, `num_runs`, `temperature`, `top_p`, `max_tokens`, `tolerable_loss`
and `selection` are rejected by `validate_repair_plan` and
`validate_evaluation_advice`. The repository working tree is never modified.

## 3. Evaluation rules

### 3.1 Thinking modes

`serving.thinking_mode` is `on`, `off`, `both` or `auto`. `auto` resolves to
`on` and `off` when the chat template accepts `enable_thinking`, and to `on`
otherwise. Baseline and candidate are evaluated in the same modes.

### 3.2 Accuracy gate

For each mode the relative loss is

```text
loss = (baseline - candidate) / |baseline|      (higher-is-better metrics)
loss = (candidate - baseline) / |baseline|      (lower-is-better metrics)
```

When tasks mix both directions, the per-task losses are averaged. A mode passes
when `loss <= tolerable_loss`. The candidate's gate is the worst mode:
`PASS` only if every mode passes, `FAIL` if any mode fails. The gate is
`INCONCLUSIVE` when baseline and candidate differ in metric names, sample
counts or sample fingerprints, when the baseline score is zero, or when a mode
is missing on either side. `tolerable_loss: null` disables the gate.

### 3.3 Baseline cache

The baseline is keyed by the model, the source fingerprint from inspection, the
run-level `evaluation_id` and the candidate's `eval_args`. The run-level
`evaluation_id` is the string given in `AutoQuantConfig`, or
`<driver>:<task1-task2-…>:v1` when it is omitted. The key does **not** cover
other benchmark or serving settings (`batch_size`, `max_model_len`,
`generation_config`, `thinking_mode`, …). When several runs share
`baseline_cache_dir` with different settings, give each setting its own
`evaluation_id`. The cache lives in `<workdir>/baselines/` unless
`baseline_cache_dir` points elsewhere.

Each `EvaluationResult` also records an evaluator-level
`details.evaluation_id`. It is a SHA-256 of the benchmark protocol
(`BenchmarkEvalConfig` without `timeout_s`), the driver script digest and the
runtime environment identity. Use it to check that two stored scores come from
the same protocol and environment.

### 3.4 Selection

Only candidates in state `done`, with a complete checkpoint, a finite score and
gate `PASS` (or no gate) are eligible.

| `selection` | Winner |
|---|---|
| `accuracy` | Highest score (lowest for lower-is-better metrics); ties go to plan order |
| `accuracy_then_throughput` | Highest score; among equal scores, highest throughput |
| `throughput` | Highest throughput |
| `balanced` | Highest `0.5 * normalized accuracy + 0.5 * normalized throughput` |

The throughput-based modes require every compared candidate to have a positive
throughput measured under the same protocol. Otherwise selection is
`inconclusive` and no candidate is chosen.

## 4. Identities

All artifacts are serialized as canonical JSON (UTF-8, sorted keys, compact
separators, ASCII escapes, trailing newline, non-finite numbers rejected).

| Identity | Computed from | Used for |
|---|---|---|
| `candidate_id` | `<name>--` + first 12 hex digits of SHA-256 of the candidate config | Directory names; two candidates with the same config collide on purpose |
| `plan_id` | SHA-256 of the frozen plan without execution-only fields (`output_dir`, `baseline_cache_dir`, `resume`, `retry_failed`, `checkpoint_retention`, `stop_on_first_pass`) | `resume` refuses a plan that changed |
| `execution_id` | SHA-256 of the pinned runtime, hardware (GPU model, count, TP size) and software versions | Detects a changed environment between runs |
| `evaluation_id` (run level) | Given in the spec, or `<driver>:<tasks>:v1` | Part of `plan_id` and of the baseline cache key |
| `details.evaluation_id` (evaluator level) | SHA-256 of the benchmark protocol (excluding `timeout_s`), driver script and environment | Shows whether two stored scores are comparable |
| `request_sha256`, `action_sha256` | Canonical advisor request or repair action | Binds advisor answers to requests; stops repeated identical repairs |

Each directory that holds artifacts has an `artifact_manifest.json` with the
path, SHA-256, size, producer and inputs of every file. On resume an artifact is
reused only if its recorded inputs match.

## 5. Workdir layout

```text
<workdir>/
├── spec.json                   AutoQuantConfig as loaded
├── inspection.json             header-only model inspection
├── preflight.json, env_lock.json
├── workflow_plan.json          frozen plan (plan_id, execution_id, candidates)
├── approvals.json              approvals granted through `resume --approve`
├── pending_approval.json       present while a run waits for approval (exit 20)
├── workflow_report.json        final status, best candidate, unresolved issues
├── artifact_manifest.json
├── advisor/                    advisor outputs (e.g. evaluation_advice.json), when enabled
├── invocations/                redacted advisor requests/responses, when enabled
├── baselines/                  <key>.json per evaluation protocol; runs/<key>/ logs
├── performance/baseline/       cached baseline throughput, when throughput is measured
└── sweep/
    ├── plan.json
    ├── sweep_report.json       every candidate's state, gate, score; the selection
    ├── best_recipe.json        the selected candidate's config and scores
    ├── gc_summary.json
    ├── qda/reference.json      KL reference, when QDA is enabled
    ├── shortlist.json          QDA shortlist, in prune mode
    └── candidates/<name>--<hash>/
        ├── quantized/          checkpoint (weights deleted by retention unless kept)
        ├── quantization_run.json
        ├── export_repair.json  present when an export repair was applied
        ├── gc_receipt.json     files deleted by retention, with sizes and SHA-256
        ├── result.json
        ├── attempt-<n>.json    one record per attempt
        ├── qda/                KL score, when QDA is enabled
        └── eval/               raw lm_eval / evalscope output and server logs
```

`workflow_report.json` `status` is `completed`, `paused_approval`, `blocked` or
`failed`. Exit codes: 0 completed, 2 error or blocked, 20 waiting for
approval; `inc-quant audit` returns 1 when the checkpoint fails the audit.

## 6. Integration with Neural Compressor

- `neural_compressor.torch.quantization.AutoRoundConfig` exposes
  `layer_config`, `ignore_layers`, `recipe`, `alg_configs`, `model_free` and
  `reloading` in addition to the scheme and calibration arguments.
- `AutoRoundQuantizer._build_autoround_init_kwargs` passes explicit
  `alg_configs` through, maps `model_free=True` to RTN, and keeps
  `SignRoundConfig` as the default when neither is given.
- `backends.autoround.to_inc_autoround_config` and
  `from_inc_autoround_config` convert between a candidate config
  (`sym`, `data_type`, `act_data_type`, `low_cpu_mem_usage`) and
  `AutoRoundConfig` (`use_sym`, `dtype`, `act_dtype`, `use_layer_wise`)
  without importing `torch`.

The sweep itself calls AutoRound directly through `AutoRoundAdapter`. The
`AutoRoundConfig` conversion lets a selected candidate be replayed through the
standard Neural Compressor API.
