# Architecture Reference

`inc_auto_quant` implements an auditable post-training quantization (PTQ) sweep engine on top of Intel Neural Compressor and AutoRound. Its architecture separates outer-agent orchestration from deterministic GPU execution so that untrusted or probabilistic LLM reasoning can assist with novel model architectures and runtime failures without ever mutating benchmark tasks, accuracy gates, or workspace source files.

---

## 1. Four-Plane System Architecture

```text
+-----------------------------------------------------------------------------------+
| PLANE 1: OUTER CONTROL BOUNDARY (Human Operator / Coding Agent)                   |
|   - Declarative input: QuantRunSpec JSON + optional AdvisorProfile JSON           |
|   - CLI surface: inc-quant {inspect, plan, run, resume, status, gc}               |
|   - Explicit pause protocol: exit code 20 + workflow/pending_approval.json        |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| PLANE 2: WORKFLOW ORCHESTRATION ENGINE (inc_auto_quant.engine / sweep / gc)       |
|   - Preflight & EnvironmentLock (GPU count, TP divisibility, peak disk estimate)  |
|   - Funnel candidate ordering (MXFP8 -> FP8-block -> W8A16 -> W4A16 -> MXFP4)     |
|   - Baseline caching, budget enforcement, fail-closed gating, Pareto selection    |
|   - Streaming checkpoint GC (best_only / shortlist_and_best / none / all)         |
|   - Bounded RepairBudgetTracker & 3-tier stage-repair router                      |
+--------------------+-----------------------------------------+--------------------+
                     | Hash-bound JSON requests / schemas      | Deterministic calls
                     v                                         v
+----------------------------------------+ +----------------------------------------+
| PLANE 3: INNER STRUCTURED ADVISORS     | | PLANE 4: DETERMINISTIC EXECUTION PLANE |
|   (Optional; zero-LLM path is default) | |                                        |
|   - ArchitectureAdvisor (analysis)     | | 1. Header-Only Model Inspection        |
|   - RuntimeEvalAdvisor  (evaluation)   | |    (config, index, Range headers)      |
|   - SelfHealAdvisor     (repair)       | | 2. AutoRound Quantization & INC Bridge |
|                                        | |    (AutoRoundAdapter / AutoRoundConfig)|
|   Transports:                          | | 3. Post-Export Repair & Sanity Audit   |
|   - DirectOpenAIAdvisor (openai_http)  | |    (export_check + scale NaN/Inf scan) |
|   - CLI Adapters (codex, copilot_cli,  | | 4. QDA KL-Divergence Proxy Scorer      |
|     kimi_code) in IsolatedWorkspace    | |    (observe / validated prune)         |
|   - Optional injected Harbor sandbox   | | 5. Benchmark & Thinking Dual-Mode Eval |
|   - PatchExecutor (isolated worktree)  | |    (lm_eval / evalscope + vLLM server) |
|                                        | | 6. Subprocess vLLM Throughput Probe    |
+----------------------------------------+ +----------------------------------------+
```

### Key Boundary Invariants

1. **Single Control Plane:** `QuantWorkflowEngine` and `execute_sweep` are the sole execution controllers. Outer agents invoke `inc-quant` subcommands and respond to `pending_approval.json`; they do not construct ad-hoc quantization or benchmark shell loops.
2. **Zero-Weight Control-Plane Import:** Importing `inc_auto_quant`, inspecting models, validating schemas, and freezing plans require only the Python standard library (`inc_core_required_at_import = false`). Heavy GPU dependencies (`torch`, `auto-round`, `vllm`, `lm_eval`, `evalscope`) are imported lazily or invoked in isolated subprocesses.
3. **Immutable Evaluation Semantics:** Neither inner advisors nor self-healing actions can modify `tasks`, `driver`, `metrics`, `num_runs`, `temperature`, `top_p`, `max_tokens`, `tolerable_loss`, or `selection`. Any response attempting to alter those fields is rejected by domain validators (`validate_evaluation_advice`, `validate_repair_plan`).
4. **Main-Tree Immutability:** Code patches (`apply_reviewed_patch`) are applied and tested exclusively inside temporary `git worktree` checkouts and injected into child processes via `PYTHONPATH` prefixing; the repository working tree is never modified.

---

## 2. End-to-End Candidate Lifecycle and Self-Healing Loop

```text
  [Source Model]
        |
        v
  inspect_autoround_model + inspect_model_details
  (Header-only classification + <128 microscaling alignment guard)
        |
        +---> status == "needs_review"? --(yes)--> ArchitectureAdvisor
        |                                          (Verified against real tensor_names)
        v
  compose_candidates + Funnel Sort + Freeze workflow_plan.json
        |
        v
  Evaluate Baseline Once (Cached by source_fingerprint + evaluation_id + eval_args)
        |
        v
  +================ PER-CANDIDATE STREAMING LOOP ================+
  |                                                              |
  |  1. Quantize (AutoRoundAdapter)                              |
  |        |                                                     |
  |        v                                                     |
  |  2. Deterministic Export Repair (export_check.py)            |
  |     - Restore stripped multimodal/nested config.json keys    |
  |     - Fill missing gate_up_proj extra_config                 |
  |     - Reconcile safetensors index metadata.total_size        |
  |     - Copy missing chat_template.jinja                       |
  |        |                                                     |
  |        v                                                     |
  |  3. Checkpoint & Scale Tensor Audit (inspection.py)          |
  |     - Verify shard coverage, byte offsets, packed layer > 0  |
  |     - Verify fused qkv_proj / gate_up_proj consistency       |
  |     - Pure-Python F32/F16/BF16/F64 scale NaN/Inf/zero check  |
  |        |                                                     |
  |        v                                                     |
  |  4. Optional QDA KL Proxy (qda.py / prune.py)                |
  |     - Prune mode skips Step 5-6 for non-shortlisted models   |
  |        |                                                     |
  |        v                                                     |
  |  5. Formal Benchmark Evaluation (benchmark_evaluator.py)     |
  |     - Resolve thinking_mode (auto -> ("on","off") or ("on",))|
  |     - Worst-mode relative loss gate -> GO / NO-GO            |
  |        |                                                     |
  |        v                                                     |
  |  6. Optional Paired Throughput Probe (performance.py)        |
  |     - Isolated subprocess offline vLLM LLM.generate          |
  |        |                                                     |
  |        v                                                     |
  |  7. Streaming Checkpoint GC (gc.py)                          |
  |     - Reclaim failed / NO-GO / dominated weight shards now   |
  |     - Protect Pareto frontier when selection == "balanced"   |
  |                                                              |
  +==============================+===============================+
                                 |
      On stage exception --------+
      (within RepairBudget)      |
                                 v
                  SelfHealAdvisor / heuristic_repair_plan
                                 |
          +----------------------+----------------------+
          |                      |                      |
          v                      v                      v
  [Tier 1: Serving]      [Tier 2: Candidate]    [Tier 3: Worktree Patch]
  adjust_serving_compat  adjust_candidate_config apply_reviewed_patch
  Retry Step 4/5 in      GC broken weights &     Verify in git worktree ->
  place (no requantize)  backtrack to Step 1     exit 20 -> PYTHONPATH overlay
```

---

## 3. Deterministic Cryptographic Identities

Every artifact written by `ArtifactStore` uses canonical JSON serialization (UTF-8, sorted keys, compact `,`/`:` separators, ASCII escaping, trailing `\n`, non-finite floats rejected). Four distinct SHA-256 identities govern caching, resumption, and auditability:

| Identity | Hashed Inputs | Excluded Volatile Inputs | Purpose |
|---|---|---|---|
| `candidate_id` | `<safe-name>--<config_sha256[:12]>` over normalized quantization semantics (`scheme`, `bits`, `group_size`, `sym`, `data_type`, `act_bits`, `act_data_type`, `alg_configs`, `recipe`, `layer_config`, `ignore_layers`, `iters`, `model_free`, `export_format`) | `output_dir`, `reloading`, `tokenizer` object instances, INC private `_` attributes | Deduplicates identical quantization configs and prevents silent parameter drops. |
| `plan_id` | Source model fingerprint, ordered `candidates`, `evaluation_id`, `tolerable_loss`, `selection`, `budget`, `qda` policy | `output_dir`, `baseline_cache_dir`, `resume`, `retry_failed` | Verifies sweep-plan immutability across crash/approval `resume` calls. |
| `execution_id` | Pinned runtime environment (`vllm` commit/version, image digest), `HardwareInfo` (`gpu_model`, `gpu_count`, `tensor_parallel_size`), `SoftwareInfo` (`auto_round_version`, `inc_adapter_version`) | Workspace paths, timestamps | Invalidates stale baselines if GPU topology, TP degree, or vLLM build changes. |
| `request_sha256` / `action_sha256` | Canonical request envelope (for advisors) or canonical `RepairAction` payload | Invocation timestamps, temporary workspace paths | Binds advisor responses to exact requests and blocks duplicate repair loops. |

---

## 4. Neural Compressor Core Integration Boundary

`inc_auto_quant` integrates with `neural_compressor.torch` along a narrow, tested contract:

1. **`neural_compressor.torch.quantization.AutoRoundConfig` (`neural_compressor/torch/quantization/config.py`):**
   - Exposes `layer_config`, `ignore_layers`, `recipe`, `alg_configs`, `model_free`, and `reloading` in addition to standard scheme and calibration parameters (`bits`, `group_size`, `use_sym`, `dtype`, `act_bits`, `act_dtype`, `iters`, `nsamples`, `seqlen`, `export_format`).
2. **`AutoRoundQuantizer` (`neural_compressor/torch/algorithms/autoround/autoround.py`):**
   - `_build_autoround_init_kwargs` preserves `SignRoundConfig` on the legacy default path while passing explicit `alg_configs` (such as `["hadamard", "rtn"]`), routing `model_free=True` cleanly to `alg_configs="rtn"` without leaking `BaseConfig` private attributes, and supporting `ModelFreeCompressor` string model references when `reloading=False`.
3. **Bidirectional Adapter (`inc_auto_quant.autoround_adapter`):**
   - `to_inc_autoround_config` and `from_inc_autoround_config` translate losslessly between `inc_auto_quant` candidate dictionaries (`sym`, `data_type`, `act_data_type`, `low_cpu_mem_usage`) and `AutoRoundConfig` (`use_sym`, `dtype`, `act_dtype`, `use_layer_wise`), keeping `inc_auto_quant` importable in lightweight orchestrator environments where `torch` is not installed.

---

## 5. Package Module Map

| Module | Responsibility |
|---|---|
| `inc_auto_quant/contracts.py` | Canonical JSON serializer, SHA-256 helpers, `candidate_id`, `plan_id`, `execution_id`, `artifact_record`. |
| `inc_auto_quant/artifacts.py` | Atomic `ArtifactStore`, `artifact_manifest.json` ledger, input-drift detection on resume. |
| `inc_auto_quant/inspection.py` | Header-only local/remote safetensors inspection, module family classification, `<128` alignment risk detection, `audit_autoround_export`. |
| `inc_auto_quant/export_check.py` | Deterministic post-export `config.json` / `index.json` / `gate_up_proj` / `chat_template.jinja` repair and pure-Python F32/F16/BF16/F64 scale tensor sanity checks. |
| `inc_auto_quant/capabilities.py` | Live and declared AutoRound capability probing (`schemes`, `alg_configs`, `export_formats`, `model_free`). |
| `inc_auto_quant/candidates.py` | Built-in scheme policies, algorithm recipes, alignment auto-protection, and `compose_candidates`. |
| `inc_auto_quant/recipe_catalog.py` | Offline catalog of curated AutoRound recipe templates (`native_replay`, `semantic_port`, `reference_only`). |
| `inc_auto_quant/autoround_adapter.py` | Direct `AutoRoundAdapter` execution, config fidelity recording (`quantization_run.json`), and `AutoRoundConfig` bidirectional conversion. |
| `inc_auto_quant/qda.py`, `qda_cli.py`, `prune.py` | QDA reference/score contracts, deterministic shortlist selection, `CliQdaScorer` subprocess adapter, and validated prune execution. |
| `inc_auto_quant/thinking.py` | `enable_thinking` template detection, mode resolution (`auto \| on \| off \| both`), per-driver argument injection, and dual-mode score aggregation. |
| `inc_auto_quant/benchmark_evaluator.py` | `lm_eval`, `evalscope` (with single-server dual-mode reuse), `lm_eval_script`, and `evalscope_script` benchmark drivers. |
| `inc_auto_quant/performance.py` | Isolated subprocess offline vLLM `LLM.generate` throughput probe, baseline caching, `speedup`, and `compression_ratio`. |
| `inc_auto_quant/vllm_recipe.py` | Frozen `VllmRecipe` loader, runtime version pin checks, and safe `serve_args` mapping. |
| `inc_auto_quant/gc.py` | Streaming and post-run checkpoint shard garbage collection (`gc_receipt.json`, `gc_summary.json`). |
| `inc_auto_quant/advice.py`, `evaluation_advisor.py`, `repair.py`, `patch.py` | Hash-bound advisor contracts, domain validators, failure classifier, `RepairBudgetTracker`, heuristic repair rules, and `git worktree` `PatchExecutor`. |
| `inc_auto_quant/advisor/*` | `StructuredAdvisor`, `AdvisorProfile`, `ArchitectureAdvisor`, `RuntimeEvalAdvisor`, `SelfHealAdvisor`, `DirectOpenAIAdvisor` (`http.py`), CLI adapters (`cli.py`), endpoint profiles (`endpoint.py`), ATIF v1.6 trajectories (`atif.py`), and optional Harbor adapter (`harbor.py`). |
| `inc_auto_quant/sweep.py` | Core `plan_autoround_sweep`, `execute_sweep`, per-mode loss gating, Pareto-safe streaming GC, and `select_best`. |
| `inc_auto_quant/engine.py` | Unified `QuantWorkflowEngine`, `QuantRunSpec`, preflight, `pending_approval.json` pause/resume, and 3-role advisor orchestration. |
| `inc_auto_quant/cli.py` | `inc-quant` command-line interface (`inspect`, `plan`, `run`, `resume`, `status`, `gc`). |
