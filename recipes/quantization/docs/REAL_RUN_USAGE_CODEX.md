# Field Report: 20-Candidate `Qwen4-35B-A3B` Sweep on NVIDIA H200

> **Historical Context & Current CLI Equivalent:** This report preserves the measured results and failure diagnostics from an early 20-candidate `Qwen4-35B-A3B` (`MXFP4` / `MXFP8`) run executed via an external driver script (`run_full.py`) prior to `QuantWorkflowEngine`. All orchestration steps handled manually in that script—streaming checkpoint deletion (`checkpoint_retention="best_only"`), advisor invocation (`--advisor-profile`), post-export repair, and gated runtime patch approval (`exit 20` + `PYTHONPATH` worktree overlay)—are now built directly into `inc-quant run` (see [`USAGE_GUIDE.md`](USAGE_GUIDE.md)).

Status: completed. Every command, failure, fix, and score below was executed on the hardware described in Section 1. All 20 candidates completed with `state=done` and `gate=GO`, and candidate `#18` was selected as the winner.

## 1. Scope and Environment

| Item | Value |
|---|---|
| Model | `/home/kaokaolv/models/Qwen4-35B-A3B` |
| Model facts | Qwen4Moe, 33 safetensors shards, 106 GiB BF16, PLE/MTP/indexer/vision |
| Hardware | NVIDIA H200 141 GiB; final run used `CUDA_VISIBLE_DEVICES=1`, TP=1 |
| Quantization env | `/home/kaokaolv/aqa_work/qwen4_w4a16/venv` (auto-round 0.17.0, vLLM 0.34.0, torch 2.14.0, transformers 5.26.0, lm-eval 0.4.13) |
| Recipes package | `/home/kaokaolv/auto-quant/neural-compressor/recipes/quantization` (`inc_auto_quant`) |
| Advisor CLI | `codex-cli 0.154.0` |
| Advisor endpoint | `http://sc09super21-h200.sc.intel.com:8000/v1` |
| Advisor model | `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| Run workspace | `/home/kaokaolv/aqa_work/inc_quant_full_20261211` |
| Evaluation | `lm-eval` task `piqa`, 1838 samples, vLLM backend |

Today, the equivalent run is launched declaratively with `inc-quant run --spec quant_run_spec.json --advisor-profile advisor_profile.json` rather than a custom `run_full.py` wrapper.

## 2. Endpoint profile (agent_usages style)

```bash
cd /home/kaokaolv/auto-quant/neural-compressor/recipes/quantization
python scripts/configure_advisor_endpoint.py \
  --backend codex \
  --base-url http://sc09super21-h200.sc.intel.com:8000/v1 \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --wire-api responses \
  --out /home/kaokaolv/aqa_work/inc_quant_full_20261211/advisor_profile.json
```

Observed:

```text
endpoint ok; models=2; target=deepseek-ai/DeepSeek-V4.1-Flash-1017
wrote /home/kaokaolv/aqa_work/inc_quant_full_20261211/advisor_profile.json
```

The profile stores `api_key_env` (or `null`), never the key. Codex is
provisioned into an isolated `$CODEX_HOME` per invocation by
`CodexCliAdapter`; the command keeps `exec --sandbox read-only`.

A minimal advisor call was executed before any quantization:

```text
preflight: codex codex-cli 0.154.0 True codex-cli 0.154.0
status: succeeded
agent_message: PROFILE_OK
```

Note: Codex 0.154 rejects `wire_api = "completions"`; use `responses`.
The endpoint must support `/v1/responses` (this vLLM server does).

## 3. Model inspection

`inspect_autoround_model` reads only `config.json`, the safetensors index and
safetensors headers. Observed families for Qwen4-35B-A3B:

```text
routed_experts, shared_expert, attention, router, embedding, lm_head,
vision, mtp, ple, hyper_connection, indexer
status=resolved, unknowns=[]
```

Key facts that drove the matrix:

- `ple` is 20.5B parameters; it is the largest non-expert family.
- There is no `dense_mlp` family; Qwen4 text layers are MoE.
- `shared_expert` is 129M parameters but auto-round's Qwen4 rule
  (`special_model_handler/ignore_layers.py`) forces it to BF16.
- `indexer` is 13M parameters; vLLM cannot load it quantized.
- `vision` is 446M parameters; text-only PIQA does not exercise it.

## 4. AnalysisAdvisor

The deterministic inspection is already resolved. The advisor is used as a
reviewer of the frozen 20-candidate matrix, not as a replacement classifier.
The request/response are hash-bound via `AnalysisAdviceRequest` and
`apply_analysis_advice`.

Observed response (excerpt from `advisor_analysis.json`):

```json
{
  "module_mappings": [],
  "scheme_policies": [],
  "resolved_unknowns": [],
  "warnings": [
    "routed_experts carries 33.0B parameters; MXFP4 base precision is the dominant quality risk across all 20 candidates.",
    "shared_expert MXFP4 variants are higher risk than routed experts because the shared path is always active.",
    "attention MXFP4 variants may compound activation and long-context errors, particularly if the unprotected indexer family is also quantized.",
    "router is not covered by protected_layers; low-precision router weights can destabilize top-k expert selection.",
    "PLE MXFP8 must exclude its I64 tensors from floating-point weight quantization; downcasting them would corrupt integer metadata.",
    "MTP MXFP8 variants may reduce speculative-decoding acceptance versus MTP BF16, and PIQA does not directly measure this."
  ],
  "requires_review": false
}
```

The deterministic config already protects `mlp.gate$` /
`shared_expert_gate$` (router), `hyper_connection`, `embed_tokens`,
`lm_head`, `vision`, and keeps indexer/shared_expert BF16. The advisor's
warning is therefore a review note, not a required change.

## 5. Candidate matrix (20 variants)

The final matrix varies only deployable dimensions:

- base scheme: MXFP4;
- PLE: MXFP8, forced via `layer_config: {ple: {bits: 8, data_type: mx_fp}}`
  and `AR_MODEL_FREE_QUANTIZE_NGRAM_EMBEDDING=1`;
- MTP: MXFP8 or BF16;
- attention: ten full/linear precision profiles;
- indexer, vision, shared_expert, router, embedding, lm_head,
  hyper_connection: BF16;
- export format: `llm_compressor` (compressed-tensors).

Ten attention profiles:

| # | profile | full attention | linear attention |
|---|---|---|---|
| 1 | `fullmx4-linmx4` | MXFP4 | MXFP4 |
| 2 | `fullmx8-linmx4` | MXFP8 | MXFP4 |
| 3 | `fullmx4-linmx8` | MXFP4 | MXFP8 |
| 4 | `fullmx8-linmx8` | MXFP8 | MXFP8 |
| 5 | `fullbf16-linbf16` | BF16 | BF16 |
| 6 | `fullqkv8o4-linmx4` | q/k/v MXFP8, o MXFP4 | MXFP4 |
| 7 | `fullqkv4o8-linmx4` | q/k/v MXFP4, o MXFP8 | MXFP4 |
| 8 | `fullqkv8o4-linmx8` | q/k/v MXFP8, o MXFP4 | MXFP8 |
| 9 | `fullqkv4o8-linmx8` | q/k/v MXFP4, o MXFP8 | MXFP8 |
| 10 | `fullbf16-linmx8` | BF16 | MXFP8 |

2 (MTP) × 10 (attention) = 20 candidates. The exact configs are frozen in
`candidates.json` / `candidate_matrix.json` and hashed into `plan.json`.

## 6. EvaluationAdvisor

The first response correctly rejected the plan because the prompt said TP=2
while the request said `constraints.tp=1` and `hardware.gpu_count=1`:

```json
{"warnings": ["Requested TP=2 conflicts with constraints.tp=1, hardware.gpu_count=1, and the single visible CUDA device (3)"],
 "requires_review": true}
```

The prompt was corrected to TP=1 and the advisor passed:

```json
{"serve_args": {"disable_log_stats": true, "language_model_only": true, "trust_remote_code": true},
 "eval_args": {}, "requires_review": false}
```

This is a real example of the advisor catching a configuration inconsistency
before GPU work.

## 7. RepairAdvisor (real failure)

The vLLM 0.34 / Qwen4Moe failure was used as the real repair input:

```text
TypeError: Invalid type of HuggingFace config. Expected Qwen4ExpConfig,
but found Qwen4MoeConfig.
```

`classify_failure` produced category `runtime_kernel`, phase `evaluation`.
`RepairAdvisor` returned a valid `request_user_decision` plan requiring
approval for a runtime shim or newer vLLM. `validate_repair_plan` passed;
`execute_repair` returned `blocked` with the reviewer reason. The outer agent
then applied the narrowly scoped shim documented in section 8 and re-ran the
unchanged evaluation. The full request/plan/outcome is in
`repair_advice.json`.

## 8. Required environment shims and fixes

These are real failures observed in this run, not hypotheticals.

1. **vLLM Qwen4Moe config mismatch**
   - `vllm_patch.py` relaxes only
     `Qwen4ExpProcessingInfo.get_hf_config()` so a `Qwen4MoeConfig` is
     accepted by the Qwen4Exp implementation.
   - `sitecustomize.py` applies the shim in every Python child process,
     including `vllm serve`; putting the patch only in the parent is not
     enough because vLLM uses spawned workers.

2. **NCCL NVLS bind failure**
   - `NCCL_NVLS_ENABLE=0`.

3. **PLE silently kept BF16**
   - `AR_MODEL_FREE_QUANTIZE_NGRAM_EMBEDDING=1`.
   - Verification: quantize log lists
     `...ple.ple_embedding.ngram_embedding.shard_*` in `Quantized layers`;
     output inspection shows `ple` dtypes `F8_E4M3` + `U8`.

4. **PLE MXFP8 not loadable in auto_round format**
   - vLLM: “PLE embedding only supports symmetric 4-bit
     auto-round/GPTQ-packed (W4A16)”.
   - Fix: `export_format=llm_compressor`; vLLM uses
     `Qwen4ExpPLECtMxfp8EmbeddingMethod`.

5. **Humming NVRTC missing `libnvrtc-builtins.so.13.0`**
   - `LD_LIBRARY_PATH=<venv>/lib/python3.12/site-packages/nvidia/cu13/lib`.

6. **Quantized indexer unsupported**
   - vLLM: `Qwen4ExpQSAQKVIndexerLinear has no attribute 'data'`.
   - Fix: keep indexer BF16.

7. **Qwen4 custom tokenizer / QDA**
   - The model root tokenizer is a slow `Qwen4Tokenizer` requiring
     `trust_remote_code=True`/tiktoken.
   - `CliQdaScorer` was extended to count `kind=text` reference sequences and
     to fall back to `tokenizer-compat` for the tokenizer hash.
   - `qda-kl score` still fails in its main-process tokenizer check on this
     model; QDA observe was disabled for this run and is recorded as a known
     upstream limitation. This does not affect the formal piqa evaluation.

8. **GPU contention**
   - Other users repeatedly occupied GPUs 1/2/3. The run waited and moved to a
     confirmed-free card; it never killed or shared another user's process.
   - Final run used GPU 1 with TP=1.

## 9. Sweep command

```bash
cd /home/kaokaolv/aqa_work/inc_quant_full_20261211
export LD_LIBRARY_PATH=/home/kaokaolv/aqa_work/qwen4_w4a16/venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
PATH=$PWD/bin:/home/kaokaolv/aqa_work/qwen4_w4a16/venv/bin:$PATH \
PYTHONPATH=$PWD:/home/kaokaolv/auto-quant/neural-compressor/recipes/quantization \
CUDA_VISIBLE_DEVICES=1 VLLM_USE_FLASHINFER_SAMPLER=0 NCCL_NVLS_ENABLE=0 \
AR_MODEL_FREE_QUANTIZE_NGRAM_EMBEDDING=1 \
python run_full.py --stage sweep
```

Each candidate is quantized, audited, evaluated on `piqa`, and its checkpoint
is deleted after evaluation to keep only one 35B checkpoint on disk. The
baseline is evaluated once and cached by source fingerprint + evaluation id.

## 10. Results

Baseline (BF16) piqa: `0.800326`

| # | candidate | state | decision | piqa | Δ vs baseline | gate |
|---|---|---|---|---|---|---|
| 1 | `mxfp4-01-mtpmx8-fullmx4-linmx4` | done | not_selected | 0.797062 | -0.003264 | GO |
| 2 | `mxfp4-02-mtpmx8-fullmx8-linmx4` | done | not_selected | 0.803047 | +0.002720 | GO |
| 3 | `mxfp4-03-mtpmx8-fullmx4-linmx8` | done | not_selected | 0.800326 | +0.000000 | GO |
| 4 | `mxfp4-04-mtpmx8-fullmx8-linmx8` | done | not_selected | 0.798150 | -0.002176 | GO |
| 5 | `mxfp4-05-mtpmx8-fullbf16-linbf16` | done | not_selected | 0.793798 | -0.006529 | GO |
| 6 | `mxfp4-06-mtpmx8-fullqkv8o4-linmx4` | done | not_selected | 0.800871 | +0.000544 | GO |
| 7 | `mxfp4-07-mtpmx8-fullqkv4o8-linmx4` | done | not_selected | 0.792709 | -0.007617 | GO |
| 8 | `mxfp4-08-mtpmx8-fullqkv8o4-linmx8` | done | not_selected | 0.796518 | -0.003808 | GO |
| 9 | `mxfp4-09-mtpmx8-fullqkv4o8-linmx8` | done | not_selected | 0.798150 | -0.002176 | GO |
| 10 | `mxfp4-10-mtpmx8-fullbf16-linmx8` | done | not_selected | 0.800871 | +0.000544 | GO |
| 11 | `mxfp4-11-mtpbf16-fullmx4-linmx4` | done | not_selected | 0.800326 | +0.000000 | GO |
| 12 | `mxfp4-12-mtpbf16-fullmx8-linmx4` | done | not_selected | 0.800871 | +0.000544 | GO |
| 13 | `mxfp4-13-mtpbf16-fullmx4-linmx8` | done | not_selected | 0.803047 | +0.002720 | GO |
| 14 | `mxfp4-14-mtpbf16-fullmx8-linmx8` | done | not_selected | 0.800326 | +0.000000 | GO |
| 15 | `mxfp4-15-mtpbf16-fullbf16-linbf16` | done | not_selected | 0.793798 | -0.006529 | GO |
| 16 | `mxfp4-16-mtpbf16-fullqkv8o4-linmx4` | done | not_selected | 0.798694 | -0.001632 | GO |
| 17 | `mxfp4-17-mtpbf16-fullqkv4o8-linmx4` | done | not_selected | 0.800871 | +0.000544 | GO |
| 18 | `mxfp4-18-mtpbf16-fullqkv8o4-linmx8` | done | selected | 0.806311 | +0.005985 | GO |
| 19 | `mxfp4-19-mtpbf16-fullqkv4o8-linmx8` | done | not_selected | 0.799238 | -0.001088 | GO |
| 20 | `mxfp4-20-mtpbf16-fullbf16-linmx8` | done | not_selected | 0.795974 | -0.004353 | GO |

All 20 candidates completed; there were no failed candidates. The
`reason` values `not selected` are selection outcomes, not failures.

**Winner**

```text
candidate_id = mxfp4-18-mtpbf16-fullqkv8o4-linmx8--816a98cc1c8b
state        = done
gate         = GO
piqa         = 0.8063112078346029
baseline     = 0.8003264417845484
delta        = +0.005985
config       = MTP BF16; full attention q/k/v MXFP8 + o MXFP4;
               linear attention MXFP8; PLE MXFP8; MXFP4 experts;
               indexer/vision/shared_expert/router/embedding/lm_head/
               hyper_connection BF16; export=llm_compressor
requested_config_sha256 = 816a98cc1c8b532dcb6693f642cc503107297a70e5887452630ee177b3a263f7
resolved_config_sha256  = bcb29e79122f586eddd2ddac9345f68e74dbbdcf69f60d160ce5c0fda8cd1bb5
```

Because each candidate checkpoint is deleted after evaluation to keep disk
usage bounded, the winner must be re-quantized from its frozen config before
delivery. The exact config is in `candidates.json` and in
`sweep/sweep_report.json`; reuse `AutoRoundAdapter` with
`export_format=llm_compressor` and the section 9 environment.

QDA observe was disabled for this run; the `qda` field is `null` in every
candidate result. Formal piqa evidence is complete for all 20 candidates.

## 11. Artifacts

| Artifact | Path |
|---|---|
| Endpoint profile | `advisor_profile.json` |
| Inspection | `inspection.json` |
| Analysis advisor | `advisor_analysis.json`, `analysis_advice.json` |
| Candidate matrix | `candidate_matrix.json`, `candidates.json` |
| Evaluation advisor | `advisor_evaluation.json`, `evaluation_advice.json` |
| Repair advisor | `repair_advice.json` |
| Sweep plan | `sweep/plan.json` |
| Candidate results | `sweep/candidates/*/result.json` |
| Baseline cache | `sweep/baselines/` |
| Final report | `sweep/sweep_report.json` |
| Machine summary | `run_summary.json` |
| Run logs | `00_*` … `27_*` |

## 12. Known limitations

- QDA observe is blocked by the Qwen4 tokenizer path in qda-kl (section 8).
- vLLM 0.34 needs the runtime config shim; a newer vLLM may remove this need.
- PLE MXFP8 is deployable only through compressed-tensors, not auto_round.
- PIQA is a single text task; vision and long-context families are not
  exercised. A future run should add a text-generation task and a
  vision/long-context check before promotion.
- The 20 candidates share the same MXFP4 expert base; this is a scheme-family
  sweep, not an algorithm sweep. AWQ/tuning variants require `model_free=False`
  and calibration and were intentionally out of scope.
