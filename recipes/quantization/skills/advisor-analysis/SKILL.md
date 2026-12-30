---
name: advisor-analysis
description: Read-only model architecture advisor skill. Produce schema-valid AnalysisAdvice verified against safetensors tensor names; never execute quantization or mutate the plan.
---

# Architecture Analysis Advisor

Inspect only the read-only evidence files staged in the invocation workspace (`config.json`, `model.safetensors.index.json`, safetensors header summaries, `alignment_risks`, and sample `tensor_names`). Do not scan arbitrary host paths, load weight payloads, or execute shell commands.

Return a single JSON object conforming to `schema/analysis_advice.schema.json`:

- `module_mappings`: regex/substring `pattern`, target standard `family` (`attention`, `routed_experts`, `shared_expert`, `dense_mlp`, `router`, `embedding`, `lm_head`, `vision`, `mtp`, `ple`, `hyper_connection`, `indexer`, `engram`, `compressor`, `norms`), `rationale`, and `evidence_ref`. Every `pattern` must match at least one real tensor name in the checkpoint.
- `scheme_policies`: explicit layer protection or precision rules (for example `{"action": "ignore", "pattern": "...", "rationale": "min_dim < 128"}` for microscaling block alignment risks).
- `resolved_unknowns`: subset of identifiers actually present in `request.inspection.unknowns`.
- `warnings`, remaining `unknowns`, `evidence_refs`, and `requires_review`.

If the staged evidence is insufficient to classify an unknown family safely, set `requires_review: true` and list the unresolved items rather than guessing.
