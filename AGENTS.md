# AGENTS.md — neural-compressor outer-agent instructions

`inc_auto_quant` is an AutoRound quantization sweep engine inside Neural
Compressor. It drives a deterministic pipeline — inspect → plan → sweep →
evaluate → select — via the `inc-quant` CLI and `AutoQuantWorkflow`. An outer
coding agent (Claude Code, Codex CLI, Copilot CLI, Kimi Code) translates
natural-language quantization goals into declarative config files and drives
`inc-quant` subcommands.

## Skills

Skills are SKILL.md instruction files for the outer agent. Load a skill by
reading its file; the frontmatter `name:` is the slash-command name in
Claude Code.

| Skill | Path | When to use |
|---|---|---|
| `autoround-sweep` | `recipes/quantization/skills/autoround-sweep/SKILL.md` | **Start here.** End-to-end AutoRound sweep: inspect, plan, run, handle approval gates, verify results. |
| `onpar-quantization` | `recipes/quantization/skills/onpar-quantization/SKILL.md` | Module-for-module on-par quantization against a reference checkpoint (NVFP4/FP8 -> MXFP4/MXFP8): inspect reference headers, explicit candidate, export audit, evaluation. |
| `advisor-endpoint` | `recipes/quantization/skills/advisor-endpoint/SKILL.md` | Configure an inner-advisor endpoint (OpenAI-compatible HTTP, Codex CLI, Copilot CLI, Kimi Code). |
| `benchmark-evaluate` | `recipes/quantization/skills/benchmark-evaluate/SKILL.md` | Formal evaluation methodology, the 4 inc-quant drivers, thinking-mode gating, and when/how to use standalone `benchmark/` suites (IFBench, HumanEval+, agent benchmarks, T2I/VBench). |
| `quantization-recipes` | `recipes/quantization/skills/quantization-recipes/SKILL.md` | Model-specific AutoRound/auto-quant recipe selection: dense vs MoE/fused experts, mixed precision ignore/layer_config, model_free vs calibrated, export formats, diffusion/VLM notes and field-tested vLLM/eval fixes; backs `docs/AUTO_QUANT_RECIPES.md`. |

> **Inner-advisor skills** (`advisor-analysis`, `advisor-repair`) in
> `recipes/quantization/skills/` are system prompts for the LLM embedded
> inside `AutoQuantWorkflow`. Outer agents do not follow them.

## Skill discovery

Skills are pre-registered in three directories at the repo root:

| Agent | Discovery path |
|---|---|
| Claude Code | `.claude/skills/<name>/SKILL.md` |
| OpenAI Codex / generic | `.agents/skills/<name>/SKILL.md` |
| Kimi Code | `.kimi/skills/<name>/SKILL.md` |
| GitHub Copilot | `.github/copilot-instructions.md` § Skills |

Each entry is a symlink into `recipes/quantization/skills/<name>/SKILL.md`.

To add a new outer-agent skill to all discovery paths at once:

```bash
for base in .claude .agents .kimi; do
  mkdir -p "$base/skills/<name>"
  ln -sf "../../../recipes/quantization/skills/<name>/SKILL.md" \
         "$base/skills/<name>/SKILL.md"
done
```

> `sync_skills.py --target <dir>` syncs **all** skills (including inner-advisor
> ones) into an arbitrary directory — it is used for programmatic provisioning
> inside `AutoQuantWorkflow` and for manual IDE setup. The repo-root symlinks
> above cover only the outer-agent skills (`autoround-sweep`, `onpar-quantization`,
`advisor-endpoint`, `benchmark-evaluate`, `quantization-recipes`).

## Outer-agent contract

- Never build a custom quantization, evaluation, or retry loop outside
  `inc-quant run`.
- Never modify `tasks`, `metrics`, `tolerable_loss`, or `selection` to force
  a failing candidate to pass.
- On exit code 20: read `<workdir>/pending_approval.json`, ask the human user,
  then `inc-quant resume --approve <id>` or `--reject <id>`. Never
  auto-approve `trust_remote_code` or `sandbox_patch` without explicit user
  confirmation.
- Read results from `workflow_report.json` and `sweep/best_recipe.json` —
  never scrape terminal output tables.

## Key commands

```bash
# Inspect model structure (no weight download)
inc-quant inspect --model <model-or-hf-id> --details --output inspect.json

# Validate spec and freeze plan
CUDA_VISIBLE_DEVICES=<gpus> inc-quant plan --spec quant_run_spec.json

# Run sweep (exit 20 = pending approval)
CUDA_VISIBLE_DEVICES=<gpus> inc-quant run --workdir <workdir>

# Resume after approval/rejection
CUDA_VISIBLE_DEVICES=<gpus> inc-quant resume --workdir <workdir> --approve <id>

# Check status and read results
inc-quant status --workdir <workdir>
cat <workdir>/workflow_report.json
cat <workdir>/sweep/best_recipe.json
```

## Install

```bash
cd recipes/quantization
pip install -e ".[test]"       # installs inc-quant CLI
# GPU stages also need: auto-round vllm lm-eval (or evalscope)
```
