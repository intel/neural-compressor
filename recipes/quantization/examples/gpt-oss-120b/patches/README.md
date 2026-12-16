# Reference patches

These patches are reference copies of the changes used by the reference run.
They are **not** applied automatically and are not part of `inc_auto_quant`.

| File | Applies to | Purpose |
|---|---|---|
| `vllm_all_nvfp4_gpt_oss.patch` | vLLM 0.35 nightly | GPT-OSS per-expert weight loading, `swigluoai_uninterleave`, NVFP4 MoE bias support |
| `auto_round_gptoss_expert_names.patch` | AutoRound | Add `SequentialGPTOSSMoE` / `GptOssMLP` to expert projection name lists |

`auto_round_gptoss_expert_names.patch` is also carried by the AutoRound branch
`feat/gpt-oss-expert-names` (commit `af35950a`).

The vllm-qdq-plugin changes are committed in this repository under
`benchmark/vllm-qdq-plugin` (commit `f5a5fe6740`,
`feat(vllm-qdq-plugin): support GPT-OSS NVFP4 and E5M3 MoE bias`).
That commit contains both the standard NVFP4 and NVFP4_E5M3 compressed-tensors
routes plus GPT-OSS expert bias handling.

The `.patch` files were generated against site-packages and contain absolute
paths from the reference environment; review them before applying to a
different checkout.
