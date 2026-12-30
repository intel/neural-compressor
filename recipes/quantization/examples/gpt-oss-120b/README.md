# gpt-oss-120b: on-par NVFP4 and NVFP4_E5M3 routed-expert quantization with `inc-quant`

This example records a real, end-to-end `inc-quant` run that quantizes the
routed experts of [`unsloth/gpt-oss-120b-BF16`](https://huggingface.co/unsloth/gpt-oss-120b-BF16)
to two 4-bit formats and evaluates them against the original MXFP4 checkpoint:

1. **NVFP4** — FP4 E2M1 weights/activations, group size 16, FP8 E4M3 block
   scales, FP32 weight/input global scales, exported as
   `nvfp4-pack-quantized`.
2. **NVFP4_E5M3** — FP4 E2M1 weights/activations, group size 16, unsigned
   UE5M3 block scales, no global scale, exported as
   `nvfp4-e5m3-pack-quantized`.

Status of the reference run: completed for both checkpoints; both pass the
2% accuracy gate. E5M3 is essentially on-par with the MXFP4 baseline.

> The reference run was executed on 8 × NVIDIA RTX 6000D (sm120), TP=4, with
> vLLM 0.35 nightly and the vllm-qdq-plugin. Checkpoints are ~69 GB each and
> are **not** shipped in this repository; see [Large artifacts](#large-artifacts).

## 1. Results

Protocol: EvalScope 1.15.1 through the vLLM OpenAI-compatible API, tasks
`aime25`, `gpqa_diamond`, `gsm8k`, `mmlu`, `reasoning_effort=high`,
`temperature=1.0`, `top_p=1.0`, `max_tokens=65536`,
`max_model_len=131072`, `eval_batch_size=64`, `num_runs=1`, TP=4.

| Benchmark | MXFP4 baseline | NVFP4 | NVFP4_E5M3 |
|---|---:|---:|---:|
| `aime25` | 93.33% (28/30) | 90.00% (27/30) | **93.33% (28/30)** |
| `gpqa_diamond` | 78.79% (156/198) | 76.77% (152/198) | **78.79% (156/198)** |
| `gsm8k` | 96.59% (1274/1319) | 96.51% (1273/1319) | **96.51% (1273/1319)** |
| `mmlu` | 89.42% (12556/14042) | 88.09% (12370/14042) | **88.91% (12485/14042)** |
| **Average** | **89.5325%** | 87.8425% | **89.385%** |
| Relative average loss | — | **1.8876%** | **0.1647%** |
| Gate (`tolerable_loss=0.02`) | — | PASS | PASS |

Machine-readable results, per-task counts, evidence hashes and the evaluation
protocol are in [`results.json`](results.json). Checkpoint metadata is in
[`artifacts.json`](artifacts.json).

Important evaluation caveats:

- All numbers are one run at `temperature=1.0`; `aime25` has only 30 samples,
  so one question is 3.33 percentage points.
- The baseline is the **original `openai/gpt-oss-120b` MXFP4** checkpoint.
  The candidates are derived from the BF16 release of the same model.
- Both candidates are evaluated with a **QDQ simulation** (Marlin weight-only
  NVFP4/UE5M3 plus activation QDQ), not a native NVFP4 W4A4 kernel.

## 2. Model and quantization scope

GPT-OSS 120B architecture facts used by the specs:

| Property | Value |
|---|---|
| Architecture | `GptOssForCausalLM` |
| Decoder layers | 36 |
| Routed experts per layer | 128 |
| Experts per token | 4 |
| Hidden size | 2880 |
| Intermediate size | 2880 |
| Context length | 131072 |
| Vocabulary | 201088 |
| Fused expert checkpoint layout | `gate_up_proj` `[E, hidden, 2*inter]`, interleaved gate/up; `down_proj` `[E, inter, hidden]` |

Quantized in both candidates:

```text
model.layers.{0..35}.mlp.experts.{0..127}.gate_proj
model.layers.{0..35}.mlp.experts.{0..127}.up_proj
model.layers.{0..35}.mlp.experts.{0..127}.down_proj
```

13,824 expert projection matrices in total.

Kept in BF16:

```text
self_attn (q/k/v/o), mlp.router, embed_tokens, lm_head
```

Expert gate/up/down biases stay unquantized (FP16 in the exported checkpoint;
vLLM converts them to BF16 at load time).

Per-format details:

| Property | NVFP4 | NVFP4_E5M3 |
|---|---|---|
| Weight dtype | FP4 E2M1 | FP4 E2M1 |
| Activation dtype | FP4 E2M1, dynamic per-block QDQ | FP4 E2M1, dynamic per-block QDQ |
| Group size | 16 | 16 |
| Block scale | FP8 E4M3 | unsigned UE5M3 |
| Global scale | FP32 per-expert weight + static input scale | none |
| Export format | `nvfp4-pack-quantized` | `nvfp4-e5m3-pack-quantized` |
| Quant method | `compressed-tensors` | `compressed-tensors` |

## 3. Example layout

```text
examples/gpt-oss-120b/
├── README.md
├── quant_run_spec_nvfp4.json
├── quant_run_spec_nvfp4_e5m3.json
├── artifacts.json
├── results.json
└── patches/
    ├── README.md
    ├── auto_round_gptoss_expert_names.patch
    └── vllm_all_nvfp4_gpt_oss.patch
```

The two spec files use `/path/to/...` placeholders for local model and cache
paths. All quantization, benchmark, gate and serving values are the exact values
used by the reference run. The reference machine used:

```text
model      /home/guest/lkk/models/gpt-oss-120b-BF16
baseline   /home/guest/lkk/models/gpt-oss-120b
workspace  /home/guest/lkk/gpt-oss-120b-work
```

## 4. Environment

The GPU stages were executed in:

```text
/home/guest/lkk/gpt-oss-120b-work/venv_gpt_oss_nightly
```

with:

| Package | Version |
|---|---|
| vLLM | `0.35.0rc1.dev1011+g0a35d3d8c` |
| PyTorch | `2.14.0+cu130` |
| transformers | `5.27.1` |
| auto-round | `0.17.0` |
| compressed-tensors | `0.20.1` |
| EvalScope | `1.15.1` |
| lm-eval | `0.4.13` |
| vllm-qdq-plugin | `0.1.0` + GPT-OSS patches |
| inc-auto-quant | editable install of `recipes/quantization` |

Common environment:

```bash
cd /path/to/neural-compressor/recipes/quantization
export PATH=/path/to/gpt-oss-venv/bin:$PATH
export HF_HOME=/path/to/huggingface
export MODELSCOPE_CACHE=/path/to/modelscope
export FLASHINFER_WORKSPACE_BASE=/path/to/flashinfer
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
```

`inc-quant` itself is installed from this repository:

```bash
cd /path/to/neural-compressor/recipes/quantization
pip install -e ".[test]"
```

The GPU stages additionally need `auto-round`, `vllm`, and `evalscope` in the
same environment.

## 5. Specs

### 5.1 NVFP4 spec

[`quant_run_spec_nvfp4.json`](quant_run_spec_nvfp4.json) — key fields:

```json
{
  "model": "/path/to/gpt-oss-120b-BF16",
  "workdir": "runs/gpt-oss-120b-nvfp4",
  "schemes": ["NVFP4"],
  "candidates": [
    {
      "name": "experts-nvfp4-rtn",
      "config": {
        "scheme": "NVFP4",
        "recipe": "rtn",
        "nsamples": 128,
        "seqlen": 2048,
        "batch_size": 8,
        "export_format": "llm_compressor",
        "device_map": "auto",
        "reloading": false
      }
    }
  ],
  "ignore_layers": ["self_attn", "mlp.router", "embed_tokens", "lm_head"],
  "benchmark": {
    "driver": "evalscope_script",
    "tasks": ["aime25", "gpqa_diamond", "gsm8k", "mmlu"],
    "num_runs": 1,
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 65536,
    "max_model_len": 131072,
    "generation_config": {"reasoning_effort": "high"}
  },
  "tolerable_loss": 0.02,
  "selection": "accuracy",
  "serving": {"tp_size": 4}
}
```

Reference plan:

```text
plan_id   : 4c16138348d020b7a3fe4958496eed54a548e19861969b03d1cde9c4680ab785
candidate : experts-nvfp4-rtn--f90da2bac58e
preflight : passed
```

### 5.2 NVFP4_E5M3 spec

[`quant_run_spec_nvfp4_e5m3.json`](quant_run_spec_nvfp4_e5m3.json) — key fields:

```json
{
  "model": "/path/to/gpt-oss-120b-BF16",
  "workdir": "runs/gpt-oss-120b-e5m3-full",
  "schemes": ["NVFP4_E5M3"],
  "candidates": [
    {
      "name": "experts-nvfp4-e5m3-rtn-full",
      "config": {
        "scheme": "NVFP4_E5M3",
        "recipe": "rtn",
        "disable_model_free": true,
        "model_free": false,
        "nsamples": 128,
        "seqlen": 2048,
        "batch_size": 8,
        "export_format": "llm_compressor",
        "device_map": "auto",
        "reloading": false
      }
    }
  ],
  "ignore_layers": ["self_attn", "mlp.router", "embed_tokens", "lm_head"]
}
```

Reference plan:

```text
plan_id   : c36157f63a14f3158c508fcbc385134f603731b5a9f667021ecf6bc44befabbc
candidate : experts-nvfp4-e5m3-rtn-full--79e3c030b901
preflight : passed
```

`disable_model_free=true` is mandatory. AutoRound's automatic model-free route
misinterprets the GPT-OSS fused expert layout and produces invalid gate/up
shapes, a transposed down projection, and missing expert biases. The regular
AutoRound path produces the correct per-expert `[out, in]` layout.

## 6. Run the quantization

Replace the `/path/to` placeholders in the spec, then:

### 6.1 NVFP4

```bash
cd /path/to/neural-compressor/recipes/quantization

CUDA_VISIBLE_DEVICES=0,1,2,3 \
inc-quant plan --spec examples/gpt-oss-120b/quant_run_spec_nvfp4.json

CUDA_VISIBLE_DEVICES=0,1,2,3 \
inc-quant run --workdir runs/gpt-oss-120b-nvfp4
```

### 6.2 NVFP4_E5M3

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
inc-quant plan --spec examples/gpt-oss-120b/quant_run_spec_nvfp4_e5m3.json

CUDA_VISIBLE_DEVICES=0,1,2,3 \
inc-quant run --workdir runs/gpt-oss-120b-e5m3-full
```

### 6.3 Resume / status / audit

```bash
inc-quant status --workdir runs/gpt-oss-120b-nvfp4
inc-quant resume --workdir runs/gpt-oss-120b-nvfp4

inc-quant audit \
  --checkpoint runs/gpt-oss-120b-nvfp4/sweep/candidates/experts-nvfp4-rtn--f90da2bac58e/quantized
```

`inc-quant run` writes:

```text
<workdir>/workflow_plan.json
<workdir>/preflight.json
<workdir>/workflow_report.json
<workdir>/sweep/plan.json
<workdir>/sweep/sweep_report.json
<workdir>/sweep/best_recipe.json
<workdir>/sweep/candidates/<candidate>/quantization_run.json
<workdir>/sweep/candidates/<candidate>/quantize_state.json
<workdir>/baselines/...                         # cached baseline evaluation
```

The selected checkpoint is under
`<workdir>/sweep/candidates/<candidate>/quantized/`.

### 6.4 What actually happened in the reference run

These are real events from the run, not hypotheticals.

**NVFP4**

1. The first `inc-quant run` failed at layer 32:

   ```text
   ValueError: Missing activation statistics for
   'model.layers.32.mlp.experts.60.gate_proj.input_global_scale'
   ```

   AutoRound's `get_expert_linear_names` / `get_expert_input_proj_names`
   did not recognize GPT-OSS `SequentialGPTOSSMoE` / `GptOssMLP`. The
   projection-name patch in `patches/auto_round_gptoss_expert_names.patch`
   fixed this. The subsequent log contained:

   ```text
   Found 1 uncalibrated expert layers.
   Using max amax from calibrated experts to fill missing values.
   ```

2. A second attempt quantized the model but failed while writing
   `quantization_run.json`:

   ```text
   TypeError: unsupported contract value: dtype
   ```

   `rounder.layer_config` contained a `torch.dtype` (for example
   `torch.float16`), which the contract serializer did not accept. This was
   fixed in `inc_auto_quant/backends/autoround.py` by sanitizing
   `resolved_layers` with `_public_value` and converting torch dtypes to
   strings. Regression test:
   `tests/test_autoround_adapter.py::test_report_serializes_torch_dtype_in_resolved_layer_config`.

3. A third run reused the already-completed checkpoint and finished
   quantization in 352.98 s. `inc-quant` ran audit, then reused the cached
   MXFP4 baseline for the gate. The candidate passed with 1.8876% average
   relative loss.

   For strict reproduction: the workflow baseline cache
   (`<workdir>/baselines/<key>.json`) was seeded with the prior MXFP4
   `EvaluationResult` before the resumed run. The cache key includes the model,
   source fingerprint, `evaluation_id`, evaluator protocol id and `eval_args`,
   so this is a real cached result under the same evaluation protocol, not a
   fabricated score.

**NVFP4_E5M3**

1. A first attempt used AutoRound's automatic model-free path. It finished
   in 71.58 s but exported 73 shards with invalid layouts:
   - `gate_proj.weight_packed` shape `(1440, 2880)` instead of `(2880, 1440)`
   - `weight_scale` shape `(1440, 360)` instead of `(2880, 180)`
   - no expert biases

   The output at `runs/gpt-oss-120b-e5m3` is invalid and must not be used.

2. A second run forced `disable_model_free=true` / `model_free=false`.
   It used the regular AutoRound flow (6 min 58 s for 36 layers, 32 s for
   14 shards) and produced the correct layout:
   - `weight_packed`: `(2880, 1440)` uint8
   - `weight_scale`: `(2880, 180)` uint8 UE5M3
   - `bias`: `(2880,)` float16

3. AutoRound emitted the expected warning:

   ```text
   LLMC/llm-compressor does not currently support the NVFP4_E5M3 scheme.
   ```

   The checkpoint is still written as `nvfp4-e5m3-pack-quantized`; serving it
   requires the vLLM QDQ plugin E5M3 patch described in section 9.

## 7. Artifacts

Reference paths (not shipped):

| Model | Path | Shards | Tensors | Size |
|---|---|---:|---:|---:|
| BF16 source | `/path/to/gpt-oss-120b-BF16` | 73 | — | 233.69 GB |
| MXFP4 baseline | `/path/to/gpt-oss-120b` | 13 | — | 68.94 GB |
| NVFP4 | `runs/gpt-oss-120b-nvfp4/sweep/candidates/experts-nvfp4-rtn--f90da2bac58e/quantized/gpt-oss-120b-BF16-nvfp-w4g16` | 13 | 69,591 | 68.84 GB |
| NVFP4_E5M3 | `runs/gpt-oss-120b-e5m3-full/sweep/candidates/experts-nvfp4-e5m3-rtn-full--79e3c030b901/quantized/gpt-oss-120b-BF16-nvfp4v2-w4g16` | 14 | 41,943 | 68.84 GB |

Checkpoint identities:

| Field | NVFP4 | NVFP4_E5M3 |
|---|---|---|
| `checkpoint_fingerprint` | `6dcee7757808f7fad51a199f953503c37df268333d4e61d0922ba086c3c2bd44` | `5390981ec8e1caa9e6676064c96170c2ea1bf6005130a53c761711d97ac40d7f` |
| `requested_config_sha256` | `f90da2bac58e955330e3f86a9478b13f82dff1de1b01d775b53203ec184daf6f` | `79e3c030b901a5fbd0ac4aea1deede8f04bdea2408f6964a13afd8b9868eae70` |
| `resolved_config_sha256` | `d67d7c77db8ecd9cb15801ec61372de99806b114912e236fc9267cd6bbe7af3b` | `c127e563251a73b8483cb0acbedb34d8a89a91a72e9bf07bacf443c9d2733eee` |

The reference checkpoint directories also contain a Hugging Face style
`README.md` model card and a `patches/` directory. They are not part of this
example.

## 8. Evaluation

### 8.1 Protocol

The reference run used the same EvalScope driver and parameters for baseline and
candidates:

```text
driver          benchmark/evalscope/run_evalscope.sh
tasks           aime25, gpqa_diamond, gsm8k, mmlu
reasoning        high
temperature      1.0
top_p            1.0
max_tokens       65536
max_model_len    131072
batch_size       64
num_runs         1
tensor parallel  4
```

### 8.2 MXFP4 baseline

Reference result:

```text
eval_evalscope_high/evaluation_result.json
average 0.895325
```

Command (same INC evaluator, direct wrapper):

```bash
cd /path/to/gpt-oss-work

CUDA_VISIBLE_DEVICES=0,1,2,3 \
HF_HOME=/path/to/huggingface \
MODELSCOPE_CACHE=/path/to/modelscope \
FLASHINFER_WORKSPACE_BASE=/path/to/flashinfer \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
TOKENIZERS_PARALLELISM=false \
python run_evalscope_eval.py \
  --model /path/to/gpt-oss-120b \
  --eval-dir /path/to/gpt-oss-work/eval_evalscope_high \
  --tasks aime25,gpqa_diamond,gsm8k,mmlu \
  --reasoning-effort high \
  --temperature 1.0 --top-p 1.0 \
  --max-tokens 65536 --max-model-len 131072 \
  --gpu-memory-utilization 0.9 --eval-batch-size 64 \
  --num-runs 1 --request-timeout-s 18000 --run-timeout-s 86400
```

Direct `run_evalscope.sh` equivalent:

```bash
mkdir -p /path/to/gpt-oss-work/eval_inc_baseline_mxfp4
cd /path/to/gpt-oss-work/eval_inc_baseline_mxfp4

CUDA_VISIBLE_DEVICES=0,1,2,3 \
PATH=/path/to/gpt-oss-venv/bin:$PATH \
HF_HOME=/path/to/huggingface \
MODELSCOPE_CACHE=/path/to/modelscope \
FLASHINFER_WORKSPACE_BASE=/path/to/flashinfer \
VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false \
DEFAULT_SERVED_MODEL_NAME=gpt-oss-120b \
EVAL_TIMEOUT=18000 \
EXTRA_GENERATION_CONFIG='{"reasoning_effort":"high"}' \
bash /path/to/neural-compressor/benchmark/evalscope/run_evalscope.sh \
  --model_path=/path/to/gpt-oss-120b \
  --tasks=aime25,gpqa_diamond,gsm8k,mmlu \
  --num_runs=1 \
  --temperature=1.0 --top_p=1.0 \
  --max_tokens=65536 --max_model_len=131072 \
  --gpu_memory_utilization=0.9 --eval_batch_size=64
```

### 8.3 NVFP4 candidate

The completed `inc-quant` workflow evaluates the candidate automatically after
quantization. To reproduce only the evaluation with the same INC driver:

```bash
mkdir -p /path/to/gpt-oss-work/eval_inc_nvfp4
cd /path/to/gpt-oss-work/eval_inc_nvfp4

CUDA_VISIBLE_DEVICES=0,1,2,3 \
PATH=/path/to/gpt-oss-venv/bin:$PATH \
HF_HOME=/path/to/huggingface \
MODELSCOPE_CACHE=/path/to/modelscope \
FLASHINFER_WORKSPACE_BASE=/path/to/flashinfer \
VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false \
VLLM_QDQ=1 VLLM_QDQ_CUTE=1 \
DEFAULT_SERVED_MODEL_NAME=gpt-oss-120b \
EVAL_TIMEOUT=18000 \
EXTRA_GENERATION_CONFIG='{"reasoning_effort":"high"}' \
bash /path/to/neural-compressor/benchmark/evalscope/run_evalscope.sh \
  --model_path=runs/gpt-oss-120b-nvfp4/sweep/candidates/experts-nvfp4-rtn--f90da2bac58e/quantized/gpt-oss-120b-BF16-nvfp-w4g16 \
  --tasks=aime25,gpqa_diamond,gsm8k,mmlu \
  --num_runs=1 \
  --temperature=1.0 --top_p=1.0 \
  --max_tokens=65536 --max_model_len=131072 \
  --gpu_memory_utilization=0.9 --eval_batch_size=64
```

### 8.4 NVFP4_E5M3 candidate

The E5M3 workflow was intentionally stopped after quantization and audit,
so the E5M3 one-round evaluation was run separately with the same INC evaluator.
It used `run_evalscope_eval.py`, which calls the same
`make_benchmark_eval_fn(driver="evalscope_script")` and
`run_evalscope.sh`:

```bash
cd /path/to/gpt-oss-work

CUDA_VISIBLE_DEVICES=0,1,2,3 \
PATH=/path/to/gpt-oss-venv/bin:$PATH \
HF_HOME=/path/to/huggingface \
MODELSCOPE_CACHE=/path/to/modelscope \
FLASHINFER_WORKSPACE_BASE=/path/to/flashinfer_e5m3_1run \
VLLM_CACHE_ROOT=/path/to/vllm_cache_e5m3_1run \
VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false \
VLLM_QDQ=1 VLLM_QDQ_CUTE=1 \
python run_evalscope_eval.py \
  --model /path/to/gpt-oss-work/runs/gpt-oss-120b-e5m3-full/sweep/candidates/experts-nvfp4-e5m3-rtn-full--79e3c030b901/quantized/gpt-oss-120b-BF16-nvfp4v2-w4g16 \
  --eval-dir /path/to/gpt-oss-work/eval_evalscope_e5m3_1run \
  --tasks aime25,gpqa_diamond,gsm8k,mmlu \
  --reasoning-effort high \
  --temperature 1.0 --top-p 1.0 \
  --max-tokens 65536 --max-model-len 131072 \
  --gpu-memory-utilization 0.9 --eval-batch-size 64 \
  --num-runs 1 --request-timeout-s 18000 --run-timeout-s 86400
```

Direct `run_evalscope.sh` equivalent:

```bash
mkdir -p /path/to/gpt-oss-work/eval_inc_e5m3
cd /path/to/gpt-oss-work/eval_inc_e5m3

CUDA_VISIBLE_DEVICES=0,1,2,3 \
PATH=/path/to/gpt-oss-venv/bin:$PATH \
HF_HOME=/path/to/huggingface \
MODELSCOPE_CACHE=/path/to/modelscope \
FLASHINFER_WORKSPACE_BASE=/path/to/flashinfer_e5m3_inc \
VLLM_CACHE_ROOT=/path/to/vllm_cache_e5m3_inc \
VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false \
VLLM_QDQ=1 VLLM_QDQ_CUTE=1 \
DEFAULT_SERVED_MODEL_NAME=gpt-oss-120b \
EVAL_TIMEOUT=18000 \
EXTRA_GENERATION_CONFIG='{"reasoning_effort":"high"}' \
bash /path/to/neural-compressor/benchmark/evalscope/run_evalscope.sh \
  --model_path=runs/gpt-oss-120b-e5m3-full/sweep/candidates/experts-nvfp4-e5m3-rtn-full--79e3c030b901/quantized/gpt-oss-120b-BF16-nvfp4v2-w4g16 \
  --tasks=aime25,gpqa_diamond,gsm8k,mmlu \
  --num_runs=1 \
  --temperature=1.0 --top_p=1.0 \
  --max_tokens=65536 --max_model_len=131072 \
  --gpu_memory_utilization=0.9 --eval_batch_size=64
```

`run_evalscope.sh` does not write an `evaluation_result.json`; it writes
`<model>-tp4-evalscope/outputs_*/<task>/run1/reports/` and a summary log. Use
`run_evalscope_eval.py` when a standardized `EvaluationResult` is required.

### 8.5 QDQ path confirmation

Reference vLLM server logs:

NVFP4:

```text
quantization=compressed-tensors
NVFP4 QDQ MoE path selected: INCNvfp4QDQMoEMethod
```

NVFP4_E5M3:

```text
quantization=compressed-tensors
NVFP4_E5M3 QDQ MoE path selected: INCNvfp4UE5M3MoEMethod
(first layer: model.layers.0.mlp.experts, global_scale=False)
```

Each line appears 36 times, once per decoder layer.

## 9. Patches and environment requirements

### 9.1 AutoRound

Needed to produce the **NVFP4** checkpoint (and harmless for E5M3):

```text
patches/auto_round_gptoss_expert_names.patch
```

It adds `SequentialGPTOSSMoE` and `GptOssMLP` to
`get_expert_linear_names` / `get_expert_input_proj_names`. This lets
`set_amax_for_uncalibrated_experts` fill missing GPT-OSS expert amax from
calibrated peers. The patch is carried by the AutoRound branch
`feat/gpt-oss-expert-names` (commit `af35950a`).

For E5M3, the invalidity of AutoRound's automatic model-free route is why the
spec explicitly sets `disable_model_free=true`; no additional AutoRound patch is
required for the layout fix.

### 9.2 vLLM

Needed to serve both checkpoints on sm120:

```text
patches/vllm_all_nvfp4_gpt_oss.patch
```

It covers:

- per-expert compressed-tensors weight loading for GPT-OSS
- `swigluoai_uninterleave` for the separate gate/up expert tensors
- NVFP4 MoE bias registration and Marlin bias preparation
- bias plumbing through `fused_moe/config.py` and
  `fused_moe/oracle/nvfp4.py`

### 9.3 vllm-qdq-plugin

Committed in this repository under `benchmark/vllm-qdq-plugin`:

```text
f5a5fe6740 feat(vllm-qdq-plugin): support GPT-OSS NVFP4 and E5M3 MoE bias
```

It adds:

- `_native_nvfp4_moe_kernel_available` and the QDQ MoE selection for
  standard compressed-tensors NVFP4;
- `nvfp4-e5m3-pack-quantized` / `nvfp4-e5m3-gs-pack-quantized` routing to
  `INCNvfp4UE5M3MoEMethod`;
- GPT-OSS `w13_bias` / `w2_bias` handling in both Marlin MoE methods.

The reference run applied these changes to the installed `site-packages`
copy of the plugin; the repository commit is the source of truth.

### 9.4 Runtime note

On sm120 there is no native NVFP4 W4A4 GPT-OSS expert-bias kernel. vLLM
selects Marlin with NVFP4/UE5M3 weights and BF16 activations; the plugin
performs activation QDQ before the MoE kernel. Without the plugin patches,
stock vLLM may fail to load the E5M3 checkpoint or may select an incompatible
standard-NVFP4 path.

## 10. Why E5M3 is closer to the baseline

The two candidates use the same FP4 E2M1 value grid; the difference is the
block scale / global scale design:

- NVFP4: FP8 E4M3 block scales plus a static per-expert input global scale
  estimated from 128 × 2048 calibration samples.
- NVFP4_E5M3: unsigned UE5M3 block scales, no global scale, dynamic per-block
  activation QDQ.

A sampled weight dequantization comparison against the BF16 source
(gate/up/down, several layers/experts) showed E5M3 MAE about 32–36% lower than
standard NVFP4, for example:

| Weight | NVFP4 MAE | NVFP4_E5M3 MAE |
|---|---:|---:|
| L0 E0 gate | 0.000893 | 0.000590 |
| L0 E0 up | 0.001540 | 0.001005 |
| L0 E0 down | 0.000977 | 0.000626 |
| L32 E0 down | 0.333097 | 0.227293 |

This is consistent with the observed accuracy: standard NVFP4 loses 1.89% on
average, while E5M3 loses 0.16%. The earlier GPT-OSS amax repair is not the
main cause: only one expert (layer 32, expert 60) needed repair, and its
`input_global_scale` (114.4969) is the minimum of layer 32’s range
(114.50–309.94), exactly what “max amax from calibrated peers” predicts.

## 11. Large artifacts

The following are intentionally **not** included in this repository:

- model shards (`*.safetensors`) for the two ~69 GB checkpoints;
- vLLM server logs, EvalScope prediction/review files and driver logs;
- the 120B source and MXFP4 baseline weights.

Reference paths:

```text
NVFP4     /home/guest/lkk/gpt-oss-120b-work/runs/gpt-oss-120b-nvfp4
E5M3      /home/guest/lkk/gpt-oss-120b-work/runs/gpt-oss-120b-e5m3-full
baseline  /home/guest/lkk/gpt-oss-120b-work/eval_evalscope_high
E5M3 eval /home/guest/lkk/gpt-oss-120b-work/eval_evalscope_e5m3_1run
```

Key evidence files and hashes are listed in [`results.json`](results.json).
The complete reference report is
`/home/guest/lkk/gpt-oss-120b-work/NVFP4_E5M3_REPORT.md`.

## 12. Limitations

- **Single-run evaluation.** All scores are `num_runs=1` with
  `temperature=1.0`; re-run with `num_runs=3` and `SINGLE_RUN_TASKS=` for a
  more stable estimate.
- **QDQ simulation.** The numbers reflect the plugin QDQ path, not a native
  NVFP4 W4A4 kernel.
- **Baseline format.** The baseline is the original MXFP4 checkpoint; the
  candidate weights come from a BF16 release. The comparison includes both
  format and source-weight differences.
- **TP=4 only.** The checkpoint uses per-partition intermediate size 720
  (2880/4). TP=8 gives 360, which is not divisible by group size 16.
- **E5M3 is experimental.** It depends on the vLLM QDQ plugin E5M3 route and
  the `nvfp4-e5m3-pack-quantized` format. AutoRound warns that LLMC does not
  natively support it.
- **Model-free E5M3 is invalid for GPT-OSS.** Do not use the 73-shard output
  from an automatic model-free run; use `disable_model_free=true` and verify
  the per-expert shapes and biases.
- **Expert biases are FP16** in the exported checkpoints; vLLM converts them
  to BF16 at load time.

## 13. References

- [Intel Neural Compressor](https://github.com/intel/neural-compressor)
- [AutoRound](https://github.com/intel/auto-round)
- [vLLM](https://github.com/vllm-project/vllm)
- [EvalScope](https://github.com/modelscope/evalscope)
- [unsloth/gpt-oss-120b-BF16](https://huggingface.co/unsloth/gpt-oss-120b-BF16)
- [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b)
