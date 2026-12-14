# Getting Started

1. [Quick Samples](#quick-samples)

2. [Feature Matrix](#feature-matrix)

## Quick Samples

```shell
# Install Intel Neural Compressor and AutoRound
pip install neural-compressor-pt auto-round
```

The following example quantizes an LLM to **MXFP4** in model-free mode, which quantizes the checkpoint weights directly without loading the model, and then runs inference with the quantized model.

```python
from transformers import AutoTokenizer

from neural_compressor.torch.quantization import AutoRoundConfig, convert, prepare


def main():
    model_name = "Qwen/Qwen3-0.6B"
    # Model-free MXFP4 quantization (RTN): quantize the checkpoint weights directly without loading the model
    quant_config = AutoRoundConfig(
        model_free=True, scheme="MXFP4", export_format="auto_round", output_dir="./qwen3-0.6b-mxfp4"
    )
    model = convert(prepare(model_name, quant_config))  # saved to output_dir, then reloaded for inference

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    inputs = tokenizer("There is a girl who likes adventure,", return_tensors="pt").to(model.device)
    print(tokenizer.decode(model.generate(**inputs, max_new_tokens=20)[0]))


if __name__ == "__main__":  # required: model-free mode uses multiprocessing
    main()
```

For better accuracy, load the model and use AutoRound tuning (`iters>0`) instead, see [MX Quantization](PT_MXQuant.md).

## Feature Matrix

Intel Neural Compressor extends PyTorch and JAX's APIs to support compression techniques.
The project mainly focuses on quantization-related features, especially for algorithms that benefit LLM accuracy and inference.
It also provides some common modules across different frameworks. For example, Auto-tune supports accuracy-driven quantization.

- **Overview**: [Architecture](design.md#architecture), [Workflow](design.md#workflows), [APIs](api-doc/apis.rst), [Examples](/examples/README.md)
- **PyTorch Extension APIs**: [Overview](PyTorch.md)
  - [Weight-Only Quantization](PT_WeightOnlyQuant.md)
  - [AutoRound](PT_AutoRound.md)
  - [FP8 Quantization](PT_FP8Quant.md)
  - [MX Quantization](PT_MXQuant.md)
  - [NVFP4 Quantization](PT_NVFP4Quant.md)
  - [Quantization-Aware Training](PT_QAT.md)
  - [Quantization-Aware Distillation](PT_QAT.md#unified-fake-quant-qat-distillation-kd-qad-and-compressed-tensors-export)
- **JAX Extension APIs**: [Overview](JAX.md)
- **Other Modules**: [Auto Tune](autotune.md)
