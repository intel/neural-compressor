<div align="center">

Intel® Neural Compressor
===========================
<h3> An open-source Python library supporting popular model compression techniques on mainstream deep learning frameworks (PyTorch and JAX)</h3>

<p align="center">
  <b>English</b> · <a href="https://github.com/intel/neural-compressor/blob/main/README.zh.md">简体中文</a>
</p>

[![python](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/intel/neural-compressor)
[![version](https://img.shields.io/badge/release-3.10-green)](https://github.com/intel/neural-compressor/releases)
[![license](https://img.shields.io/badge/license-Apache%202-blue)](https://github.com/intel/neural-compressor/blob/main/LICENSE)
[![coverage](https://img.shields.io/badge/coverage-85%25-green)](https://github.com/intel/neural-compressor)
[![Downloads](https://static.pepy.tech/personalized-badge/neural-compressor?period=total&units=international_system&left_color=grey&right_color=green&left_text=downloads)](https://pepy.tech/project/neural-compressor)

[Architecture](./docs/source/design.md#architecture)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[Workflow](./docs/source/design.md#workflows)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[Documentations](https://intel.github.io/neural-compressor)

---
<div align="left">

Intel® Neural Compressor aims to provide popular model compression techniques such as Weight-Only Quantization, FP8 Quantization, MX/NVFP4 Quantization, Quantization-Aware Training and Quantization-Aware Distillation for PyTorch, and Static/Dynamic Quantization (incl. SmoothQuant) for JAX.

* Support advanced quantization of Large Language Models (LLMs) and Vision-Language Models (VLMs) such as LLaMA, Qwen, DeepSeek, Flux, FramePack, etc., 
across diverse quantization techniques and low-precision data types through integration with [AutoRound](https://github.com/intel/auto-round).

* Support a wide range of Intel hardware such as [Intel Gaudi AI Accelerators](https://www.intel.com/content/www/us/en/products/details/processors/ai-accelerators/gaudi.html), [Intel Core Ultra Processors](https://www.intel.com/content/www/us/en/products/details/processors/core-ultra.html), [Intel Xeon Scalable Processors](https://www.intel.com/content/www/us/en/products/details/processors/xeon/scalable.html), 
[Intel Xeon CPU Max Series](https://www.intel.com/content/www/us/en/products/details/processors/xeon/max-series.html), and [Intel Arc B-Series Graphics](https://www.intel.com/content/www/us/en/products/details/discrete-gpus/arc.html) with extensive testing;
support AMD CPU, ARM CPU, and NVIDIA GPU with limited testing. 

## What's New
* [2026/03] FP8 quantization support for [Keras/JAX](./docs/source/JAX.md) (experimental) 
* [2026/03] FP8 KV cache/Attention static quantization with [AutoRound](./docs/source/PT_AutoRound.md) (experimental) 
* [2025/12] [NVFP4 quantization](./docs/source/PT_NVFP4Quant.md) experimental support
* [2025/10] [MXFP8 / MXFP4 quantization](./docs/source/PT_MXQuant.md) experimental support
* [2025/09] FP8 dynamic quantization, including Linear, FusedMoE on Intel Gaudi AI Accelerators
* [2025/05] FP8 static quantization of DeepSeek V3/R1 model on Intel Gaudi AI Accelerators

## Installation
Choose the necessary framework dependencies to install based on your deploy environment.
### Install Framework for PyTorch Backend (on-demand)
Intel Neural Compressor supports PyTorch with CPU, GPU and HPU. Please install the corresponding PyTorch version based on your hardware environment.
* [Install torch for CPU](https://pytorch.org/get-started/locally)    
* [Install torch for Intel GPU](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)    
* [Use Docker Image with torch installed for HPU](https://docs.habana.ai/en/latest/Installation_Guide/Bare_Metal_Fresh_OS.html#bare-metal-fresh-os-single-click)    
  **Note**: There is a version mapping between Intel Neural Compressor and Gaudi Software Stack, please refer to this [table](./docs/source/gaudi_version_map.md) and make sure to use a matched combination.    
* [Install torch for other platform](https://pytorch.org/get-started/locally)    

### Install Neural Compressor from pypi
```
# Framework extension API + PyTorch dependency
pip install neural-compressor-pt
# Framework extension API + JAX dependency
pip install neural-compressor-jax
```    
**Note**: Further installation methods can be found under [Installation Guide](./docs/source/installation_guide.md). check out our [FAQ](./docs/source/faq.md) for more details.

## Getting Started
After installing Intel Neural Compressor and [AutoRound](https://github.com/intel/auto-round) (`pip install neural-compressor-pt auto-round`), try your first quantization program. The following example quantizes an LLM to **MXFP4** in model-free mode, which quantizes the checkpoint weights directly without loading the model (RTN, about one minute on CPU for a 0.6B model), and then runs inference with the quantized model.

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

For better accuracy, load the model and use AutoRound tuning (`iters>0`) instead, see [MX quantization](./docs/source/PT_MXQuant.md). More details: [AutoRound](./docs/source/PT_AutoRound.md), [FP8 quantization](./docs/source/PT_FP8Quant.md), [weight-only quantization](./docs/source/PT_WeightOnlyQuant.md).

## Documentation

<table class="docutils">
  <thead>
  <tr>
    <th colspan="8">Overview</th>
  </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="2" align="center"><a href="./docs/source/design.md#architecture">Architecture</a></td>
      <td colspan="2" align="center"><a href="./docs/source/design.md#workflows">Workflow</a></td>
      <td colspan="2" align="center"><a href="https://intel.github.io/neural-compressor/latest/docs/source/api-doc/apis.html">APIs</a></td>
      <td colspan="2" align="center"><a href="./examples/README.md">Examples</a></td>
    </tr>
  </tbody>
  <thead>
    <tr>
      <th colspan="8">PyTorch Extension APIs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
        <td colspan="8" align="center"><a href="./docs/source/PyTorch.md">Overview</a></td>
    </tr>
    <tr>
        <td colspan="3" align="center"><a href="./docs/source/PT_WeightOnlyQuant.md">Weight-Only Quantization</a></td>
        <td colspan="3" align="center"><a href="./docs/source/PT_FP8Quant.md">FP8 Quantization</a></td>
        <td colspan="2" align="center"><a href="./docs/source/PT_AutoRound.md">AutoRound</a></td>
    </tr>
    <tr>
        <td colspan="3" align="center"><a href="./docs/source/PT_MXQuant.md">MX Quantization</a></td>
        <td colspan="3" align="center"><a href="./docs/source/PT_NVFP4Quant.md">NVFP4 Quantization</a></td>
        <td colspan="2" align="center"><a href="./docs/source/PT_QAT.md">Quantization-Aware Training / Distillation</a></td>
    </tr>
  </tbody>
  <thead>
      <tr>
        <th colspan="8">JAX Extension APIs</th>
      </tr>
  </thead>
  <tbody>
      <tr>
          <td colspan="8" align="center"><a href="./docs/source/JAX.md">Overview</a></td>
      </tr>
  </tbody>
  <thead>
      <tr>
        <th colspan="8">Other Modules</th>
      </tr>
  </thead>
  <tbody>
      <tr>
          <td colspan="8" align="center"><a href="./docs/source/autotune.md">Auto Tune</a></td>
      </tr>
  </tbody>
</table>

## Selected Publications/Events

* arXiv: [Faster Inference of LLMs using FP8 on the Intel Gaudi](https://arxiv.org/abs/2503.09975) (Mar 2025)
* PyTorch landscape: [PyTorch general optimizations](https://landscape.pytorch.org/) (Mar 2025)
* Blog on SqueezeBits: [[Intel Gaudi] #4. FP8 Quantization](https://blog.squeezebits.com/intel-gaudi-4-fp8-quantization--40269) (Jan 2025)

> **Note**:
> View [Full Publication List](https://github.com/intel/neural-compressor/blob/main/docs/source/publication_list.md).

## Additional Content

* [Contribution Guidelines](./docs/source/CONTRIBUTING.md)
* [Legal Information](./docs/source/legal_information.md)
* [Security Policy](SECURITY.md)

## Communication
- [GitHub Issues](https://github.com/intel/neural-compressor/issues): mainly for bug reports, new feature requests, question asking, etc.
- [Email](mailto:inc.maintainers@intel.com): welcome to raise any interesting research ideas on model compression techniques by email for collaborations.
