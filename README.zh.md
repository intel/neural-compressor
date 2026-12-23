<div align="center">

Intel® Neural Compressor
===========================
<h3> 支持主流深度学习框架（PyTorch 和 JAX）中常用模型压缩技术的开源 Python 库</h3>

<p align="center">
  <a href="https://github.com/intel/neural-compressor/blob/main/README.md">English</a> · <b>简体中文</b>
</p>

[![python](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/intel/neural-compressor)
[![version](https://img.shields.io/badge/release-3.10-green)](https://github.com/intel/neural-compressor/releases)
[![license](https://img.shields.io/badge/license-Apache%202-blue)](https://github.com/intel/neural-compressor/blob/main/LICENSE)
[![coverage](https://img.shields.io/badge/coverage-85%25-green)](https://github.com/intel/neural-compressor)
[![Downloads](https://static.pepy.tech/personalized-badge/neural-compressor?period=total&units=international_system&left_color=grey&right_color=green&left_text=downloads)](https://pepy.tech/project/neural-compressor)

[架构设计](./docs/source/design.md#architecture)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[工作流](./docs/source/design.md#workflows)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[官方文档](https://intel.github.io/neural-compressor)

---
<div align="left">

Intel® Neural Compressor 旨在提供主流的模型压缩技术：PyTorch 侧包括仅权重量化（Weight-Only Quantization）、FP8 量化、MX/NVFP4 量化、量化感知训练（Quantization-Aware Training）与量化感知蒸馏（Quantization-Aware Distillation）；JAX 侧包括静态/动态量化（含 SmoothQuant）。

* 通过与 [AutoRound](https://github.com/intel/auto-round) 的深度集成，支持大语言模型（LLM）与视觉-语言模型（VLM）（如 LLaMA、Qwen、DeepSeek、Flux、FramePack 等）跨多种量化技术和低精度数据类型的前沿量化。

* 经过广泛严格测试，全面支持各类 Intel 硬件，如 [Intel Gaudi AI 加速器](https://www.intel.com/content/www/us/en/products/details/processors/ai-accelerators/gaudi.html)、[Intel Core Ultra 处理器](https://www.intel.com/content/www/us/en/products/details/processors/core-ultra.html)、[Intel Xeon 可扩展处理器](https://www.intel.com/content/www/us/en/products/details/processors/xeon/scalable.html)、[Intel Xeon CPU Max 系列](https://www.intel.com/content/www/us/en/products/details/processors/xeon/max-series.html) 以及 [Intel Arc B 系列显卡](https://www.intel.com/content/www/us/en/products/details/discrete-gpus/arc.html)；同时提供针对 AMD CPU、ARM CPU 以及 NVIDIA GPU 的基础测试支持。

## 最新动态
* [2026/12] 实验性支持 [QAT / QAD](./docs/source/PT_QAT_QAD.md)
* [2026/09] 实验性支持采用 E5M3 缩放的 NVFP4 量化
* [2026/03] 支持针对 [Keras/JAX](./docs/source/JAX.md) 的 FP8 量化
* [2026/03] 通过 [AutoRound](./docs/source/PT_AutoRound.md) 支持 FP8 KV 缓存/注意力静态量化
* [2025/12] 实验性支持 [NVFP4 量化](./docs/source/PT_NVFP4Quant.md)
* [2025/10] 支持 [MXFP8 / MXFP4 量化](./docs/source/PT_MXQuant.md)

## 安装指南
请根据您的部署环境选择并安装相应的框架依赖。
### 按需安装 PyTorch 后端框架
Intel Neural Compressor 支持配备 CPU、GPU 和 HPU 的 PyTorch 环境。请根据您的硬件环境安装对应的 PyTorch 版本。
* [安装面向 CPU 的 torch](https://pytorch.org/get-started/locally)
* [安装面向 Intel GPU 的 torch](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
* [使用针对 HPU 预装 torch 的 Docker 镜像](https://docs.habana.ai/en/latest/Installation_Guide/Bare_Metal_Fresh_OS.html#bare-metal-fresh-os-single-click)
  **注意**：Intel Neural Compressor 与 Gaudi 软件栈之间存在版本映射关系，请参阅[版本对应表](./docs/source/gaudi_version_map.md)并确保使用相互匹配的组合版本。
* [安装面向其他平台的 torch](https://pytorch.org/get-started/locally)

### 从 PyPI 安装 Neural Compressor
```
# 框架扩展 API + PyTorch 依赖
pip install neural-compressor-pt
# 框架扩展 API + JAX 依赖
pip install neural-compressor-jax
```
**注意**：更多安装方式请参阅[安装指南](./docs/source/installation_guide.md)。如遇问题，请查看我们的[常见问题解答（FAQ）](./docs/source/faq.md)。

## 快速上手
安装 Intel Neural Compressor 与 [AutoRound](https://github.com/intel/auto-round)（`pip install neural-compressor-pt auto-round`）后，即可尝试您的第一个量化程序。以下示例以 model-free 模式将大语言模型量化为 **MXFP4**：无需加载模型，直接量化 checkpoint 权重（RTN，0.6B 模型在 CPU 上约需一分钟），随后使用量化后的模型进行推理。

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

如需更高精度，请加载模型并使用 AutoRound 调优（`iters>0`），详见 [MX 量化](./docs/source/PT_MXQuant.md)。更多详情：[AutoRound](./docs/source/PT_AutoRound.md)、[FP8 量化](./docs/source/PT_FP8Quant.md)、[仅权重量化](./docs/source/PT_WeightOnlyQuant.md)。

## 文档导航

<table class="docutils">
  <thead>
  <tr>
    <th colspan="8">概述 (Overview)</th>
  </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="2" align="center"><a href="./docs/source/design.md#architecture">架构设计</a></td>
      <td colspan="2" align="center"><a href="./docs/source/design.md#workflows">工作流</a></td>
      <td colspan="2" align="center"><a href="https://intel.github.io/neural-compressor/latest/docs/source/api-doc/apis.html">API 列表</a></td>
      <td colspan="2" align="center"><a href="./examples/README.md">示例代码</a></td>
    </tr>
  </tbody>
  <thead>
    <tr>
      <th colspan="8">PyTorch 扩展 API</th>
    </tr>
  </thead>
  <tbody>
    <tr>
        <td colspan="8" align="center"><a href="./docs/source/PyTorch.md">概述</a></td>
    </tr>
    <tr>
        <td colspan="3" align="center"><a href="./docs/source/PT_WeightOnlyQuant.md">仅权重量化</a></td>
        <td colspan="3" align="center"><a href="./docs/source/PT_FP8Quant.md">FP8 量化</a></td>
        <td colspan="2" align="center"><a href="./docs/source/PT_AutoRound.md">AutoRound</a></td>
    </tr>
    <tr>
        <td colspan="3" align="center"><a href="./docs/source/PT_MXQuant.md">MX 量化</a></td>
        <td colspan="3" align="center"><a href="./docs/source/PT_NVFP4Quant.md">NVFP4 量化</a></td>
        <td colspan="2" align="center"><a href="./docs/source/PT_QAT_QAD.md">量化感知训练/蒸馏 (QAT/QAD)</a></td>
    </tr>
  </tbody>
  <thead>
      <tr>
        <th colspan="8">JAX 扩展 API</th>
      </tr>
  </thead>
  <tbody>
      <tr>
          <td colspan="8" align="center"><a href="./docs/source/JAX.md">概述</a></td>
      </tr>
  </tbody>
  <thead>
      <tr>
        <th colspan="8">其他模块</th>
      </tr>
  </thead>
  <tbody>
      <tr>
          <td colspan="8" align="center"><a href="./docs/source/autotune.md">自动调优 (Auto Tune)</a></td>
      </tr>
  </tbody>
</table>

## 精选论文发表与行业动态

* arXiv: [Faster Inference of LLMs using FP8 on the Intel Gaudi](https://arxiv.org/abs/2503.09975) (Mar 2025)
* PyTorch landscape: [PyTorch general optimizations](https://landscape.pytorch.org/) (Mar 2025)
* Blog on SqueezeBits: [[Intel Gaudi] #4. FP8 Quantization](https://blog.squeezebits.com/intel-gaudi-4-fp8-quantization--40269) (Jan 2025)

> **说明**：
> 查看[完整论文发表列表](https://github.com/intel/neural-compressor/blob/main/docs/source/publication_list.md)。

## 更多资源

* [贡献指南](./docs/source/CONTRIBUTING.md)
* [法律信息](./docs/source/legal_information.md)
* [安全策略](SECURITY.md)

## 交流与反馈
- [GitHub Issues](https://github.com/intel/neural-compressor/issues)：主要用于缺陷反馈、新功能需求提议与技术提问等。
- [电子邮件](mailto:inc.maintainers@intel.com)：欢迎通过邮件提出关于模型压缩技术的各类有趣研究设想以开展深度合作。

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月22日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
