# Examples

Intel® Neural Compressor validated examples with multiple compression techniques, including post-training quantization, quantization-aware training and quantization-aware distillation.

For a minimal FP8 quantization walkthrough, see the [hello world FP8 example](./helloworld/fp8_example).

# PyTorch Examples

## Weight-Activation Quantization
<table>
<thead>
  <tr>
    <th>Model</th>
    <th>Domain</th>
    <th>Method </th>
    <th>Examples</th>
  </tr>
</thead>
<tbody>
<tr>
    <td>deepseek-ai/DeepSeek-V4</td>
    <td>Natural Language Processing</td>
    <td>Quantization (MXFP8/MXFP4)</td>
    <td><a href="./pytorch/llm/deepseekv4">link</a></td>
</tr>
<tr>
    <td>deepseek-ai/DeepSeek-R1</td>
    <td>Natural Language Processing</td>
    <td>Quantization (MXFP8/MXFP4/NVFP4)</td>
    <td><a href="./pytorch/llm/deepseek">link</a></td>
</tr>
<tr>
    <td>Qwen/Qwen3-235B-A22B</td>
    <td>Natural Language Processing</td>
    <td>Quantization (MXFP8/MXFP4)</td>
    <td><a href="./pytorch/llm/qwen">link</a></td>
</tr>
<tr>
    <td>moonshotai/Kimi-K2.6</td>
    <td>Natural Language Processing</td>
    <td>Quantization (MXFP4)</td>
    <td><a href="./pytorch/llm/kimi-glm">link</a></td>
</tr>
<tr>
    <td>zai-org/GLM-5.2</td>
    <td>Natural Language Processing</td>
    <td>Quantization (MXFP4)</td>
    <td><a href="./pytorch/llm/kimi-glm">link</a></td>
</tr>
<tr>
    <td>MiniMaxAI/MiniMax-M2.7</td>
    <td>Natural Language Processing</td>
    <td>Quantization (MXFP4)</td>
    <td><a href="./pytorch/llm/minimax">link</a></td>
</tr>
<tr>
    <td>Framepack</td>
    <td>Image + Text to Video</td>
    <td>Quantization (MXFP8/FP8)</td>
    <td><a href="./pytorch/diffusion_model/framepack">link</a></td>
</tr>
<tr>
    <td>SDXL</td>
    <td>Text to Image</td>
    <td>Quantization (MXFP8)</td>
    <td><a href="./pytorch/diffusion_model/sdxl">link</a></td>
</tr>
<tr>
    <td>FLUX.1-dev</td>
    <td>Text to Image</td>
    <td>Quantization (MXFP8/FP8)</td>
    <td><a href="./pytorch/diffusion_model/flux">link</a></td>
</tr>
<tr>
    <td>Wan-AI/Wan2.2-I2V-A14B-Diffusers</td>
    <td>Image to Video</td>
    <td>Quantization (MXFP8/FP8)</td>
    <td><a href="./pytorch/diffusion_model/wan">link</a></td>
</tr>
<tr>
    <td>Wan-AI/Wan2.2-T2V-A14B-Diffusers</td>
    <td>Text to Video</td>
    <td>Quantization (MXFP8/FP8)</td>
    <td><a href="./pytorch/diffusion_model/wan">link</a></td>
</tr>
<tr>
    <td>Wan-AI/Wan2.2-S2V-14B</td>
    <td>Subject to Video</td>
    <td>Quantization (MXFP8/FP8)</td>
    <td><a href="./pytorch/diffusion_model/wan">link</a></td>
</tr>
<tr>
    <td rowspan="2">Llama-3.1-8B-Instruct</td>
    <td rowspan="2">Natural Language Processing</td>
    <td>Mixed Precision (MXFP4+MXFP8)</td>
    <td><a href="./pytorch/llm/llama3/README.md#llama-31-8b-mxfp4-mixed-with-mxfp8-target_bits78">link</a></td>
</tr>
<tr>
    <td>Quantization (MXFP4/MXFP8/NVFP4)</td>
    <td><a href="./pytorch/llm/llama3/README.md#demo-mxfp4-mxfp8-nvfp4-unvfp4">link</a></td>
</tr>
<tr>
    <td rowspan="2">Llama-3.1-70B-Instruct</td>
    <td rowspan="2">Natural Language Processing</td>
<tr>
    <td>Quantization (MXFP8/NVFP4/uNVFP4)</td>
    <td><a href="./pytorch/llm/llama3/README.md#llama-31-70b-mxfp8">link</a></td>
</tr>
<tr>
    <td rowspan="2">Llama-3.3-70B-Instruct</td>
    <td rowspan="2">Natural Language Processing</td>
    <td>Mixed Precision (MXFP4+MXFP8)</td>
    <td><a href="./pytorch/llm/llama3/README.md#llama-33-70b-mxfp4-mixed-with-mxfp8-target_bits58">link</a></td>
</tr>
<tr>
    <td>Quantization (MXFP4/MXFP8/NVFP4)</td>
    <td><a href="./pytorch/llm/llama3/README.md#demo-mxfp4-mxfp8-nvfp4-unvfp4">link</a></td>
</tr>
<tr>
    <td>meta-llama/Llama-3.1-405B-Instruct, meta-llama/Llama-2-70b-hf</td>
    <td>Natural Language Processing</td>
    <td>Quantization (FP8, Intel Gaudi)</td>
    <td><a href="./pytorch/llm/others/fp8_gaudi">link</a></td>
</tr>
<tr>
    <td>DLRM v2</td>
    <td>Recommendation</td>
    <td>Quantization (FP8)</td>
    <td><a href="./pytorch/recommendation/dlrm_v2">link</a></td>
</tr>
</tbody>
</table>

## Weight-only Quantization
<table>
<thead>
  <tr>
    <th>Model</th>
    <th>Domain</th>
    <th>Method </th>
    <th>Examples</th>
  </tr>
</thead>
<tbody>
<tr>
    <td>gpt_j</td>
    <td>Natural Language Processing</td>
    <td>Weight-Only Quantization</td>
    <td><a href="./pytorch/llm/others/weight_only">link</a></td>
</tr>
<tr>
    <td>llama2_7b</td>
    <td>Natural Language Processing</td>
    <td>Weight-Only Quantization</td>
    <td><a href="./pytorch/llm/others/weight_only">link</a></td>
</tr>
<tr>
    <td>opt_125m</td>
    <td>Natural Language Processing</td>
    <td>Weight-Only Quantization</td>
    <td><a href="./pytorch/llm/others/weight_only">link</a></td>
</tr>
</tbody>
</table>

## Quantization-Aware Training / Distillation
<table>
<thead>
  <tr>
    <th>Model</th>
    <th>Domain</th>
    <th>Method </th>
    <th>Examples</th>
  </tr>
</thead>
<tbody>
<tr>
    <td>meta-llama/Llama-3.1-8B</td>
    <td>Natural Language Processing</td>
    <td>Quantization-Aware Training (MXFP8/MXFP4)</td>
    <td><a href="./pytorch/llm/others/qat">link</a></td>
</tr>
<tr>
    <td>Qwen/Qwen3.8-27B</td>
    <td>Natural Language Processing</td>
    <td>Quantization-Aware Distillation</td>
    <td><a href="./pytorch/llm/qwen/qad">link</a></td>
</tr>
</tbody>
</table>

# JAX Examples

<table>
<thead>
  <tr>
    <th>Model</th>
    <th>Domain</th>
    <th>Method </th>
    <th>Examples</th>
  </tr>
</thead>
<tbody>
<tr>
    <td>Gemma3</td>
    <td>Natural Language Processing</td>
    <td>Static Quantization (FP8)</td>
    <td><a href="./jax/keras/gemma">link</a></td>
</tr>
<tr>
    <td>ViT</td>
    <td>Image Classification</td>
    <td>Static Quantization (FP8/INT8)</td>
    <td><a href="./jax/keras/vit">link</a></td>
</tr>
<tr>
    <td>Simple Keras model</td>
    <td>-</td>
    <td>Static/Dynamic Quantization, Save/Load</td>
    <td><a href="./jax/keras/simple_model">link</a></td>
</tr>
</tbody>
</table>
