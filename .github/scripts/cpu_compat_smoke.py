# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Check CPU AutoRound quantization using the installed Neural Compressor wheel."""

import tempfile
from importlib.metadata import distribution, version
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

import neural_compressor.torch as inc_torch
from neural_compressor.torch.quantization import AutoRoundConfig, convert, prepare


def main():
    """Verify installed imports, AutoRound quantization, export and reload on CPU."""
    package = distribution("neural-compressor-pt")
    installed = package.locate_file("neural_compressor/torch/__init__.py")
    assert Path(inc_torch.__file__).resolve() == Path(installed).resolve()

    # A tiny random model avoids downloads. Its dimensions are multiples of the default group size (128).
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    model = LlamaForCausalLM(config).eval()
    inputs = torch.arange(32).reshape(1, -1)
    with torch.inference_mode():
        reference = model(inputs).logits

    # Windows can keep the exported weights memory-mapped until the process exits.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as output_dir:
        quant_config = AutoRoundConfig(
            iters=1,
            seqlen=32,
            nsamples=1,
            device_map="cpu",
            # Some hosted Windows runners report bf16 support but crash with an illegal instruction in bf16 tuning.
            amp=False,
            export_format="auto_round",
            output_dir=output_dir,
            reloading=False,  # INC only logs reload errors, so reload explicitly below.
        )
        prepared = prepare(model, quant_config)
        prepared(inputs)
        quantized = convert(prepared)

        loaded, info = AutoModelForCausalLM.from_pretrained(quantized.name_or_path, output_loading_info=True)
        assert not info["missing_keys"], info["missing_keys"]
        assert not info["unexpected_keys"], info["unexpected_keys"]
        assert loaded.config.quantization_config.bits == 4
        assert type(loaded.model.layers[0].self_attn.q_proj) is not nn.Linear

        with torch.inference_mode():
            output = loaded(inputs).logits
        assert output.device.type == "cpu"
        # Losing the decoder weights gives a similarity below 0.5 for this model.
        similarity = nn.functional.cosine_similarity(output.flatten(), reference.flatten(), dim=0)
        assert similarity > 0.95, f"Quantized output diverged from FP32: cosine similarity {similarity}"

    print(
        f"CPU AutoRound quantization passed: Neural Compressor {package.version}, "
        f"auto-round {version('auto-round')}, torch {torch.__version__}, cosine similarity {similarity:.4f}"
    )


if __name__ == "__main__":
    main()
