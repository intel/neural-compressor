from unittest.mock import patch

import transformers

from neural_compressor.common.utils import Mode
from neural_compressor.torch.quantization import RTNConfig, quantize
from neural_compressor.torch.utils.utility import dump_model_op_stats


def _dump_stats(tune_cfg):
    with patch("neural_compressor.torch.utils.utility.Statistics") as stats_cls:
        dump_model_op_stats(Mode.QUANTIZE, tune_cfg)
    return stats_cls.call_args


def test_dump_model_op_stats_attributes_ops_to_their_own_type():
    tune_cfg = {
        ("transformer.h.0.attn.c_attn", "Conv1D"): RTNConfig(bits=4, group_size=32),
        ("transformer.h.0.mlp.c_fc", "Conv1D"): RTNConfig(bits=4, group_size=32),
        ("transformer.h.0.mlp.c_proj", "Conv1D"): RTNConfig(bits=4, group_size=32),
        ("lm_head", "Linear"): RTNConfig(dtype="fp32"),
    }
    stats = _dump_stats(tune_cfg)

    assert stats.kwargs["field_names"] == ["Op Type", "Total", "A32W4G32", "FP32"]
    assert stats.args[0] == [
        ["Conv1D", 3, 3, 0],
        ["Linear", 1, 0, 1],
    ]


def test_dump_model_op_stats_multiple_op_types_and_dtypes():
    tune_cfg = {
        ("lm_head", "Linear"): RTNConfig(bits=4, group_size=32),
        ("transformer.h.0.mlp.c_fc", "Conv1D"): RTNConfig(bits=8, group_size=-1),
        ("transformer.h.0.mlp.c_proj", "Conv1D"): RTNConfig(dtype="fp32"),
    }
    stats = _dump_stats(tune_cfg)

    assert stats.kwargs["field_names"] == ["Op Type", "Total", "A32W4G32", "A32W8G-1", "FP32"]
    assert stats.args[0] == [
        ["Linear", 1, 1, 0, 0],
        ["Conv1D", 2, 0, 1, 1],
    ]


def test_quantize_gpt2_reports_conv1d_and_linear_stats():
    config = transformers.GPT2Config(
        vocab_size=128, n_embd=32, n_layer=1, n_head=4, n_positions=32, bos_token_id=1, eos_token_id=2
    )
    model = transformers.GPT2LMHeadModel(config).eval()

    with patch("neural_compressor.torch.utils.utility.Statistics") as stats_cls:
        quantize(model, RTNConfig(bits=4, group_size=32, use_layer_wise=False))

    assert stats_cls.call_args.args[0] == [
        ["Conv1D", 4, 4, 0],
        ["Linear", 1, 0, 1],
    ]
