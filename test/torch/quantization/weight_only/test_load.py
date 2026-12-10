import copy
import shutil

import huggingface_hub
import pytest
import torch
import transformers

from neural_compressor.torch.algorithms.weight_only.save_load import WOQModelLoader
from neural_compressor.torch.quantization import RTNConfig, load, quantize
from neural_compressor.torch.utils import SaveLoadFormat, accelerator, is_hpu_available

device = accelerator.current_device_name()


def test_load_rtn_preserves_config_for_similar_module_names(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(4, 1, bias=False)
            self.fc10 = torch.nn.Linear(4, 1, bias=False)
            self.fc1.weight.data.copy_(torch.tensor([[0.0, -0.25, 0.75, 1.75]]))
            self.fc10.weight.data.copy_(torch.tensor([[-0.0625, 0.0, 0.0625, 7.9375]]))

        def forward(self, x):
            return torch.cat((self.fc1(x), self.fc10(x)), dim=-1)

    model = Model()
    original_model = copy.deepcopy(model)
    quant_config = RTNConfig(bits=8, group_size=-1, use_layer_wise=False)
    quant_config.set_local("fc1$", RTNConfig(bits=4, group_size=-1, use_layer_wise=False))
    q_model = quantize(model, quant_config=quant_config)
    assert [q_model.fc1.bits, q_model.fc10.bits] == [4, 8]
    inputs = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    output = q_model(inputs)
    assert torch.equal(output, torch.tensor([[0.0, -0.0625]]))

    q_model.save(tmp_path)
    loaded_model = load(tmp_path, original_model=original_model)

    assert [loaded_model.fc1.bits, loaded_model.fc10.bits] == [4, 8]
    assert torch.equal(loaded_model(inputs), output)


class TestHFModelLoad:
    def setup_class(self):
        self.model_name = "TheBloke/TinyLlama-1.1B-python-v0.1-GPTQ"
        self.example_inputs = torch.tensor([[10, 20, 30, 40, 50, 60]], dtype=torch.long).to(device)
        self.local_cache = "local_cache"

        self.local_hf_model = "TinyLlama-1.1B-Chat-v0.1-GPTQ"
        huggingface_hub.snapshot_download(self.model_name, local_dir=self.local_hf_model)

    def teardown_class(self):
        shutil.rmtree("TinyLlama-1.1B-python-v0.1-GPTQ", ignore_errors=True)
        shutil.rmtree("saved_results", ignore_errors=True)
        shutil.rmtree("nc_workspace", ignore_errors=True)
        shutil.rmtree("local_cache", ignore_errors=True)

    def get_woq_linear_num(self, model, woq_module_type_name):
        woq_linear_num = 0
        for _, module in model.named_modules():
            if module.__class__.__name__ == woq_module_type_name:
                woq_linear_num += 1
        return woq_linear_num

    def test_load_hf_woq_model_cpu(self):
        # use huggingface model_id (format=huggingface, device="cpu")
        qmodel = load(
            model_name_or_path=self.model_name, format="huggingface", torch_dtype=torch.float32
        )  # 'torch_dtype=torch.float32' for cpu test
        assert (
            self.get_woq_linear_num(qmodel, "INCWeightOnlyLinear") == 154
        ), "Incorrect number of INCWeightOnlyLinear modules"
        output = qmodel(self.example_inputs.to("cpu"))[0]
        assert len(output) > 0, "Not loading the model correctly"

        # use huggingface local model_path (format=huggingface, device="cpu")
        qmodel = load(
            model_name_or_path=self.local_hf_model, format="huggingface", torch_dtype=torch.float32
        )  # 'torch_dtype=torch.float32' for cpu test
        assert (
            self.get_woq_linear_num(qmodel, "INCWeightOnlyLinear") == 154
        ), "Incorrect number of INCWeightOnlyLinear modules"
        output = qmodel(self.example_inputs.to("cpu"))[0]
        assert len(output) > 0, "Not loading the model correctly"

    @pytest.mark.skipif(not is_hpu_available(), reason="no hpex in environment here.")
    def test_load_hf_woq_model_hpu(self):
        # use huggingface model_id (format=huggingface, device="hpu")
        # first load: linear -> INCWeightOnlyLinear -> HPUWeightOnlyLinear, save hpu_model.safetensors to local cache dir
        model = load(
            model_name_or_path=self.model_name,
            format="huggingface",
            device="hpu",
            torch_dtype=torch.bfloat16,
            cache_dir=self.local_cache,
        )
        assert (
            self.get_woq_linear_num(model, "HPUWeightOnlyLinear") == 154
        ), "Incorrect number of HPUWeightOnlyLinear modules"
        output1 = model(self.example_inputs)[0]

        # second load: linear -> HPUWeightOnlyLinear using hpu_model.safetensors saved in local cache dir
        model = load(
            model_name_or_path=self.model_name,
            format="huggingface",
            device="hpu",
            torch_dtype=torch.bfloat16,
            cache_dir=self.local_cache,
        )
        assert (
            self.get_woq_linear_num(model, "HPUWeightOnlyLinear") == 154
        ), "Incorrect number of HPUWeightOnlyLinear modules"
        output2 = model(self.example_inputs)[0]

        assert torch.equal(
            output1, output2
        ), "The model loaded the second time is different from the model loaded the first time"

    @pytest.mark.skipif(not is_hpu_available(), reason="no hpex in environment here.")
    def test_load_hf_woq_model_hpu_special_case(self):
        # this model contains tensors sharing memory
        model = load(
            model_name_or_path="ybelkada/opt-125m-gptq-4bit",
            format="huggingface",
            device="hpu",
            torch_dtype=torch.bfloat16,
            cache_dir=self.local_cache,
        )
        assert model is not None, "Model not loaded correctly"


def test_load_weight_file_uses_weights_only(monkeypatch):
    loader = WOQModelLoader(model_name_or_path="dummy", format=SaveLoadFormat.DEFAULT)
    calls = []

    def _fake_torch_load(path, **kwargs):
        calls.append((path, kwargs))
        return {"w": torch.tensor([1])}

    monkeypatch.setattr(torch, "load", _fake_torch_load)

    loaded = loader._load_weight_file("dummy.pt")

    assert loaded["w"].item() == 1
    assert len(calls) == 1
    assert calls[0][0] == "dummy.pt"
    assert calls[0][1].get("weights_only") is True


def test_load_weight_file_raises_runtime_error_for_legacy_torch(monkeypatch):
    loader = WOQModelLoader(model_name_or_path="dummy", format=SaveLoadFormat.DEFAULT)
    calls = []

    def _fake_torch_load(path, **kwargs):
        calls.append((path, kwargs))
        if "weights_only" in kwargs:
            raise TypeError("weights_only is unsupported")

    monkeypatch.setattr(torch, "load", _fake_torch_load)

    with pytest.raises(RuntimeError, match="requires torch>=2.0"):
        loader._load_weight_file("legacy.pt")

    assert len(calls) == 1
    assert calls[0][0] == "legacy.pt"
    assert calls[0][1].get("weights_only") is True


def test_load_weight_file_raises_runtime_error_for_non_type_error(monkeypatch):
    loader = WOQModelLoader(model_name_or_path="dummy", format=SaveLoadFormat.DEFAULT)

    def _fake_torch_load(path, **kwargs):
        raise RuntimeError("corrupted checkpoint")

    monkeypatch.setattr(torch, "load", _fake_torch_load)

    with pytest.raises(RuntimeError, match="weights_only=True") as exc_info:
        loader._load_weight_file("broken.pt")

    assert "qconfig.json" in str(exc_info.value)
