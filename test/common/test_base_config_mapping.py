# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Common configuration mapping tests without any framework or model imports."""

from neural_compressor.common import base_config


class _MappingConfig(base_config.BaseConfig):
    """A concrete public BaseConfig extension for operator metadata tests."""

    name = "mapping_test"
    params_list = ["bits"]

    def __init__(self, bits=8, white_list=base_config.DEFAULT_WHITE_LIST):
        """Initialize through the SDK's normal global/local configuration lifecycle."""
        super().__init__(white_list=white_list)
        self.bits = bits
        self._post_init()

    @classmethod
    def register_supported_configs(cls):
        """Keep framework registration outside these common metadata tests."""
        return []

    @classmethod
    def get_config_set_for_tuning(cls):
        """Keep execution and tuning outside these common metadata tests."""
        return []


MODEL_INFO = [("block0", "Linear"), ("block1", "Linear")]


def _assert_bits(mapping, expected):
    assert list(mapping) == list(expected)
    for operator, bits in expected.items():
        assert isinstance(mapping[operator], base_config.BaseConfig)
        assert mapping[operator].bits == bits


def test_mapping_uses_supplied_global_when_receiver_has_none():
    receiver = _MappingConfig(white_list=None)
    supplied = _MappingConfig(bits=4)

    mapping = receiver.to_config_mapping(config_list=[supplied], model_info=MODEL_INFO)

    _assert_bits(mapping, {("block0", "Linear"): 4, ("block1", "Linear"): 4})


def test_mapping_skips_global_for_supplied_local_only_config():
    receiver = _MappingConfig(bits=4)
    supplied = _MappingConfig(white_list=None)
    supplied.set_local("block0", _MappingConfig(bits=8, white_list=None))

    mapping = receiver.to_config_mapping(config_list=[supplied], model_info=MODEL_INFO)

    _assert_bits(mapping, {("block0", "Linear"): 8})


def test_mapping_preserves_supplied_local_overrides():
    receiver = _MappingConfig(white_list=None)
    supplied = _MappingConfig(bits=8)
    supplied.set_local("block0", _MappingConfig(bits=4, white_list=None))

    mapping = receiver.to_config_mapping(config_list=[supplied], model_info=MODEL_INFO)

    _assert_bits(mapping, {("block0", "Linear"): 4, ("block1", "Linear"): 8})


def test_mapping_uses_supplied_values_when_both_have_globals():
    receiver = _MappingConfig(bits=4)
    supplied = _MappingConfig(bits=8)

    mapping = receiver.to_config_mapping(config_list=[supplied], model_info=MODEL_INFO)

    _assert_bits(mapping, {("block0", "Linear"): 8, ("block1", "Linear"): 8})


def test_mapping_default_uses_receivers_global_and_local():
    receiver = _MappingConfig(bits=8)
    receiver.set_local("block0", _MappingConfig(bits=4, white_list=None))

    mapping = receiver.to_config_mapping(model_info=MODEL_INFO)

    _assert_bits(mapping, {("block0", "Linear"): 4, ("block1", "Linear"): 8})


def test_mapping_local_only_control_with_empty_receiver():
    receiver = _MappingConfig(white_list=None)
    supplied = _MappingConfig(white_list=None)
    supplied.set_local("block0", _MappingConfig(bits=8, white_list=None))

    mapping = receiver.to_config_mapping(config_list=[supplied], model_info=MODEL_INFO)

    _assert_bits(mapping, {("block0", "Linear"): 8})


def test_mapping_explicit_empty_list_does_not_apply_receiver():
    receiver = _MappingConfig(bits=8)

    mapping = receiver.to_config_mapping(config_list=[], model_info=MODEL_INFO)

    assert not mapping
