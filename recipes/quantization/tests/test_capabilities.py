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

from inc_auto_quant.capabilities import DeclaredCapabilityProbe


def test_declared_probe_accepts_known_schemes_recipes_and_pipelines():
    probe = DeclaredCapabilityProbe()
    assert probe.scheme("MXFP4").supported
    assert probe.recipe("rtn").supported
    decision, facts = probe.pipeline(("hadamard", "awq", "rtn"))
    assert decision.supported
    assert facts.quantizers == ("rtn",)
    assert facts.preprocessors == ("awq",)
    assert facts.rotations == ("hadamard",)
    assert facts.needs_calibration


def test_declared_probe_rejects_unknown_and_multi_quantizer_pipelines():
    probe = DeclaredCapabilityProbe()
    assert not probe.scheme("unknown").supported
    assert not probe.recipe("unknown").supported
    decision, facts = probe.pipeline(("rtn", "opt-rtn"))
    assert not decision.supported
    assert facts is None
    decision, facts = probe.pipeline(("made-up",))
    assert not decision.supported


def test_declared_probe_model_free_requires_plain_rtn():
    probe = DeclaredCapabilityProbe()
    _, facts = probe.pipeline(("rtn",))
    assert probe.model_free("W4A16", facts).supported
    _, facts = probe.pipeline(("awq", "rtn"))
    assert not probe.model_free("W4A16", facts).supported
    _, facts = probe.pipeline(("opt-rtn",))
    assert not probe.model_free("W4A16", facts).supported
    _, facts = probe.pipeline(("rtn",))
    assert not probe.model_free("FP8_BLOCK", facts).supported


def test_declared_probe_can_simulate_missing_capabilities():
    probe = DeclaredCapabilityProbe(schemes=("W4A16",), algorithms=("rtn",), quantizers=("rtn",))
    assert probe.scheme("W4A16").supported
    assert not probe.scheme("MXFP4").supported
    decision, _ = probe.pipeline(("awq", "rtn"))
    assert not decision.supported
