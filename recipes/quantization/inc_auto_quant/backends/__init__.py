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

"""Quantization backends. Each backend turns one candidate config into a checkpoint.

``autoround`` (Intel AutoRound) is the only backend; candidate configs use AutoRound
argument names (``data_type``, ``sym``, ``layer_config``) and are converted to and from
``neural_compressor.torch.quantization.AutoRoundConfig`` at this boundary.
"""
