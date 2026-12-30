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

import json
from pathlib import Path

from inc_auto_quant import QdaReferenceConfig
from inc_auto_quant.qda_cli import CliQdaScorer


def executable(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


def test_cli_adapter_counts_text_sequences(tmp_path):
    qda = executable(
        tmp_path / "qda-kl-text",
        """#!/usr/bin/env python3
import json, sys
from pathlib import Path
args = sys.argv[1:]
if args[0] != "ref":
    raise SystemExit(2)
out = Path(args[args.index("--out") + 1])
out.mkdir(parents=True)
manifest = {
    "format": "qda-kl-reference/1",
    "content_sha256": "4" * 64,
    "k": 128,
    "vocab": 10,
    "model": {"path": args[args.index("--model") + 1], "engine": "vllm 0.34.0"},
    "build": {
        "prompts_sha256": "5" * 64,
        "answers": 1,
        "seed": 17,
        "max_tokens": 8,
        "tp": 1,
        "versions": {"qda-kl": "0.1.0", "vllm": "0.34.0"},
        "chat_template_kwargs": {},
    },
    "sequences": [{"id": "t", "domain": "reasoning", "kind": "text", "tok_off": 0, "n_tokens": 8, "start": 1, "row_off": 0}],
    "positions": 7,
    "files": {},
}
(out / "manifest.json").write_text(json.dumps(manifest))
""",
    )
    python = executable(
        tmp_path / "qda-python-text",
        "#!/bin/sh\nprintf '%s\\n' '" + "6" * 64 + "'\n",
    )
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"id":"t","domain":"reasoning","text":"hello"}\n')
    source = tmp_path / "source"
    source.mkdir()
    scorer = CliQdaScorer(qda, python_executable=python, timeout_s=30)
    reference = scorer.prepare_reference(
        str(source),
        config=QdaReferenceConfig(prompts=prompts, max_tokens=8),
        output_dir=tmp_path / "reference-text",
    )
    assert reference.domains == ("reasoning",)
    assert reference.domain_tokens == {"reasoning": 7}


def test_cli_adapter_builds_reference_and_scores(tmp_path):
    qda = executable(
        tmp_path / "qda-kl",
        """#!/usr/bin/env python3
import json, sys
from pathlib import Path
args = sys.argv[1:]
if args[0] == "ref":
    out = Path(args[args.index("--out") + 1])
    out.mkdir(parents=True)
    manifest = {
        "format": "qda-kl-reference/1",
        "content_sha256": "2" * 64,
        "k": 128,
        "vocab": 10,
        "model": {"path": args[args.index("--model") + 1], "engine": "vllm 0.33.0"},
        "build": {
            "prompts_sha256": "1" * 64,
            "answers": 1,
            "seed": 17,
            "max_tokens": 64,
            "tp": 1,
            "versions": {"qda-kl": "0.1.0", "vllm": "0.33.0"},
            "chat_template_kwargs": {},
        },
        "sequences": [{"id": "p#0", "domain": "general", "kind": "answer", "tok_off": 0, "n_tokens": 4, "start": 1, "row_off": 0}],
        "positions": 3,
        "files": {},
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
elif args[0] == "score":
    cfg = json.loads(Path(args[1]).read_text())
    out = Path(cfg["out"])
    ref = json.loads((Path(cfg["reference"]) / "manifest.json").read_text())
    out.mkdir(parents=True)
    score = {
        "kl": 0.1,
        "domains": {"general": 0.1},
        "tokens": 10,
        "flip_rate": 0.0,
        "kernels": {"dense": ["fake"]},
        "reference": {"content_sha256": ref["content_sha256"]},
        "tokenizer_sha256": "3" * 64,
        "wall_s": 0.5,
    }
    (out / "score.json").write_text(json.dumps(score))
else:
    raise SystemExit(2)
""",
    )
    python = executable(
        tmp_path / "qda-python",
        "#!/bin/sh\nprintf '%s\\n' '" + "3" * 64 + "'\n",
    )
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"id":"p","domain":"general","prompt":"hello"}\n')
    source = tmp_path / "source"
    source.mkdir()
    config = QdaReferenceConfig(prompts=prompts, max_tokens=64)
    scorer = CliQdaScorer(qda, python_executable=python, timeout_s=30)
    reference = scorer.prepare_reference(str(source), config=config, output_dir=tmp_path / "reference")
    assert reference.status == "available"
    assert reference.content_sha256 == "2" * 64
    assert reference.tokenizer_sha256 == "3" * 64
    assert reference.domains == ("general",)
    result = scorer.score(str(tmp_path / "checkpoint"), reference=reference, output_dir=tmp_path / "score")
    assert result.status == "measured"
    assert result.kl_nats == 0.1
    assert result.domains_kl_nats == {"general": 0.1}
    assert result.reference_content_sha256 == reference.content_sha256
