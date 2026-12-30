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

from pathlib import Path

import pytest
from inc_auto_quant import BenchmarkEvalConfig, make_benchmark_eval_fn
from inc_auto_quant.benchmark_evaluator import (
    BenchmarkError,
    EvalscopeScriptEvaluator,
    LmEvalScriptEvaluator,
    ScriptRunner,
)


def write_script(path, body):
    path.write_text("#!/bin/bash\nset -e\n" + body)
    return path


def lm_eval_payload(score=0.8):
    return {
        "results": {
            "piqa": {"acc,none": score},
            "hellaswag": {"acc,none": score - 0.1},
        },
        "configs": {
            "piqa": {
                "metric_list": [{"metric": "acc"}],
                "dataset_path": "piqa",
                "test_split": "validation",
                "num_fewshot": 0,
            },
            "hellaswag": {
                "metric_list": [{"metric": "acc"}],
                "dataset_path": "hellaswag",
                "test_split": "validation",
                "num_fewshot": 0,
            },
        },
        "n-samples": {"piqa": {"effective": 100}, "hellaswag": {"effective": 200}},
    }


def test_lm_eval_script_is_isolated_and_normalized(tmp_path):
    import json

    script = write_script(
        tmp_path / "lm_eval.sh",
        """
mkdir -p results
cat > results/results_fake.json <<'JSON'
%s
JSON
pwd > cwd.txt
printf '%%s\\n' "$SERVER_PORT" > port.txt
""" % json.dumps(lm_eval_payload()),
    )
    config = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa", "hellaswag"), script_path=script)
    output = tmp_path / "eval"
    result = LmEvalScriptEvaluator(config).evaluate("org/model", output_dir=output, eval_args={})
    assert result.score == pytest.approx(0.75)
    assert result.metrics["piqa"]["num_samples"] == 100
    assert result.metrics["piqa"]["metric"] == "acc,none"
    assert len(result.details["script_sha256"]) == 64
    assert len(result.details["evaluation_identity_sha256"]) == 64
    assert (output / "run-1" / "cwd.txt").read_text().strip() == str(output / "run-1")
    assert (output / "run-1" / "port.txt").read_text().strip().isdigit()


def test_evaluation_id_is_stable_across_evaluators(tmp_path):
    import json

    script = write_script(
        tmp_path / "lm_eval.sh",
        "cat > results.json <<'JSON'\n%s\nJSON\n" % json.dumps(lm_eval_payload()),
    )
    config = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa",), script_path=script)
    first = LmEvalScriptEvaluator(config)
    second = LmEvalScriptEvaluator(config)
    assert first.evaluation_id == second.evaluation_id
    assert (
        first.evaluation_id
        != LmEvalScriptEvaluator(
            BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa", "hellaswag"), script_path=script)
        ).evaluation_id
    )


def test_lm_eval_num_runs_are_aggregated(tmp_path):
    import json

    script = write_script(
        tmp_path / "lm_eval.sh",
        "mkdir -p results\ncat > results/results_fake.json <<'JSON'\n%s\nJSON\n" % json.dumps(lm_eval_payload()),
    )
    config = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa", "hellaswag"), num_runs=2, script_path=script)
    result = LmEvalScriptEvaluator(config).evaluate("org/model", output_dir=tmp_path / "eval", eval_args={})
    assert result.score == pytest.approx(0.75)
    assert len(result.details["raw_result_sha256s"]) == 2
    assert (tmp_path / "eval" / "run-2").is_dir()


def test_lm_eval_group_results_use_requested_top_level_tasks(tmp_path):
    import json

    group_result = {
        "name": "mmlu",
        "alias": "mmlu",
        "sample_len": 100,
        "acc,none": 0.65,
        "acc_stderr,none": 0.01,
        "sample_count": {"acc,none": 100},
    }
    payload = {
        "results": {
            "piqa": {"name": "piqa", "sample_len": 2, "acc,none": 0.7, "acc_stderr,none": 0.1},
            "mmlu_abstract_algebra": {
                "name": "mmlu_abstract_algebra",
                "sample_len": 100,
                "acc,none": 0.6,
                "acc_stderr,none": 0.01,
            },
            "mmlu": group_result,
        },
        "groups": {"mmlu": group_result},
        "group_subtasks": {"mmlu": ["mmlu_abstract_algebra"]},
        "configs": {
            "piqa": {"metric_list": [{"metric": "acc"}], "dataset_path": "piqa"},
            "mmlu_abstract_algebra": {
                "metric_list": [{"metric": "acc"}],
                "dataset_path": "mmlu_abstract_algebra",
            },
        },
        "n-samples": {
            "piqa": {"effective": 2},
            "mmlu_abstract_algebra": {"effective": 100},
        },
    }
    script = write_script(
        tmp_path / "lm_eval.sh",
        "mkdir -p results\ncat > results/results_fake.json <<'JSON'\n%s\nJSON\n" % json.dumps(payload),
    )
    config = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa", "mmlu"), script_path=script)
    result = LmEvalScriptEvaluator(config).evaluate("org/model", output_dir=tmp_path / "eval", eval_args={})
    assert set(result.metrics) == {"piqa", "mmlu"}
    assert result.metrics["mmlu"]["metric"] == "acc,none"
    assert result.metrics["mmlu"]["score"] == pytest.approx(0.65)
    assert result.metrics["mmlu"]["num_samples"] == 100
    assert result.score == pytest.approx(0.675)


def test_lm_eval_missing_or_invalid_results_are_rejected(tmp_path):
    empty = write_script(tmp_path / "empty.sh", "exit 0\n")
    config = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa",), script_path=empty)
    with pytest.raises(BenchmarkError, match="no results"):
        LmEvalScriptEvaluator(config).evaluate("org/model", output_dir=tmp_path / "eval", eval_args={})

    bad = write_script(
        tmp_path / "bad.sh",
        "mkdir -p results\ncat > results/results_fake.json <<'JSON'\n"
        '{"results":{"piqa":{"acc,none":NaN}},"configs":{},"n-samples":{"piqa":{"effective":1}}}\n'
        "JSON\n",
    )
    config = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa",), script_path=bad)
    with pytest.raises(BenchmarkError, match="not finite"):
        LmEvalScriptEvaluator(config).evaluate("org/model", output_dir=tmp_path / "eval2", eval_args={})


def test_script_failure_is_reported(tmp_path):
    script = write_script(tmp_path / "fail.sh", "echo boom >&2\nexit 2\n")
    config = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa",), script_path=script)
    with pytest.raises(BenchmarkError, match="rc=2"):
        LmEvalScriptEvaluator(config).evaluate("org/model", output_dir=tmp_path / "eval", eval_args={})


def test_evalscope_script_uses_summary_and_normalizes_percent(tmp_path):
    script = write_script(
        tmp_path / "evalscope.sh",
        """
mkdir -p piqa/run1/reports
cat > piqa/run1/reports/piqa.json <<'JSON'
{"metrics":[{"name":"acc","score":0.81,"num":100}],"dataset":{"name":"piqa"},"config":{"split":"validation"}}
JSON
""",
    )
    config = BenchmarkEvalConfig(driver="evalscope_script", tasks=("piqa",), script_path=script)
    result = EvalscopeScriptEvaluator(config).evaluate("org/model", output_dir=tmp_path / "eval", eval_args={})
    assert result.score == pytest.approx(0.81)
    assert result.metrics["piqa"]["num_samples"] == 100
    assert len(result.details["raw_result_sha256"]) == 64


def test_evalscope_script_resolves_nested_model_tp_timestamp_output(tmp_path):
    script = write_script(
        tmp_path / "real_layout_evalscope.sh",
        """
mkdir -p qwen4-tp2-evalscope/outputs_20260417_120000/aime25/run1/reports
cat > qwen4-tp2-evalscope/outputs_20260417_120000/aime25/run1/reports/aime25.json <<'JSON'
{"metrics":[{"name":"mean_acc","score":0.765,"num":30}],"dataset":{"name":"aime25"},"config":{"split":"test"}}
JSON
""",
    )
    config = BenchmarkEvalConfig(
        driver="evalscope_script",
        tasks=("aime25",),
        model_family="qwen4",
        script_path=script,
    )
    result = EvalscopeScriptEvaluator(config).evaluate("org/qwen4", output_dir=tmp_path / "eval", eval_args={})
    assert result.score == pytest.approx(0.765)
    assert result.details["model_family"] == "qwen4"


def test_direct_lm_eval_and_port_collision_retry(tmp_path):
    import json
    import sys

    from inc_auto_quant.benchmark_evaluator import DirectLmEvalEvaluator

    fake_pkg = tmp_path / "fake_site" / "lm_eval"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("")
    (fake_pkg / "__main__.py").write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--output_path') + 1])\n"
        "(out / 'argv.json').write_text(json.dumps(args))\n"
        "(out / 'results_direct.json').write_text(json.dumps(%r))\n" % (lm_eval_payload(),)
    )
    config = BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa", "hellaswag"), model_family="qwen3")
    evaluator = DirectLmEvalEvaluator(config)
    result = evaluator.evaluate(
        "org/model",
        output_dir=tmp_path / "direct_eval",
        eval_args={
            "python_executable": sys.executable,
            "env": {"PYTHONPATH": str(tmp_path / "fake_site")},
            "serve_args": {"enforce_eager": True, "hf_overrides": {"rope_type": "yarn", "factor": 4.0}},
        },
    )
    assert result.score == pytest.approx(0.75)
    recorded_argv = json.loads((tmp_path / "direct_eval" / "run-1" / "argv.json").read_text())
    model_args = json.loads(recorded_argv[recorded_argv.index("--model_args") + 1])
    assert model_args["hf_overrides"] == {"factor": 4.0, "rope_type": "yarn"}
    assert model_args["enforce_eager"] is True

    state_file = tmp_path / "port_attempt.txt"
    flaky_port_script = write_script(
        tmp_path / "port_race.sh",
        f"""
if [ ! -f "{state_file}" ]; then
  echo "$SERVER_PORT" > "{state_file}"
  echo "[ERROR] SERVER_PORT $SERVER_PORT is already in use." >&2
  exit 1
fi
cat > results_ok.json <<'JSON'
{json.dumps(lm_eval_payload())}
JSON
""",
    )
    retry_cfg = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa", "hellaswag"), script_path=flaky_port_script)
    retried = LmEvalScriptEvaluator(retry_cfg).evaluate("org/model", output_dir=tmp_path / "retry_eval", eval_args={})
    assert retried.score == pytest.approx(0.75)


def test_evalscope_missing_report_is_rejected(tmp_path):
    script = write_script(tmp_path / "evalscope.sh", "exit 0\n")
    config = BenchmarkEvalConfig(driver="evalscope_script", tasks=("piqa",), script_path=script)
    with pytest.raises(BenchmarkError, match="invalid evalscope"):
        EvalscopeScriptEvaluator(config).evaluate("org/model", output_dir=tmp_path / "eval", eval_args={})


def test_make_benchmark_eval_fn_exposes_identity_and_rejects_advisor(tmp_path):
    import json

    script = write_script(
        tmp_path / "lm_eval.sh",
        "mkdir -p results\ncat > results/results_fake.json <<'JSON'\n%s\nJSON\n" % json.dumps(lm_eval_payload()),
    )
    config = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa", "hellaswag"), script_path=script)
    eval_fn = make_benchmark_eval_fn(config)
    result = eval_fn("org/model", output_dir=tmp_path / "eval", eval_args={})
    assert result.score == pytest.approx(0.75)
    assert len(eval_fn.evaluation_id) == 64
    with pytest.raises(BenchmarkError, match="EvaluationAdviceRequest"):
        make_benchmark_eval_fn(config, advisor=object())


def test_config_serialization_matches_schema_shape():
    config = BenchmarkEvalConfig(driver="lm_eval_script", tasks=("piqa",))
    data = config.to_dict()
    assert set(data) == {
        "driver",
        "tasks",
        "backend",
        "runtime",
        "batch_size",
        "num_runs",
        "temperature",
        "top_p",
        "max_tokens",
        "max_model_len",
        "gpu_memory_utilization",
        "generation_config",
        "model_family",
    }


def test_direct_lm_eval_passes_fewshot_chat_template_flags(tmp_path):
    import json
    import sys

    from inc_auto_quant.benchmark_evaluator import DirectLmEvalEvaluator

    fake_pkg = tmp_path / "fake_site" / "lm_eval"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("")
    (fake_pkg / "__main__.py").write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--output_path') + 1])\n"
        "(out / 'argv.json').write_text(json.dumps(args))\n"
        "(out / 'results_direct.json').write_text(json.dumps(%r))\n" % (lm_eval_payload(),)
    )
    config = BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa",))
    evaluator = DirectLmEvalEvaluator(config)
    evaluator.evaluate(
        "org/model",
        output_dir=tmp_path / "direct_fewshot",
        eval_args={
            "python_executable": sys.executable,
            "env": {"PYTHONPATH": str(tmp_path / "fake_site")},
            "apply_chat_template": True,
            "fewshot_as_multiturn": True,
            "num_fewshot": 5,
        },
    )
    argv = json.loads((tmp_path / "direct_fewshot" / "run-1" / "argv.json").read_text())
    assert "--apply_chat_template" in argv
    assert "--fewshot_as_multiturn" in argv
    assert argv[argv.index("--num_fewshot") + 1] == "5"


def test_direct_lm_eval_recovers_post_results_shutdown_crash(tmp_path):
    import json
    import sys

    from inc_auto_quant.benchmark_evaluator import DirectLmEvalEvaluator

    fake_pkg = tmp_path / "fake_site" / "lm_eval"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("")
    (fake_pkg / "__main__.py").write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--output_path') + 1])\n"
        "(out / 'results_direct.json').write_text(json.dumps(%r))\n"
        "print('Saving results aggregated', flush=True)\n"
        "print('Fatal Python error: PyEval_SaveThread: the function must be called with the GIL held', flush=True)\n"
        "sys.exit(1)\n" % (lm_eval_payload(),)
    )
    config = BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa", "hellaswag"), num_runs=2)
    result = DirectLmEvalEvaluator(config).evaluate(
        "org/model",
        output_dir=tmp_path / "direct_recover",
        eval_args={"python_executable": sys.executable, "env": {"PYTHONPATH": str(tmp_path / "fake_site")}},
    )
    assert result.score == pytest.approx(0.75)
    assert len(result.details["recovered_shutdown_errors"]) == 2
    assert len(result.details["raw_result_sha256s"]) == 2
    assert (tmp_path / "direct_recover" / "run-1" / "driver.log").is_file()


def test_direct_lm_eval_rejects_shutdown_crash_with_incomplete_results(tmp_path):
    import json
    import sys

    from inc_auto_quant.benchmark_evaluator import DirectLmEvalEvaluator

    payload = lm_eval_payload()
    payload["results"].pop("hellaswag")
    payload["configs"].pop("hellaswag")
    payload["n-samples"].pop("hellaswag")
    fake_pkg = tmp_path / "fake_site" / "lm_eval"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("")
    (fake_pkg / "__main__.py").write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--output_path') + 1])\n"
        "(out / 'results_direct.json').write_text(json.dumps(%r))\n"
        "print('Saving results aggregated', flush=True)\n"
        "print('terminate called without an active exception', flush=True)\n"
        "sys.exit(1)\n" % (payload,)
    )
    config = BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa", "hellaswag"))
    with pytest.raises(BenchmarkError, match="rc=1"):
        DirectLmEvalEvaluator(config).evaluate(
            "org/model",
            output_dir=tmp_path / "direct_incomplete",
            eval_args={"python_executable": sys.executable, "env": {"PYTHONPATH": str(tmp_path / "fake_site")}},
        )


def test_direct_lm_eval_rejects_non_shutdown_failure_with_results(tmp_path):
    import json
    import sys

    from inc_auto_quant.benchmark_evaluator import DirectLmEvalEvaluator

    fake_pkg = tmp_path / "fake_site" / "lm_eval"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("")
    (fake_pkg / "__main__.py").write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--output_path') + 1])\n"
        "(out / 'results_direct.json').write_text(json.dumps(%r))\n"
        "print('some other failure', flush=True)\n"
        "sys.exit(1)\n" % (lm_eval_payload(),)
    )
    config = BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa", "hellaswag"))
    with pytest.raises(BenchmarkError, match="rc=1"):
        DirectLmEvalEvaluator(config).evaluate(
            "org/model",
            output_dir=tmp_path / "direct_other_failure",
            eval_args={"python_executable": sys.executable, "env": {"PYTHONPATH": str(tmp_path / "fake_site")}},
        )


def test_lm_eval_post_results_shutdown_crash_markers():
    from inc_auto_quant.benchmark_evaluator import _lm_eval_post_results_shutdown_crash

    assert _lm_eval_post_results_shutdown_crash("Saving results aggregated\nFatal Python error: boom")
    assert _lm_eval_post_results_shutdown_crash(
        "Saving results aggregated\nterminate called without an active exception"
    )
    assert not _lm_eval_post_results_shutdown_crash("Fatal Python error: boom")
    assert not _lm_eval_post_results_shutdown_crash("Saving results aggregated\nnormal exit")


def test_direct_lm_eval_rejects_shutdown_crash_without_results_file(tmp_path):
    import sys

    from inc_auto_quant.benchmark_evaluator import DirectLmEvalEvaluator

    fake_pkg = tmp_path / "fake_site" / "lm_eval"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("")
    (fake_pkg / "__main__.py").write_text(
        "import sys\n"
        "print('Saving results aggregated', flush=True)\n"
        "print('Fatal Python error: boom', flush=True)\n"
        "sys.exit(1)\n"
    )
    config = BenchmarkEvalConfig(driver="lm_eval", tasks=("piqa",))
    with pytest.raises(BenchmarkError, match="rc=1"):
        DirectLmEvalEvaluator(config).evaluate(
            "org/model",
            output_dir=tmp_path / "direct_missing_results",
            eval_args={"python_executable": sys.executable, "env": {"PYTHONPATH": str(tmp_path / "fake_site")}},
        )
