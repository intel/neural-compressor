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
"""End-to-end declarative AutoQuantWorkflow template."""

from inc_auto_quant import (
    EXIT_PENDING_APPROVAL,
    AutoQuantConfig,
    AutoQuantWorkflow,
    BenchmarkEvalConfig,
    ServingSpec,
    SweepBudget,
    WorkflowPermissions,
)


def main() -> int:
    spec = AutoQuantConfig(
        model="REPLACE_WITH_MODEL_OR_PATH",
        workdir="runs/quant-001",
        schemes=("MXFP8", "MXFP4"),
        ignore_layers=("mlp.gate", "lm_head", "embed_tokens", "visual"),
        export_format="llm_compressor",
        benchmark=BenchmarkEvalConfig(
            driver="lm_eval",
            tasks=("piqa", "hellaswag", "mmlu", "gsm8k"),
            backend="vllm",
            runtime="vllm",
            max_model_len=8192,
            gpu_memory_utilization=0.85,
        ),
        tolerable_loss=0.02,
        selection="accuracy",
        budget=SweepBudget(max_trials=6, max_hours=4.0, no_gain_patience=2),
        checkpoint_retention="best_only",
        stop_on_first_pass=True,
        candidate_order="scheme",
        serving=ServingSpec(max_model_len=8192, gpu_memory_utilization=0.85),
        permissions=WorkflowPermissions(approval_policy="gated"),
    )

    engine = AutoQuantWorkflow(spec.workdir)
    report = engine.run(spec)
    if report.exit_code == EXIT_PENDING_APPROVAL:
        print(f"Approval required: {report.pending_approval_path}")
        return report.exit_code
    print(f"Status={report.status} Best={report.best_candidate} Reclaimed={report.reclaimed_bytes}B")
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
