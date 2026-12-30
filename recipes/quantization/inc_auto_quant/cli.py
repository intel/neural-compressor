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
"""Command-line entry point (`inc-quant`) for outer-agent and human invocation."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from inc_auto_quant.advisor import AdvisorError, load_advisor_profile
from inc_auto_quant.engine import (
    EXIT_ERROR,
    EXIT_OK,
    AutoQuantConfig,
    AutoQuantWorkflow,
    WorkflowError,
)
from inc_auto_quant.gc import RETENTION_POLICIES
from inc_auto_quant.inspection import (
    InspectionError,
    audit_autoround_export,
    inspect_autoround_model,
    inspect_model_details,
)
from inc_auto_quant.qda import QdaError
from inc_auto_quant.sweep import SweepError


def _emit(payload: dict[str, Any], output_path: Path | None = None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


MappingOrDict = dict[str, Any]

#: ``inc-quant audit`` exit status when the export has structural problems.
EXIT_AUDIT_FAILED = 1


def _version() -> str:
    from inc_auto_quant import __version__

    return __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inc-quant",
        description="Deterministic AutoRound quantization workflow CLI for Neural Compressor.",
    )
    parser.add_argument("--version", action="version", version=f"inc-quant {_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect model metadata/safetensors headers without loading weights.")
    p_inspect.add_argument("--model", required=True, help="Local model directory or HuggingFace repo ID.")
    p_inspect.add_argument("--revision", default="main", help="Model revision (default: main).")
    p_inspect.add_argument(
        "--details",
        action="store_true",
        help="Include rich module templates, alignment risks, and TP/thinking hints.",
    )
    p_inspect.add_argument("--output", type=Path, default=None, help="Optional JSON output file path.")

    p_audit = sub.add_parser(
        "audit",
        help="Check an exported checkpoint (index, shards, quantized layers, scales) without loading it.",
    )
    p_audit.add_argument("--checkpoint", type=Path, required=True, help="Exported checkpoint directory.")
    p_audit.add_argument("--output", type=Path, default=None, help="Optional JSON output file path.")

    p_plan = sub.add_parser("plan", help="Validate AutoQuantConfig and freeze workflow_plan.json.")
    p_plan.add_argument("--spec", type=Path, required=True, help="Path to declarative AutoQuantConfig JSON file.")
    p_plan.add_argument(
        "--advisor-profile",
        type=Path,
        default=None,
        help="Optional AdvisorProfile JSON file for inner-agent structured advisors.",
    )
    p_plan.add_argument("--output", type=Path, default=None, help="Optional JSON summary output file path.")

    p_run = sub.add_parser("run", help="Execute quantization sweep workflow (exit 20 if pending approval).")
    run_group = p_run.add_mutually_exclusive_group(required=True)
    run_group.add_argument("--spec", type=Path, help="Path to declarative AutoQuantConfig JSON file.")
    run_group.add_argument("--workdir", type=Path, help="Existing planned workflow directory.")
    p_run.add_argument(
        "--advisor-profile",
        type=Path,
        default=None,
        help="Optional AdvisorProfile JSON file for inner-agent structured advisors.",
    )

    p_resume = sub.add_parser("resume", help="Resume a paused or interrupted workflow.")
    p_resume.add_argument(
        "--workdir", type=Path, required=True, help="Workflow directory containing workflow_plan.json."
    )
    p_resume.add_argument(
        "--advisor-profile",
        type=Path,
        default=None,
        help="Optional AdvisorProfile JSON file for inner-agent structured advisors.",
    )
    decision = p_resume.add_mutually_exclusive_group()
    decision.add_argument("--approve", default=None, help="Approve a pending approval_id and resume.")
    decision.add_argument("--reject", default=None, help="Reject a pending approval_id and mark blocked.")

    p_status = sub.add_parser("status", help="Inspect workflow status, candidate states, and GC receipts.")
    p_status.add_argument("--workdir", type=Path, required=True, help="Workflow directory.")

    p_gc = sub.add_parser("gc", help="Apply checkpoint weight retention garbage collection to a workdir.")
    p_gc.add_argument("--workdir", type=Path, required=True, help="Workflow directory.")
    p_gc.add_argument(
        "--policy",
        choices=RETENTION_POLICIES,
        default="best_only",
        help="Checkpoint retention policy (default: best_only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            inspection = inspect_autoround_model(args.model, revision=args.revision)
            out_payload = inspection.to_dict()
            if args.details:
                details = inspect_model_details(args.model, revision=args.revision)
                out_payload["details"] = {k: v for k, v in details.items() if k != "tensor_names"}
            _emit(out_payload, args.output)
            return EXIT_OK

        if args.command == "audit":
            report = audit_autoround_export(args.checkpoint)
            _emit(report.to_dict(), args.output)
            return EXIT_AUDIT_FAILED if report.status == "failed" else EXIT_OK

        if args.command == "plan":
            spec = AutoQuantConfig.load(args.spec)
            profile = load_advisor_profile(args.advisor_profile)
            engine = AutoQuantWorkflow(spec.workdir, advisor_profile=profile)
            wf_plan = engine.plan(spec)
            summary = {
                "status": "planned",
                "plan_id": wf_plan.plan_id,
                "execution_id": wf_plan.execution_id,
                "workdir": str(engine.workdir),
                "candidate_count": len(wf_plan.sweep_plan.candidates),
                "candidates": [cand.candidate_id for cand in wf_plan.sweep_plan.candidates],
                "preflight_status": wf_plan.preflight.status,
                "qda_bypassed_reason": wf_plan.qda_bypassed_reason,
                "required_approvals": [item.to_dict() for item in wf_plan.required_approvals],
            }
            _emit(summary, args.output)
            return EXIT_OK

        if args.command == "run":
            profile = load_advisor_profile(args.advisor_profile)
            if args.spec is not None:
                spec = AutoQuantConfig.load(args.spec)
                engine = AutoQuantWorkflow(spec.workdir, advisor_profile=profile)
                report = engine.run(spec)
            else:
                engine = AutoQuantWorkflow(args.workdir, advisor_profile=profile)
                report = engine.run()
            _emit(report.to_dict())
            return report.exit_code

        if args.command == "resume":
            profile = load_advisor_profile(args.advisor_profile)
            engine = AutoQuantWorkflow(args.workdir, advisor_profile=profile)
            report = engine.resume(approve=args.approve, reject=args.reject)
            _emit(report.to_dict())
            return report.exit_code

        if args.command == "status":
            engine = AutoQuantWorkflow(args.workdir)
            _emit(engine.status())
            return EXIT_OK

        if args.command == "gc":
            engine = AutoQuantWorkflow(args.workdir)
            _emit(engine.gc(policy=args.policy))
            return EXIT_OK

        return EXIT_ERROR
    except (WorkflowError, SweepError, InspectionError, QdaError, AdvisorError, ValueError, KeyError, OSError) as exc:
        sys.stderr.write(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
