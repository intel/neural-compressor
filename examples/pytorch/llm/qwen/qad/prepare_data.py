# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tokenize a HF dataset into a Megatron IndexedDataset (.bin/.idx).

Aligned with ModelOpt ``megatron_preprocess_data`` and Megatron-Core ``IndexedDatasetBuilder``
while remaining dependency-free (only ``transformers``, ``datasets``, and ``numpy``):

    python prepare_data.py --model /mnt/disk1/models/Qwen3.8-27B \
        --dataset nvidia/Nemotron-Cascade-2-SFT-Data --subset chat --split train \
        --field messages --max-samples 150000 --workers 32 \
        --out /mnt/disk1/lkk/qad/data/inc_tokenized_cascade2_full/train

Then train with ``--data <out_prefix>`` (compatible with both INC ``PackedDataset`` and
Megatron-Core ``IndexedDataset``).
"""

import argparse
import itertools
import json
import multiprocessing
from pathlib import Path
import struct
from typing import Any

import numpy as np
from transformers import AutoTokenizer

MAGIC = b"MMIDIDX\x00\x00"
REASONING_CONTENT_MODES = ("strip", "inline", "native")

_WORKER_TOKENIZER = None
_WORKER_FIELD = "messages"
_WORKER_MAX_SEQ_LENGTH: int | None = 262144
_WORKER_MAX_DOC_CHARS: int | None = 262144 * 8
_WORKER_REASONING_CONTENT = "strip"
_WORKER_APPEND_EOD = False
_WORKER_STRIP_NEWLINES = False


def _fix_tool_call_arguments(args: Any) -> dict:
    """Ensure ``tool_call.arguments`` is a dict for Jinja2 ``|items`` compatibility."""
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def prepare_messages_for_chat_template(
    messages: list[dict],
    *,
    reasoning_content: str = "strip",
    normalize_tool_calls: bool = True,
) -> list[dict]:
    """Prepare OpenAI-style messages before ``apply_chat_template`` (aligned with ModelOpt)."""
    if reasoning_content not in REASONING_CONTENT_MODES:
        raise ValueError(
            f"reasoning_content must be one of {REASONING_CONTENT_MODES!r}, got {reasoning_content!r}."
        )
    if reasoning_content == "native" and not normalize_tool_calls:
        return messages

    processed: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            processed.append(msg)
            continue
        has_tool_calls = "tool_calls" in msg and isinstance(msg.get("tool_calls"), list)
        needs_copy = (reasoning_content != "native" and "reasoning_content" in msg) or (
            normalize_tool_calls and has_tool_calls
        )
        if not needs_copy:
            processed.append(msg)
            continue
        msg = dict(msg)
        if reasoning_content != "native":
            rc = msg.pop("reasoning_content", None)
            if reasoning_content == "inline" and rc:
                msg["content"] = f"<think>\n{rc}\n</think>\n{msg.get('content', '')}"
        if normalize_tool_calls and has_tool_calls:
            fixed_tool_calls = []
            for tc in msg["tool_calls"]:
                if not isinstance(tc, dict):
                    fixed_tool_calls.append(tc)
                    continue
                tc = dict(tc)
                if "arguments" in tc and not isinstance(tc["arguments"], dict):
                    tc["arguments"] = _fix_tool_call_arguments(tc["arguments"])
                if isinstance(tc.get("function"), dict):
                    fn = dict(tc["function"])
                    if "arguments" in fn and not isinstance(fn["arguments"], dict):
                        fn["arguments"] = _fix_tool_call_arguments(fn["arguments"])
                    tc["function"] = fn
                fixed_tool_calls.append(tc)
            msg["tool_calls"] = fixed_tool_calls
        processed.append(msg)
    return processed


def build_text(
    tokenizer,
    value: Any,
    *,
    tools: Any = None,
    reasoning_content: str = "strip",
    strip_newlines: bool = False,
) -> tuple[str, bool]:
    """Convert a field value into text and return ``(text, add_special_tokens)``."""
    if isinstance(value, list):
        if value and isinstance(value[0], dict) and "role" not in value[0] and "from" in value[0]:
            role_map = {"human": "user", "gpt": "assistant", "system": "system"}
            value = [
                {"role": role_map.get(m["from"], m["from"]), "content": m["value"]}
                for m in value
            ]
        kwargs = {}
        if tools:
            kwargs["tools"] = tools
        processed = prepare_messages_for_chat_template(
            value,
            reasoning_content=reasoning_content,
            normalize_tool_calls=(reasoning_content != "native"),
        )
        text = tokenizer.apply_chat_template(processed, tokenize=False, **kwargs)
        return text, False

    if isinstance(value, str):
        text = value.replace("\n", " ") if strip_newlines else value
    else:
        text = json.dumps(value, ensure_ascii=False)
    return text, True


def _init_worker(
    model_path: str,
    field: str,
    max_seq_length: int | None,
    reasoning_content: str,
    append_eod: bool,
    strip_newlines: bool,
) -> None:
    global _WORKER_TOKENIZER, _WORKER_FIELD, _WORKER_MAX_SEQ_LENGTH, _WORKER_MAX_DOC_CHARS
    global _WORKER_REASONING_CONTENT, _WORKER_APPEND_EOD, _WORKER_STRIP_NEWLINES
    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(model_path)
    _WORKER_TOKENIZER.model_max_length = int(1e30)
    _WORKER_FIELD = field
    _WORKER_MAX_SEQ_LENGTH = max_seq_length if (max_seq_length and max_seq_length > 0) else None
    _WORKER_MAX_DOC_CHARS = (
        _WORKER_MAX_SEQ_LENGTH * 8 if _WORKER_MAX_SEQ_LENGTH is not None else None
    )
    _WORKER_REASONING_CONTENT = reasoning_content
    _WORKER_APPEND_EOD = append_eod
    _WORKER_STRIP_NEWLINES = strip_newlines


def _encode_one(item):
    idx, json_line = item
    try:
        data = json.loads(json_line)
    except json.JSONDecodeError as exc:
        return idx, None, f"JSONDecodeError: {exc}"

    value = data[_WORKER_FIELD]
    tools = data.get("tools") if isinstance(value, list) else None
    try:
        text, add_special_tokens = build_text(
            _WORKER_TOKENIZER,
            value,
            tools=tools,
            reasoning_content=_WORKER_REASONING_CONTENT,
            strip_newlines=_WORKER_STRIP_NEWLINES,
        )
    except Exception as exc:
        return idx, None, str(exc)

    if _WORKER_MAX_DOC_CHARS is not None:
        text = text[:_WORKER_MAX_DOC_CHARS]

    if hasattr(_WORKER_TOKENIZER, "encode"):
        ids = list(_WORKER_TOKENIZER.encode(text, add_special_tokens=add_special_tokens))
    else:
        ids = list(_WORKER_TOKENIZER(text, add_special_tokens=add_special_tokens).input_ids)
    if _WORKER_MAX_SEQ_LENGTH is not None:
        ids = ids[:_WORKER_MAX_SEQ_LENGTH]
    if len(ids) > 0 and _WORKER_APPEND_EOD:
        ids.append(_WORKER_TOKENIZER.eos_token_id)
    return idx, np.asarray(ids, dtype=np.int32), None


def _iter_rows_as_json(ds):
    for i, row in enumerate(ds):
        yield i, json.dumps(dict(row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="tokenizer path")
    parser.add_argument("--dataset", default="nvidia/Nemotron-Cascade-2-SFT-Data")
    parser.add_argument("--subset", default="chat")
    parser.add_argument("--split", default="train")
    parser.add_argument("--field", default="messages")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=2000,
        help="0 = all samples; when >0 and --shuffle is enabled, shuffles before taking N",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=262144,
        help="maximum tokenized document length (0 = unlimited; default 262144 matching ModelOpt)",
    )
    parser.add_argument(
        "--streaming",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stream dataset from HF Hub without Arrow schema cast issues (default: True)",
    )
    parser.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="deterministically shuffle dataset before applying --max-samples (default: True)",
    )
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument(
        "--reasoning-content",
        choices=REASONING_CONTENT_MODES,
        default="strip",
        help="how to handle assistant reasoning_content field (default: strip, matching ModelOpt)",
    )
    parser.add_argument(
        "--append-eod",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="append an extra EOS/EOD token at document end (default: False for chat templates)",
    )
    parser.add_argument(
        "--strip-newlines",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="replace newlines with spaces on plain-text inputs (default: False)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of order-preserving tokenizer workers (default: 1)",
    )
    parser.add_argument("--out", required=True, help="output prefix (writes .bin/.idx)")
    args = parser.parse_args()

    from datasets import load_dataset

    ds = load_dataset(
        path=args.dataset, name=args.subset, split=args.split, streaming=args.streaming
    )
    max_samples = args.max_samples if args.max_samples and args.max_samples > 0 else None
    if max_samples is not None and args.shuffle and hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=args.shuffle_seed)
    if max_samples is not None:
        if hasattr(ds, "take"):
            ds = ds.take(max_samples)
        elif hasattr(ds, "select"):
            ds = ds.select(range(min(max_samples, len(ds))))
        else:
            ds = itertools.islice(ds, max_samples)

    items = _iter_rows_as_json(ds)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bin_path = str(out) + ".bin"

    init_args = (
        args.model,
        args.field,
        args.max_seq_length,
        args.reasoning_content,
        args.append_eod,
        args.strip_newlines,
    )

    lengths: list[int] = []
    doc_indices: list[int] = [0]
    total_tokens = 0
    skipped = 0
    pool = None
    try:
        if args.workers > 1:
            pool = multiprocessing.Pool(
                args.workers,
                initializer=_init_worker,
                initargs=init_args,
            )
            encoded_iter = pool.imap(_encode_one, items, chunksize=32)
        else:
            _init_worker(*init_args)
            encoded_iter = map(_encode_one, items)

        with open(bin_path, "wb") as bin_f:
            for idx, arr, err in encoded_iter:
                if err is not None:
                    skipped += 1
                    print(
                        f"[WARN] Skipping sample {idx} whose chat template failed: {err}",
                        flush=True,
                    )
                    continue
                if arr.size > 0:
                    bin_f.write(arr.tobytes())
                    doc_len = int(arr.size)
                    lengths.append(doc_len)
                    total_tokens += doc_len
                    doc_indices.append(len(lengths))
                if len(lengths) > 0 and len(lengths) % 25000 == 0:
                    print(
                        f"processed {len(lengths)} docs ({total_tokens} tokens, skipped={skipped})",
                        flush=True,
                    )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    pointers = np.zeros(len(lengths), dtype=np.int64)
    if lengths:
        pointers[1:] = np.cumsum(lengths[:-1], dtype=np.int64) * 4
    doc_idx = np.asarray(doc_indices, dtype=np.int64)

    with open(str(out) + ".idx", "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<B", 4))  # int32
        f.write(struct.pack("<Q", len(lengths)))
        f.write(struct.pack("<Q", len(doc_idx)))
        f.write(np.asarray(lengths, dtype=np.int32).tobytes())
        f.write(pointers.tobytes())
        f.write(doc_idx.tobytes())

    bin_bytes = total_tokens * 4
    print(
        f"wrote {out}.bin ({bin_bytes / 1e6:.1f} MB), {len(lengths)} docs, "
        f"{total_tokens} tokens (skipped={skipped})",
        flush=True,
    )


if __name__ == "__main__":
    main()
