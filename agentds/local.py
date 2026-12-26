"""Stream local tool-use JSONL through the existing normalizers. Never execute a call."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from .normalizers import NormCtx, get_normalizer
from .quality import _json_schema_valid_call, score
from .schema import validate_record


def _object(value):
    return json.loads(value) if isinstance(value, str) else value


def _check_call(call):
    if not isinstance(call, dict):
        return False
    fn = call.get("function", call)
    return (isinstance(fn, dict) and isinstance(fn.get("name"), str)
            and fn["name"].strip() and isinstance(_object(fn.get("arguments", {})), dict))


def _license(row):
    # Whitelist the supplied label. Recompute provenance and quality ourselves.
    try:
        metadata = _object(row["metadata"]) if row.get("metadata") is not None else {}
    except ValueError:
        return None, "invalid_metadata"
    if not isinstance(metadata, dict):
        return None, "invalid_metadata"
    labels = set()
    for label in (row.get("license"), metadata.get("license")):
        if label is None:
            continue
        if not isinstance(label, str):
            return None, "invalid_license"
        if label.strip():
            labels.add(label.strip())
    if len(labels) > 1:
        return None, "conflicting_license"
    return next(iter(labels), None), None


def _normalize(row, subset):
    if not isinstance(row, dict) or ("messages" in row) == ("conversations" in row):
        return None, "expected_messages_or_conversations"
    share = "conversations" in row
    family = "sharegpt" if share else "openai_messages"
    key = "conversations" if share else "messages"
    turns = _object(row[key])
    if not isinstance(turns, list) or not turns:
        return None, "empty_or_invalid_conversation"
    tools = _object(row.get("tools", []))
    if not isinstance(tools, list):
        return None, "expected_tools_list"
    for turn in turns:
        if not isinstance(turn, dict):
            return None, "invalid_turn"
        role = turn.get("from", turn.get("role")) if share else turn.get("role")
        if share and role in ("function_call", "tool_call"):
            calls = _object(turn.get("value", turn.get("content")))
            if not isinstance(calls, list):
                calls = [calls]
            if not calls or not all(_check_call(c) for c in calls):
                return None, "invalid_tool_call"
        elif not share:
            calls = turn.get("tool_calls") or []
            if not isinstance(calls, list):
                return None, "invalid_tool_calls"
            if turn.get("function_call") is not None:
                if calls:
                    return None, "ambiguous_tool_calls"
                calls = [turn["function_call"]]
            if calls and (role != "assistant" or not all(_check_call(c) for c in calls)):
                return None, "invalid_tool_call"
            if turn.get("tool_responses"):
                # Preserve already-canonical responses when re-reading our output.
                responses = turn["tool_responses"]
                if role != "tool" or not isinstance(responses, list) or not all(
                        isinstance(r, dict) and "response" in r for r in responses):
                    return None, "invalid_tool_response"
    norm = get_normalizer(family)
    ctx = NormCtx(family, subset)
    rec = next(norm({**row, key: turns, "tools": tools}, {"tools_col": "tools"}, ctx), None)
    if rec is None or len(rec.messages) != len(turns):
        return None, "invalid_or_dropped_turn"
    if (tools and len(tools) != len(rec.tools)) or len(rec.tools) != len(rec.tool_names):
        return None, "invalid_or_duplicate_tool_name"
    if not share:
        for raw, msg in zip(turns, rec.messages):
            if raw.get("tool_responses"):
                msg["tool_responses"] = raw["tool_responses"]
    reason = validate_record(rec)
    if reason:
        return None, reason.split(":", 1)[0]
    if not any(m["role"] == "user" for m in rec.messages):
        return None, "no_user_turn"
    if not rec.tool_names and any(m.get("tool_calls") for m in rec.messages):
        return None, "no_declared_tools"
    n_calls, n_valid = _json_schema_valid_call(rec)
    if n_calls != n_valid:
        return None, "argument_mismatch"
    license_label, reason = _license(row)
    if reason:
        return None, reason
    if license_label:
        rec.metadata["license"] = license_label
    rec.quality = score(rec)
    # Exact after normalization. Include the full schemas, not only tool names.
    payload = json.dumps([rec.messages, rec.tools], sort_keys=True,
                         ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    rec.id = "local_" + hashlib.sha256(payload.encode()).hexdigest()
    return rec, None


def _nonfinite(_):
    raise ValueError("nonfinite number")


def process(paths, output=None, *, require_calls=False):
    """Validate or export. Publish a complete file only, without replacing any path."""
    counts = Counter()
    seen = {}
    tmp = None
    if output:
        output = Path(output)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"{output} already exists, choose a new output")
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False)
    try:
        for path in map(Path, paths):
            with path.open("rb") as source:
                for line, raw in enumerate(source, 1):
                    counts["read"] += 1
                    try:
                        row = json.loads(raw.decode("utf-8-sig"), parse_constant=_nonfinite)
                        rec, reason = _normalize(row, path.name)
                    except (UnicodeError, json.JSONDecodeError):
                        reason = "invalid_json"
                    except (TypeError, ValueError, AttributeError, KeyError, RecursionError, OverflowError):
                        reason = "invalid_record"
                    if reason:
                        counts["rejected"] += 1
                        print(f"{path.name}:{line}: {reason}", file=sys.stderr)
                        continue
                    if require_calls and not rec.quality["signals"]["n_tool_calls"]:
                        counts["filtered"] += 1
                        continue
                    label = rec.metadata.get("license")
                    if rec.id in seen:
                        if seen[rec.id] != label:
                            raise ValueError(
                                f"{path.name}:{line}: duplicate with different or missing license "
                                f"({rec.id}). Resolve the labels before combining these files."
                            )
                        counts["duplicates"] += 1
                        print(f"{path.name}:{line}: duplicate", file=sys.stderr)
                        continue
                    seen[rec.id] = label
                    counts["kept"] += 1
                    if tmp:
                        rec.metadata["source_line"] = line
                        print(json.dumps(rec.to_row(), ensure_ascii=False, allow_nan=False), file=tmp)
        if tmp and counts["kept"]:
            tmp.close()
            os.link(tmp.name, output)
        return counts
    finally:
        if tmp:
            tmp.close()
            os.unlink(tmp.name)


def cmd_local(args):
    try:
        counts = process(args.inputs, args.out, require_calls=args.require_calls)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    keys = ["read", "kept", "duplicates", "rejected"]
    if args.require_calls:
        keys.append("filtered")
    print(" ".join(f"{key}={counts[key]}" for key in keys))
    if not counts["kept"] or (args.check and counts["rejected"]):
        raise SystemExit(1)
