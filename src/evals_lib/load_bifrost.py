"""Build the search provider evaluation dataset from a Bifrost SQLite dump."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

DEFAULT_DB = Path("data/bifrost-data/logs.db")
DEFAULT_OUT = Path("data/scenarios.jsonl")
SEARCH_TOOL = "web_search"


class DatasetError(Exception):
    """The dump cannot be turned into scenarios."""


@dataclass(frozen=True)
class Request:
    id: str
    timestamp: str
    provider: str
    model: str
    messages: list[dict[str, Any]]
    output: dict[str, Any] | None

    @property
    def search_calls(self) -> list[dict[str, Any]]:
        if not self.output:
            return []
        calls = self.output.get("tool_calls") or []
        return [call for call in calls if _tool_name(call) == SEARCH_TOOL]

    def messages_with_output(self) -> list[dict[str, Any]]:
        if not self.output:
            return list(self.messages)
        return [*self.messages, self.output]


@dataclass(frozen=True)
class Scenario:
    id: str
    created_at: str
    provider: str
    model: str
    history: list[dict[str, Any]]
    original_conversation: list[dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        record = {
            "id": self.id,
            "created_at": self.created_at,
            "provider": self.provider,
            "model": self.model,
            "history": self.history,
        }
        if self.original_conversation:
            record["originalConversation"] = self.original_conversation
        return record


@dataclass(frozen=True)
class Summary:
    scenarios: int
    conversations: int
    calls: int
    without_answer: int

    def __str__(self) -> str:
        return (
            f"{self.scenarios} scenarios / {self.conversations} conversations / "
            f"{self.calls} calls / {self.without_answer} without final answer"
        )


def _tool_name(call: object) -> str | None:
    if not isinstance(call, dict):
        return None
    function = call.get("function")
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    return name if isinstance(name, str) else None


def _hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def _message_hash(message: dict[str, Any]) -> str:
    canonical = json.dumps(message, sort_keys=True, ensure_ascii=False)
    return _hash(canonical)


def _load_messages(
    value: object, *, row: object, column: str
) -> list[dict[str, Any]]:
    if value is None or value == "":
        return []
    try:
        parsed = json.loads(value)  # type: ignore[arg-type]
    except (TypeError, json.JSONDecodeError) as exc:
        raise DatasetError(
            f"row {row}, column {column}: invalid JSON"
        ) from exc
    if not isinstance(parsed, list) or not all(
        isinstance(m, dict) for m in parsed
    ):
        raise DatasetError(
            f"row {row}, column {column}: expected a list of messages"
        )
    return parsed


def _load_message(
    value: object, *, row: object, column: str
) -> dict[str, Any] | None:
    if value is None or value == "":
        return None
    try:
        parsed = json.loads(value)  # type: ignore[arg-type]
    except (TypeError, json.JSONDecodeError) as exc:
        raise DatasetError(
            f"row {row}, column {column}: invalid JSON"
        ) from exc
    if not isinstance(parsed, dict):
        raise DatasetError(
            f"row {row}, column {column}: expected a message object"
        )
    return parsed


def extract_rows(db_path: Path, extract_path: Path) -> None:
    """Write the selected columns of the logs table to a JSONL extract."""
    if not db_path.exists():
        raise DatasetError(f"database not found: {db_path}")
    uri = f"file:{quote(str(db_path.resolve()))}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        raise DatasetError(f"cannot open {db_path}: {exc}") from exc
    query = (
        "SELECT id, timestamp, provider, model, input_history, output_message "
        "FROM logs ORDER BY timestamp, id"
    )
    try:
        with extract_path.open("w", encoding="utf-8") as handle:
            for row in connection.execute(query):
                row_id, timestamp, provider, model = row[:4]
                record = {
                    "id": str(row_id),
                    "timestamp": str(timestamp),
                    "provider": "" if provider is None else str(provider),
                    "model": "" if model is None else str(model),
                    "input_history": _load_messages(
                        row[4], row=row_id, column="input_history"
                    ),
                    "output_message": _load_message(
                        row[5], row=row_id, column="output_message"
                    ),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except sqlite3.Error as exc:
        raise DatasetError(
            f"cannot read the logs table from {db_path}: {exc}"
        ) from exc
    finally:
        connection.close()


def read_extract(extract_path: Path) -> list[Request]:
    requests: list[Request] = []
    with extract_path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"extract line {number}: invalid JSON"
                ) from exc
            requests.append(
                Request(
                    id=record["id"],
                    timestamp=record["timestamp"],
                    provider=record["provider"],
                    model=record["model"],
                    messages=record["input_history"],
                    output=record["output_message"],
                )
            )
    return requests


def _build_indexes(
    requests: list[Request],
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Index the requests that contain a given assistant message or tool result."""
    messages: dict[str, set[int]] = defaultdict(set)
    results: dict[str, set[int]] = defaultdict(set)
    for index, request in enumerate(requests):
        for message in request.messages:
            role = message.get("role")
            if role == "assistant":
                messages[f"message:{_message_hash(message)}"].add(index)
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    messages[f"content:{_hash(content)}"].add(index)
            elif role == "tool":
                call_id = message.get("tool_call_id")
                if call_id:
                    results[str(call_id)].add(index)
    return messages, results


def _output_keys(output: dict[str, Any]) -> set[str]:
    keys = {f"message:{_message_hash(output)}"}
    content = output.get("content")
    if isinstance(content, str) and content.strip():
        keys.add(f"content:{_hash(content)}")
    return keys


def _conversation_roots(requests: list[Request]) -> list[int]:
    """Return the conversation a request belongs to, as a component root."""
    message_index, result_index = _build_indexes(requests)
    children: list[set[int]] = [set() for _ in requests]
    for index, request in enumerate(requests):
        output = request.output
        if not output:
            continue
        candidates: set[int] = set()
        for call in output.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            call_id = call.get("id")
            if call_id:
                candidates |= result_index.get(str(call_id), set())
        for key in _output_keys(output):
            candidates |= message_index.get(key, set())
        for candidate in candidates:
            if candidate == index:
                continue
            if requests[candidate].timestamp > request.timestamp:
                children[index].add(candidate)

    parent = list(range(len(requests)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for index, successors in enumerate(children):
        for successor in successors:
            union(index, successor)

    return [find(index) for index in range(len(requests))]


def _has_answer(output: dict[str, Any] | None) -> bool:
    if not output:
        return False
    content = output.get("content")
    return (
        isinstance(content, str)
        and bool(content.strip())
        and not output.get("tool_calls")
    )


def build_scenarios(
    requests: list[Request],
) -> tuple[list[Scenario], Summary]:
    roots = _conversation_roots(requests)
    last: dict[int, int] = {}
    for index, request in enumerate(requests):
        root = roots[index]
        current = last.get(root)
        if current is None or (request.timestamp, request.id) > (
            requests[current].timestamp,
            requests[current].id,
        ):
            last[root] = index

    scenarios: dict[str, Scenario] = {}
    calls = 0
    without_answer = 0
    conversation_roots: set[int] = set()
    for index, request in enumerate(requests):
        search_calls = request.search_calls
        if not search_calls:
            continue
        call_ids = [call.get("id") for call in search_calls]
        if not all(call_ids):
            raise DatasetError(
                f"row {request.id}, column output_message: "
                "web_search call without an id"
            )
        scenario_id = _hash("\n".join(sorted(str(call) for call in call_ids)))
        if scenario_id in scenarios:
            continue

        final = requests[last[roots[index]]]
        scenario = Scenario(
            id=scenario_id,
            created_at=request.timestamp,
            provider=request.provider,
            model=request.model,
            history=request.messages_with_output(),
            original_conversation=final.messages_with_output(),
        )
        scenarios[scenario_id] = scenario
        calls += len(call_ids)
        conversation_roots.add(roots[index])
        if not _has_answer(final.output):
            without_answer += 1

    ordered = sorted(scenarios.values(), key=lambda s: (s.created_at, s.id))
    summary = Summary(
        scenarios=len(ordered),
        conversations=len(conversation_roots),
        calls=calls,
        without_answer=without_answer,
    )
    return ordered, summary


def write_scenarios(scenarios: list[Scenario], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for scenario in scenarios:
                handle.write(
                    json.dumps(scenario.as_dict(), ensure_ascii=False) + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, out_path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def run(db_path: Path, out_path: Path) -> Summary:
    with tempfile.TemporaryDirectory(prefix="bifrost-") as directory:
        extract_path = Path(directory) / "logs.jsonl"
        extract_rows(db_path, extract_path)
        requests = read_extract(extract_path)
    if not requests:
        raise DatasetError(f"no requests found in {db_path}")

    scenarios, summary = build_scenarios(requests)
    if not scenarios:
        raise DatasetError(f"no {SEARCH_TOOL} scenarios found in {db_path}")
    write_scenarios(scenarios, out_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    arguments = parser.parse_args(argv)
    try:
        summary = run(arguments.db, arguments.out)
    except (DatasetError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
