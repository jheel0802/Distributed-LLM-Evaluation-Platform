import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    inputs: dict[str, Any]
    expected: str | None
    metadata: dict[str, Any]


def load_jsonl(path: str, limit: int | None = None) -> list[EvaluationCase]:
    cases = []
    with Path(path).open() as file:
        for index, line in enumerate(file):
            if limit is not None and index >= limit:
                break
            item = json.loads(line)
            expected = item.pop("expected", item.pop("answer", None))
            case_id = str(item.pop("id", index))
            metadata = item.pop("metadata", {})
            cases.append(EvaluationCase(case_id, item, expected, metadata))
    return cases


def load_huggingface(name: str, config: dict[str, Any]) -> Iterable[EvaluationCase]:
    from datasets import load_dataset

    split = config.get("split", "test")
    limit = config.get("limit")
    dataset = load_dataset(name, config.get("subset"), split=split, streaming=True)
    for index, item in enumerate(dataset):
        if limit is not None and index >= limit:
            break
        if name == "openai/gsm8k" or name == "gsm8k":
            yield EvaluationCase(str(index), {"question": item["question"]}, item["answer"], {})
        elif name in {"openai/openai_humaneval", "openai_humaneval"}:
            yield EvaluationCase(
                item["task_id"], {"question": item["prompt"]}, item["canonical_solution"],
                {"test": item["test"], "entry_point": item["entry_point"]},
            )
        else:
            input_field = config.get("input_field", "question")
            expected_field = config.get("expected_field", "answer")
            yield EvaluationCase(
                str(item.get("id", index)),
                {"question": item[input_field]},
                str(item[expected_field]) if expected_field in item else None,
                {},
            )


def load_cases(name: str, config: dict[str, Any]) -> list[EvaluationCase]:
    if name == "inline":
        return [
            EvaluationCase(
                str(item.get("id", index)),
                item.get("inputs", {"question": item["question"]}),
                item.get("expected", item.get("answer")),
                item.get("metadata", {}),
            )
            for index, item in enumerate(config.get("cases", []))
        ]
    if name in {"inline-rag", "inline-agent"}:
        return [
            EvaluationCase(
                str(item.get("id", index)),
                item.get("inputs", {"question": item.get("question", "")}),
                item.get("expected", item.get("answer")),
                item.get("metadata", {}),
            )
            for index, item in enumerate(config.get("cases", []))
        ]
    if name == "jsonl":
        return load_jsonl(config["path"], config.get("limit"))
    return list(load_huggingface(name, config))
