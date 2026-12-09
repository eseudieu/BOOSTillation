import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ResponsePair:
    prompt: str
    teacher_response: str
    student_response: str
    source_id: str | None = None


def _prompt_text(record: dict[str, Any], line_number: int) -> str:
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt

    messages = record.get("messages")
    if isinstance(messages, list) and messages:
        rendered: list[str] = []
        for message in messages:
            if (
                not isinstance(message, dict)
                or not isinstance(message.get("role"), str)
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError(
                    f"Line {line_number} contains an invalid chat message."
                )
            rendered.append(f"{message['role']}: {message['content']}")
        return "\n".join(rendered)

    raise ValueError(
        f"Line {line_number} must contain a non-empty 'prompt' string or "
        "non-empty 'messages' list."
    )


def load_response_pairs(path: Path) -> list[ResponsePair]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation data file does not exist: {path}")

    pairs: list[ResponsePair] = []
    with path.open(encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} of {path} must be an object.")

            prompt = _prompt_text(record, line_number)
            teacher_response = record.get(
                "teacher_response", record.get("completion")
            )
            student_response = record.get(
                "student_response", record.get("student_completion")
            )
            if not isinstance(teacher_response, str):
                raise ValueError(
                    f"Line {line_number} must contain a "
                    "'teacher_response' string."
                )
            if not isinstance(student_response, str):
                raise ValueError(
                    f"Line {line_number} must contain a 'student_response' string."
                )
            source_id = record.get("source_id")
            if source_id is not None and (
                not isinstance(source_id, str) or not source_id
            ):
                raise ValueError(f"Line {line_number} has an invalid source_id.")
            pairs.append(
                ResponsePair(
                    prompt=prompt,
                    teacher_response=teacher_response,
                    student_response=student_response,
                    source_id=source_id,
                )
            )

    if not pairs:
        raise ValueError(f"Evaluation data file contains no records: {path}")
    return pairs
