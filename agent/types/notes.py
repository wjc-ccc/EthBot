"""任务看板（Badcase / 想法记录）的数据契约与校验规则。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BoardItemKind = Literal["badcase", "idea"]
BoardItemStatus = Literal["todo", "in_progress", "to_verify", "done"]
BoardItemPriority = Literal["low", "medium", "high"]

BOARD_ITEM_KINDS: tuple[BoardItemKind, ...] = ("badcase", "idea")
BOARD_ITEM_STATUSES: tuple[BoardItemStatus, ...] = ("todo", "in_progress", "to_verify", "done")
BOARD_ITEM_PRIORITIES: tuple[BoardItemPriority, ...] = ("low", "medium", "high")

MAX_TITLE_LEN = 200
MAX_TEXT_LEN = 50_000
MAX_REF_LEN = 128
MAX_TAGS = 20
MAX_TAG_LEN = 40


def _reject_nul(value: str, field_name: str) -> None:
    if "\x00" in value:
        raise ValueError(f"{field_name} cannot contain NUL character")


def _normalize_title(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("title must be a string")
    _reject_nul(value, "title")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("title cannot be empty")
    if len(cleaned) > MAX_TITLE_LEN:
        raise ValueError(f"title exceeds {MAX_TITLE_LEN} characters")
    return cleaned


def _normalize_text(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    _reject_nul(value, field_name)
    if len(value) > MAX_TEXT_LEN:
        raise ValueError(f"{field_name} exceeds {MAX_TEXT_LEN} characters")
    return value


def _normalize_ref(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    _reject_nul(value, field_name)
    cleaned = value.strip()
    if len(cleaned) > MAX_REF_LEN:
        raise ValueError(f"{field_name} exceeds {MAX_REF_LEN} characters")
    return cleaned


def _normalize_tags(raw: object) -> list[str]:
    if not isinstance(raw, list):
        raise ValueError("tags must be a list of strings")
    result: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise ValueError("each tag must be a string")
        _reject_nul(item, "tag")
        tag = item.strip()
        if not tag:
            continue
        if len(tag) > MAX_TAG_LEN:
            raise ValueError(f"tag exceeds {MAX_TAG_LEN} characters")
        if tag not in seen:
            seen.add(tag)
            result.append(tag)
    if len(result) > MAX_TAGS:
        raise ValueError(f"at most {MAX_TAGS} tags are allowed")
    return result


class BoardItemCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    kind: BoardItemKind = "badcase"
    status: BoardItemStatus = "todo"
    priority: BoardItemPriority = "medium"
    problem: str = ""
    solution: str = ""
    evaluation: str = ""
    tags: list[str] = Field(default_factory=list)
    session_id: str = ""
    turn_id: str = ""

    @field_validator("title", mode="before")
    @classmethod
    def _validate_title(cls, value: object) -> str:
        return _normalize_title(value)  # type: ignore[arg-type]

    @field_validator("problem", "solution", "evaluation", mode="before")
    @classmethod
    def _validate_text(cls, value: object, info) -> str:
        return _normalize_text(value, info.field_name)  # type: ignore[arg-type]

    @field_validator("session_id", "turn_id", mode="before")
    @classmethod
    def _validate_ref(cls, value: object, info) -> str:
        return _normalize_ref(value, info.field_name)  # type: ignore[arg-type]

    @field_validator("tags", mode="before")
    @classmethod
    def _validate_tags(cls, value: object) -> list[str]:
        return _normalize_tags(value)


class BoardItemUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    kind: BoardItemKind | None = None
    status: BoardItemStatus | None = None
    priority: BoardItemPriority | None = None
    problem: str | None = None
    solution: str | None = None
    evaluation: str | None = None
    tags: list[str] | None = None
    session_id: str | None = None
    turn_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_null_fields(cls, data: object) -> object:
        if isinstance(data, dict):
            null_fields = [key for key, value in data.items() if value is None]
            if null_fields:
                raise ValueError(f"fields cannot be null: {', '.join(null_fields)}")
        return data

    @field_validator("title", mode="before")
    @classmethod
    def _validate_title(cls, value: object) -> str | None:
        return None if value is None else _normalize_title(value)  # type: ignore[arg-type]

    @field_validator("problem", "solution", "evaluation", mode="before")
    @classmethod
    def _validate_text(cls, value: object, info) -> str | None:
        return None if value is None else _normalize_text(value, info.field_name)  # type: ignore[arg-type]

    @field_validator("session_id", "turn_id", mode="before")
    @classmethod
    def _validate_ref(cls, value: object, info) -> str | None:
        return None if value is None else _normalize_ref(value, info.field_name)  # type: ignore[arg-type]

    @field_validator("tags", mode="before")
    @classmethod
    def _validate_tags(cls, value: object) -> list[str] | None:
        return None if value is None else _normalize_tags(value)


class BoardItem(BaseModel):
    id: str
    kind: BoardItemKind
    status: BoardItemStatus
    priority: BoardItemPriority
    title: str
    problem: str = ""
    solution: str = ""
    evaluation: str = ""
    tags: list[str] = Field(default_factory=list)
    session_id: str = ""
    turn_id: str = ""
    created_at: int
    updated_at: int
    completed_at: int | None = None
