"""Dataset loaders and deterministic stratified slicers for PersonaMem-v1 and LoCoMo.

Datasets are cached under `/home/antigravity/.cache/ethbot_memory_bench/datasets`
(overridable via `ETHBOT_MEMORY_BENCH_CACHE` or explicit `cache_dir`) so large files
are never committed to git.
"""
from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Iterable
import urllib.request

DEFAULT_CACHE_ROOT = Path(
    os.getenv("ETHBOT_MEMORY_BENCH_CACHE", "/home/antigravity/.cache/ethbot_memory_bench")
)

PERSONAMEM_QUESTIONS_URL = (
    "https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1/resolve/main/questions_32k.csv"
)
PERSONAMEM_CONTEXTS_URL = (
    "https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1/resolve/main/shared_contexts_32k.jsonl"
)
LOCOMO_URL = (
    "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
)

# Exact 5 all-7-type personas in PersonaMem-v1 32k yielding 100 questions total:
# track_full_preference_evolution=27, recall_user_shared_facts=18,
# recalling_the_reasons_behind_previous_updates=15, suggest_new_ideas=15,
# provide_preference_aligned_recommendations=10, generalizing_to_new_scenarios=9,
# recalling_facts_mentioned_by_the_user=6.
PERSONAMEM_STRATIFIED_V1_CONTEXTS: tuple[tuple[str, str], ...] = (
    ("4", "ea6147f6dc11130b410e00146e314d9370b7fff04f994639c4a3d46ce1255e64"),
    ("7", "a9f46aff0bd886c1e45562554ffc4d67fcee974f8cdcd41611e465971692a6f5"),
    ("9", "6546821cd2f05f8df39d4b987545f71420fe48c2d7282230d1a92c7a77037893"),
    ("17", "40027b883505bfc53148a5b86c418f9374c3bdd49ebd5160d8f6901cfca51d06"),
    ("19", "4b3812acb9161991c5abf24d8f4005c6819ddca7b75883b8850ec4ccd1b7f353"),
)

# Exact 5 unseen all-7-type-covering personas strictly disjoint from PERSONAMEM_STRATIFIED_V1_CONTEXTS
# ({4, 7, 9, 17, 19} vs {5, 10, 11, 12, 14}), yielding 95 questions total across all 7 question types:
# track_full_preference_evolution=25, recall_user_shared_facts=20,
# recalling_the_reasons_behind_previous_updates=19, suggest_new_ideas=15,
# provide_preference_aligned_recommendations=7, generalizing_to_new_scenarios=6,
# recalling_facts_mentioned_by_the_user=3.
PERSONAMEM_HELDOUT_V1_CONTEXTS: tuple[tuple[str, str], ...] = (
    ("5", "19032c09f22266d8977a072d72d169ee109508c4362e5bf5d9ac630dddb573c6"),
    ("10", "7797915581c01170c2a46616041687c09d59240b417898659034cd31cdc8cebf"),
    ("11", "7860e54f4cee5267176f112e951a7796b199e833227c43426272c210d2f1bf42"),
    ("12", "d4a1f9dcaab3b0eb522c4a7e1521a05eed6b02ca443f0ee9331df07306511255"),
    ("14", "ff31ea4f6e893e623d262de49b003f3a833571df525d7468689a4d6365f5f688"),
)

PERSONAMEM_QUICK_V1_CONTEXTS: tuple[tuple[str, str], ...] = PERSONAMEM_STRATIFIED_V1_CONTEXTS[:2]

# LoCoMo official category mapping (verified against locomo10.json and paper Table 2).
LOCOMO_CATEGORY_NAMES: dict[int, str] = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}

# Deterministic stratified counts for locomo_conv26_stratified_v1 (60 questions total).
LOCOMO_CONV26_STRATIFIED_COUNTS: dict[int, int] = {
    1: 15,  # multi_hop (out of 32)
    2: 15,  # temporal (out of 37)
    3: 13,  # open_domain (all 13)
    4: 17,  # single_hop (out of 70)
}

_ROLE_PREFIX_RE = re.compile(r"^(?:User|Assistant)\s*:\s*", re.IGNORECASE)


@dataclass(frozen=True)
class PersonaMemMessage:
    index: int
    role: str  # "system" | "user" | "assistant"
    content: str
    clean_content: str


@dataclass(frozen=True)
class PersonaMemQuestion:
    question_id: str
    persona_id: str
    shared_context_id: str
    end_index: int
    question_type: str
    topic: str
    user_question: str
    options: tuple[str, ...]
    correct_answer: str  # e.g. "(a)"
    context_length_tokens: int
    distance_to_ref_tokens: int


@dataclass(frozen=True)
class PersonaMemBundle:
    persona_id: str
    shared_context_id: str
    messages: tuple[PersonaMemMessage, ...]
    system_preamble: str | None
    questions: tuple[PersonaMemQuestion, ...]


@dataclass(frozen=True)
class LoCoMoUtterance:
    dia_id: str
    session_index: int
    session_date_time: str
    timestamp_ms: int
    speaker: str
    text: str
    blip_caption: str | None = None

    @property
    def formatted_text(self) -> str:
        prefix = f"[{self.session_date_time}] {self.speaker}: " if self.session_date_time else f"{self.speaker}: "
        body = self.text.strip()
        if self.blip_caption:
            body = f"{body} [Image: {self.blip_caption.strip()}]"
        return prefix + body


@dataclass(frozen=True)
class LoCoMoSession:
    session_index: int
    session_key: str
    date_time: str
    timestamp_ms: int
    utterances: tuple[LoCoMoUtterance, ...]


@dataclass(frozen=True)
class LoCoMoQuestion:
    question_id: str
    sample_id: str
    category: int
    category_name: str
    question: str
    answer: str
    evidence_dia_ids: tuple[str, ...]


@dataclass(frozen=True)
class LoCoMoBundle:
    sample_id: str
    speaker_a: str
    speaker_b: str
    sessions: tuple[LoCoMoSession, ...]
    questions: tuple[LoCoMoQuestion, ...]


def _download_if_missing(url: str, target: Path) -> Path:
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "EthBot-MemoryEval/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(target)
    return target


def ensure_personamem_files(cache_dir: Path | None = None) -> tuple[Path, Path]:
    root = (cache_dir or DEFAULT_CACHE_ROOT) / "datasets" / "personamem"
    q_path = _download_if_missing(PERSONAMEM_QUESTIONS_URL, root / "questions_32k.csv")
    c_path = _download_if_missing(PERSONAMEM_CONTEXTS_URL, root / "shared_contexts_32k.jsonl")
    return q_path, c_path


def ensure_locomo_file(cache_dir: Path | None = None) -> Path:
    root = (cache_dir or DEFAULT_CACHE_ROOT) / "datasets" / "locomo"
    return _download_if_missing(LOCOMO_URL, root / "locomo10.json")


def _clean_personamem_text(role: str, content: str) -> str:
    text = (content or "").strip()
    if role in {"user", "assistant"}:
        text = _ROLE_PREFIX_RE.sub("", text, count=1).strip()
    return text


def _parse_options(raw_options: str) -> tuple[str, ...]:
    parsed = ast.literal_eval(raw_options)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError(f"Invalid PersonaMem all_options field: {raw_options[:120]!r}")
    return tuple(str(opt).strip() for opt in parsed)


def _int_or_zero(value: str | None) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def load_personamem_slice(
    slice_id: str = "personamem_32k_stratified_v1",
    *,
    cache_dir: Path | None = None,
    questions_path: Path | None = None,
    contexts_path: Path | None = None,
    personas: Iterable[str] | None = None,
    limit: int | None = None,
    write_manifest: bool = True,
) -> list[PersonaMemBundle]:
    """Load PersonaMem-v1 bundles deterministically with strict ascending end_index order."""
    if questions_path is None or contexts_path is None:
        q_path, c_path = ensure_personamem_files(cache_dir)
    else:
        q_path, c_path = Path(questions_path), Path(contexts_path)

    with q_path.open(encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    contexts_raw: dict[str, list[dict]] = {}
    with c_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            contexts_raw.update(json.loads(line))

    persona_filter = {str(p).strip() for p in personas} if personas else None
    if slice_id == "personamem_32k_stratified_v1":
        allowed_pairs = set(PERSONAMEM_STRATIFIED_V1_CONTEXTS)
        order_keys = {pair: idx for idx, pair in enumerate(PERSONAMEM_STRATIFIED_V1_CONTEXTS)}
    elif slice_id == "personamem_32k_heldout_v1":
        allowed_pairs = set(PERSONAMEM_HELDOUT_V1_CONTEXTS)
        order_keys = {pair: idx for idx, pair in enumerate(PERSONAMEM_HELDOUT_V1_CONTEXTS)}
    elif slice_id == "personamem_32k_quick_v1":
        allowed_pairs = set(PERSONAMEM_QUICK_V1_CONTEXTS)
        order_keys = {pair: idx for idx, pair in enumerate(PERSONAMEM_QUICK_V1_CONTEXTS)}
    elif slice_id == "personamem_32k_full":
        allowed_pairs = None
        order_keys = {}
    else:
        raise ValueError(
            f"Unknown PersonaMem slice_id={slice_id!r}. "
            "Supported: personamem_32k_stratified_v1, personamem_32k_heldout_v1, "
            "personamem_32k_quick_v1, personamem_32k_full"
        )

    grouped: dict[tuple[str, str], list[PersonaMemQuestion]] = {}
    for row in all_rows:
        pid = str(row["persona_id"]).strip()
        cid = str(row["shared_context_id"]).strip()
        pair = (pid, cid)
        if allowed_pairs is not None and pair not in allowed_pairs:
            continue
        if persona_filter is not None and pid not in persona_filter:
            continue
        q = PersonaMemQuestion(
            question_id=str(row["question_id"]).strip(),
            persona_id=pid,
            shared_context_id=cid,
            end_index=int(row["end_index_in_shared_context"]),
            question_type=str(row["question_type"]).strip(),
            topic=str(row.get("topic", "")).strip(),
            user_question=_clean_personamem_text("user", str(row["user_question_or_message"])),
            options=_parse_options(row["all_options"]),
            correct_answer=str(row["correct_answer"]).strip().lower(),
            context_length_tokens=_int_or_zero(row.get("context_length_in_tokens")),
            distance_to_ref_tokens=_int_or_zero(row.get("distance_to_ref_in_tokens")),
        )
        grouped.setdefault(pair, []).append(q)

    sorted_pairs = sorted(
        grouped.keys(),
        key=lambda pair: (order_keys.get(pair, 10**9), int(pair[0]) if pair[0].isdigit() else 10**9, pair[1]),
    )

    bundles: list[PersonaMemBundle] = []
    remaining = limit
    for pid, cid in sorted_pairs:
        raw_msgs = contexts_raw.get(cid, [])
        messages = tuple(
            PersonaMemMessage(
                index=idx,
                role=str(m.get("role", "")).strip().lower(),
                content=str(m.get("content", "")),
                clean_content=_clean_personamem_text(
                    str(m.get("role", "")).strip().lower(), str(m.get("content", ""))
                ),
            )
            for idx, m in enumerate(raw_msgs)
        )
        preamble = next((m.content for m in messages if m.role == "system"), None)
        qs = sorted(grouped[(pid, cid)], key=lambda item: (item.end_index, item.question_id))
        if remaining is not None:
            if remaining <= 0:
                break
            qs = qs[:remaining]
            remaining -= len(qs)
        if not qs:
            continue
        bundles.append(
            PersonaMemBundle(
                persona_id=pid,
                shared_context_id=cid,
                messages=messages,
                system_preamble=preamble,
                questions=tuple(qs),
            )
        )

    if write_manifest and cache_dir is not None or (write_manifest and questions_path is None):
        manifest_dir = (cache_dir or DEFAULT_CACHE_ROOT) / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / f"{slice_id}.json"
        if not manifest_path.exists() and persona_filter is None and limit is None:
            manifest = {
                "slice_id": slice_id,
                "dataset": "bowen-upenn/PersonaMem-v1",
                "total_personas": len(bundles),
                "total_questions": sum(len(b.questions) for b in bundles),
                "contexts": [
                    {
                        "persona_id": b.persona_id,
                        "shared_context_id": b.shared_context_id,
                        "num_messages": len(b.messages),
                        "question_ids": [q.question_id for q in b.questions],
                    }
                    for b in bundles
                ],
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return bundles


def _parse_locomo_datetime_ms(raw: str, fallback_index: int) -> int:
    """Parse LoCoMo date strings like '1:56 pm on 8 May, 2023' into UTC epoch ms."""
    cleaned = (raw or "").strip()
    for fmt in (
        "%I:%M %p on %d %B, %Y",
        "%I:%M %p on %d %b, %Y",
        "%H:%M on %d %B, %Y",
        "%d %B, %Y",
    ):
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue
    # Deterministic fallback monotonic timestamp (2023-01-01 + session_index days)
    base = datetime(2023, 1, 1, tzinfo=timezone.utc)
    return int((base.timestamp() + fallback_index * 86400) * 1000)


def _evenly_spaced_select(items: list, count: int) -> list:
    if count >= len(items):
        return list(items)
    if count <= 0:
        return []
    if count == 1:
        return [items[0]]
    step = (len(items) - 1) / (count - 1)
    indices = [round(i * step) for i in range(count)]
    # Guarantee uniqueness and determinism
    seen: set[int] = set()
    chosen = []
    for idx in indices:
        while idx in seen and idx + 1 < len(items):
            idx += 1
        seen.add(idx)
        chosen.append(items[idx])
    return chosen


def load_locomo_slice(
    slice_id: str = "locomo_conv26_stratified_v1",
    *,
    cache_dir: Path | None = None,
    locomo_path: Path | None = None,
    limit: int | None = None,
    write_manifest: bool = True,
) -> list[LoCoMoBundle]:
    """Load LoCoMo conversation(s) with deterministic stratified QA selection across categories 1-4."""
    path = Path(locomo_path) if locomo_path is not None else ensure_locomo_file(cache_dir)
    raw_samples = json.loads(path.read_text(encoding="utf-8"))

    if slice_id in {"locomo_conv26_stratified_v1", "locomo_conv26_all", "locomo_conv26_quick_v1"}:
        target_samples = [s for s in raw_samples if s.get("sample_id") == "conv-26"]
        if not target_samples:
            target_samples = raw_samples[:1]
    elif slice_id == "locomo10_all":
        target_samples = list(raw_samples)
    else:
        raise ValueError(
            f"Unknown LoCoMo slice_id={slice_id!r}. "
            "Supported: locomo_conv26_stratified_v1, locomo_conv26_quick_v1, locomo_conv26_all, locomo10_all"
        )

    bundles: list[LoCoMoBundle] = []
    for sample in target_samples:
        sample_id = str(sample["sample_id"])
        conv = sample["conversation"]
        speaker_a = str(conv.get("speaker_a", "SpeakerA"))
        speaker_b = str(conv.get("speaker_b", "SpeakerB"))

        sess_keys = sorted(
            (k for k in conv if k.startswith("session_") and not k.endswith("_date_time")),
            key=lambda s: int(s.split("_")[1]),
        )
        sessions: list[LoCoMoSession] = []
        for skey in sess_keys:
            s_idx = int(skey.split("_")[1])
            dt_str = str(conv.get(f"{skey}_date_time", "")).strip()
            base_ms = _parse_locomo_datetime_ms(dt_str, s_idx)
            utterances: list[LoCoMoUtterance] = []
            for u_idx, utt in enumerate(conv[skey]):
                utterances.append(
                    LoCoMoUtterance(
                        dia_id=str(utt["dia_id"]).strip(),
                        session_index=s_idx,
                        session_date_time=dt_str,
                        timestamp_ms=base_ms + u_idx * 1000,
                        speaker=str(utt.get("speaker", "")).strip(),
                        text=str(utt.get("text", "")).strip(),
                        blip_caption=str(utt["blip_caption"]).strip() if utt.get("blip_caption") else None,
                    )
                )
            sessions.append(
                LoCoMoSession(
                    session_index=s_idx,
                    session_key=f"locomo:{sample_id}:session_{s_idx}",
                    date_time=dt_str,
                    timestamp_ms=base_ms,
                    utterances=tuple(utterances),
                )
            )

        # Filter to categories 1..4 (standard LoCoMo benchmark excludes adversarial cat 5)
        cat_groups: dict[int, list[LoCoMoQuestion]] = {1: [], 2: [], 3: [], 4: []}
        for q_idx, qa in enumerate(sample["qa"]):
            cat = int(qa["category"])
            if cat not in cat_groups:
                continue
            ev_raw = qa.get("evidence") or []
            # Normalize semicolon-joined evidence strings if any exist in LoCoMo
            ev_ids: list[str] = []
            for item in ev_raw:
                for part in str(item).split(";"):
                    token = part.strip()
                    if token:
                        ev_ids.append(token)
            cat_groups[cat].append(
                LoCoMoQuestion(
                    question_id=f"{sample_id}:q{q_idx:04d}",
                    sample_id=sample_id,
                    category=cat,
                    category_name=LOCOMO_CATEGORY_NAMES[cat],
                    question=str(qa["question"]).strip(),
                    answer=str(qa.get("answer", "")).strip(),
                    evidence_dia_ids=tuple(dict.fromkeys(ev_ids)),
                )
            )

        selected_qs: list[LoCoMoQuestion] = []
        if slice_id == "locomo_conv26_stratified_v1":
            for cat in (1, 2, 3, 4):
                selected_qs.extend(_evenly_spaced_select(cat_groups[cat], LOCOMO_CONV26_STRATIFIED_COUNTS[cat]))
        elif slice_id == "locomo_conv26_quick_v1":
            for cat in (1, 2, 3, 4):
                selected_qs.extend(_evenly_spaced_select(cat_groups[cat], 5))
        else:
            for cat in (1, 2, 3, 4):
                selected_qs.extend(cat_groups[cat])

        if limit is not None:
            selected_qs = selected_qs[:limit]

        bundles.append(
            LoCoMoBundle(
                sample_id=sample_id,
                speaker_a=speaker_a,
                speaker_b=speaker_b,
                sessions=tuple(sessions),
                questions=tuple(selected_qs),
            )
        )

    if write_manifest and locomo_path is None and limit is None:
        manifest_dir = (cache_dir or DEFAULT_CACHE_ROOT) / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / f"{slice_id}.json"
        if not manifest_path.exists():
            manifest = {
                "slice_id": slice_id,
                "dataset": "snap-research/locomo",
                "total_conversations": len(bundles),
                "total_questions": sum(len(b.questions) for b in bundles),
                "conversations": [
                    {
                        "sample_id": b.sample_id,
                        "num_sessions": len(b.sessions),
                        "num_utterances": sum(len(s.utterances) for s in b.sessions),
                        "question_ids": [q.question_id for q in b.questions],
                    }
                    for b in bundles
                ],
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return bundles
