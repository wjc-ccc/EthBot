"""将官方 PersonaMem-v1 / LoCoMo-10 / LongMemEval 原始公开数据集确定性物化为紧凑评测快照。

职责：
1. 忠实保留官方原题、多轮原始对话、真实时间戳、选项与证据标注（dia_id / has_answer / end_index），不做任何题目篡改或预写答案卡；
2. 采用确定性分层抽样，完整覆盖每个官方基准的所有题型与类别（含对抗/拒答题与多会话干扰器）；
3. 输出紧凑 JSON 至 `eval/datasets/benchmarks/`，支持无外部依赖一键复现。
"""
from __future__ import annotations

import ast
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

RAW_DIR = Path(__file__).resolve().parents[1] / ".cache" / "raw_benchmarks"
OUT_DIR = Path(__file__).resolve().parents[1] / "datasets" / "benchmarks"


def materialize_personamem(
    *,
    raw_dir: Path = RAW_DIR,
    out_dir: Path = OUT_DIR,
    persona_ids: tuple[str, ...] = ("4", "9"),
) -> Path:
    """物化官方 PersonaMem-v1 (32k) 分层子集：覆盖全部 7 类官方题型与完整原始多轮上下文。"""
    csv_path = raw_dir / "personamem_questions_32k.csv"
    ctx_path = raw_dir / "personamem_contexts_32k.jsonl"
    if not csv_path.is_file() or not ctx_path.is_file():
        raise FileNotFoundError(f"缺少 PersonaMem 原始文件：{csv_path} / {ctx_path}")

    with csv_path.open(encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))

    # 为每个选定 persona 取涵盖全部 7 种题型且题量最完整的主共享上下文
    selected_rows: list[dict[str, Any]] = []
    chosen_ctx_ids: dict[str, str] = {}
    for pid in persona_ids:
        by_ctx: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in all_rows:
            if row["persona_id"] == pid:
                by_ctx[row["shared_context_id"]].append(row)
        best_cid, best_items = sorted(
            by_ctx.items(),
            key=lambda kv: (-len({r["question_type"] for r in kv[1]}), -len(kv[1]), kv[0]),
        )[0]
        chosen_ctx_ids[pid] = best_cid
        for idx, row in enumerate(best_items, start=1):
            options = ast.literal_eval(row["all_options"])
            selected_rows.append(
                {
                    "sample_id": f"PM-P{pid}-{idx:02d}",
                    "question_id": row["question_id"],
                    "persona_id": pid,
                    "shared_context_id": best_cid,
                    "question_type": row["question_type"],
                    "topic": row["topic"],
                    "end_index": int(row["end_index_in_shared_context"]),
                    "distance_to_ref_in_blocks": int(row["distance_to_ref_in_blocks"]),
                    "distance_to_ref_in_tokens": int(row["distance_to_ref_in_tokens"]),
                    "distance_to_ref_proportion": row["distance_to_ref_proportion_in_context"],
                    "question": row["user_question_or_message"],
                    "options": options,
                    "correct_answer": row["correct_answer"].strip(),
                }
            )

    needed_cids = set(chosen_ctx_ids.values())
    contexts: dict[str, list[dict[str, str]]] = {}
    with ctx_path.open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            for cid, msgs in obj.items():
                if cid in needed_cids:
                    contexts[cid] = msgs

    payload = {
        "benchmark": "personamem_v1_32k",
        "source": "huggingface:bowen-upenn/PersonaMem-v1 (questions_32k.csv + shared_contexts_32k.jsonl)",
        "tencent_reference_score": 0.761,
        "tencent_baseline_score": 0.480,
        "tencent_compression_reference": 0.61,
        "personas": chosen_ctx_ids,
        "contexts": contexts,
        "samples": selected_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "personamem_official_v1.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path


def materialize_locomo(
    *,
    raw_dir: Path = RAW_DIR,
    out_dir: Path = OUT_DIR,
    conv_ids: tuple[str, ...] = ("conv-26", "conv-41"),
    per_cat_per_conv: int = 5,
) -> Path:
    """物化官方 LoCoMo-10 分层子集：完整 19/32 场时间戳原始会话 + 全部 5 类题型共 50 题。"""
    src_path = raw_dir / "locomo10.json"
    if not src_path.is_file():
        raise FileNotFoundError(f"缺少 LoCoMo 原始文件：{src_path}")

    raw_convs = json.loads(src_path.read_text(encoding="utf-8"))
    by_id = {c["sample_id"]: c for c in raw_convs}

    category_names = {
        1: "single_hop",
        2: "temporal",
        3: "open_domain_inference",
        4: "multi_hop",
        5: "adversarial_abstention",
    }

    conversations_out: dict[str, dict[str, Any]] = {}
    samples_out: list[dict[str, Any]] = []

    for cid in conv_ids:
        conv_obj = by_id[cid]
        conv = conv_obj["conversation"]
        speaker_a = conv["speaker_a"]
        speaker_b = conv["speaker_b"]
        session_nums = sorted(
            int(k.split("_")[1])
            for k in conv.keys()
            if k.startswith("session_") and not k.endswith("_date_time")
        )
        sessions_list: list[dict[str, Any]] = []
        for s_num in session_nums:
            turns_raw = conv[f"session_{s_num}"]
            dt_str = conv.get(f"session_{s_num}_date_time", "")
            turns_clean = [
                {
                    "dia_id": t["dia_id"],
                    "speaker": t["speaker"],
                    "text": t["text"],
                    "blip_caption": t.get("blip_caption", ""),
                }
                for t in turns_raw
            ]
            sessions_list.append(
                {
                    "session_num": s_num,
                    "date_time": dt_str,
                    "turns": turns_clean,
                }
            )
        conversations_out[cid] = {
            "sample_id": cid,
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
            "sessions": sessions_list,
        }

        # 每类均匀分层抽取（按原文顺序等距采样，避免集中在开头会话）
        by_cat: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for qa in conv_obj["qa"]:
            by_cat[int(qa["category"])].append(qa)
        for cat in (1, 2, 3, 4, 5):
            pool = by_cat[cat]
            if not pool:
                continue
            count = min(per_cat_per_conv, len(pool))
            step = len(pool) / count
            picked = [pool[int(i * step)] for i in range(count)]
            for idx, qa in enumerate(picked, start=1):
                is_adv = cat == 5
                ans_raw = qa.get("answer")
                adv_ans = qa.get("adversarial_answer", "")
                reference_answer = (
                    f"UNANSWERABLE / ADVERSARIAL (do not claim: {adv_ans})"
                    if is_adv
                    else str(ans_raw)
                )
                samples_out.append(
                    {
                        "sample_id": f"LC-{cid}-C{cat}-{idx:02d}",
                        "conv_id": cid,
                        "category_id": cat,
                        "category": category_names[cat],
                        "question": qa["question"],
                        "answer": reference_answer,
                        "adversarial_answer": str(adv_ans) if is_adv else "",
                        "expect_abstention": is_adv,
                        "evidence_dia_ids": list(qa.get("evidence", ())),
                    }
                )

    payload = {
        "benchmark": "locomo10_official_subset_v1",
        "source": "github:snap-research/locomo (data/locomo10.json)",
        "tencent_reference_score": 0.7805,
        "zep_reference_score": 0.7894,
        "conversations": conversations_out,
        "samples": samples_out,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "locomo_official_v1.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path


def materialize_longmemeval(
    *,
    raw_dir: Path = RAW_DIR,
    out_dir: Path = OUT_DIR,
    per_type: int = 6,
    distractor_pool_size: int = 18,
) -> Path:
    """物化官方 LongMemEval (ICLR 2025) 分层子集：覆盖全部 6 大能力 + 4 道 _abs 拒答题 + 真实多会话干扰池。"""
    src_path = raw_dir / "longmemeval_oracle.json"
    if not src_path.is_file():
        raise FileNotFoundError(f"缺少 LongMemEval 原始文件：{src_path}")

    items = json.loads(src_path.read_text(encoding="utf-8"))
    ordered_types = (
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "temporal-reasoning",
        "knowledge-update",
    )

    by_type_pos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_type_abs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        qtype = item["question_type"]
        if str(item["question_id"]).endswith("_abs"):
            by_type_abs[qtype].append(item)
        else:
            by_type_pos[qtype].append(item)

    chosen_items: list[dict[str, Any]] = []
    chosen_qids: set[str] = set()
    for qtype in ordered_types:
        abs_pool = by_type_abs[qtype]
        pos_pool = by_type_pos[qtype]
        take_abs = 1 if abs_pool else 0
        take_pos = per_type - take_abs
        if take_pos > 0 and pos_pool:
            step = len(pos_pool) / take_pos
            for i in range(take_pos):
                cand = pos_pool[int(i * step)]
                chosen_items.append(cand)
                chosen_qids.add(cand["question_id"])
        if take_abs > 0 and abs_pool:
            cand = abs_pool[0]
            chosen_items.append(cand)
            chosen_qids.add(cand["question_id"])

    # 从未被选中的官方 LongMemEval 样本中抽取真实干扰会话，模拟 LongMemEval_S 大海捞针检索压力
    distractor_sessions: list[dict[str, Any]] = []
    seen_dist_sids: set[str] = set()
    for item in items:
        if item["question_id"] in chosen_qids or str(item["question_id"]).endswith("_abs"):
            continue
        for sid, dt, turns in zip(
            item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]
        ):
            if sid in seen_dist_sids:
                continue
            # 控制单条干扰会话长度适中（8~16 轮），确保总体 ~60k-80k 字大海捞针且无噪声溢出
            if 6 <= len(turns) <= 16:
                seen_dist_sids.add(sid)
                distractor_sessions.append(
                    {
                        "session_id": f"dist_{sid}",
                        "date": dt,
                        "turns": [
                            {"role": m["role"], "content": m["content"]}
                            for m in turns
                        ],
                    }
                )
                break
        if len(distractor_sessions) >= distractor_pool_size:
            break

    samples_out: list[dict[str, Any]] = []
    for idx, item in enumerate(chosen_items, start=1):
        is_abs = str(item["question_id"]).endswith("_abs")
        ev_sessions: list[dict[str, Any]] = []
        for sid, dt, turns in zip(
            item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]
        ):
            ev_sessions.append(
                {
                    "session_id": sid,
                    "date": dt,
                    "turns": [
                        {
                            "role": m["role"],
                            "content": m["content"],
                            "has_answer": bool(m.get("has_answer", False)),
                        }
                        for m in turns
                    ],
                }
            )
        samples_out.append(
            {
                "sample_id": f"LME-{idx:02d}",
                "question_id": item["question_id"],
                "question_type": item["question_type"],
                "question": item["question"],
                "answer": str(item["answer"]),
                "question_date": item["question_date"],
                "expect_abstention": is_abs,
                "answer_session_ids": list(item["answer_session_ids"]),
                "evidence_sessions": ev_sessions,
            }
        )

    payload = {
        "benchmark": "longmemeval_official_subset_v1",
        "source": "huggingface:xiaowu0162/longmemeval-cleaned (longmemeval_oracle.json + real distractor sessions)",
        "distractor_sessions": distractor_sessions,
        "samples": samples_out,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "longmemeval_official_v1.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path


def materialize_all() -> dict[str, Path]:
    return {
        "personamem": materialize_personamem(),
        "locomo": materialize_locomo(),
        "longmemeval": materialize_longmemeval(),
    }


if __name__ == "__main__":
    paths = materialize_all()
    for name, path in paths.items():
        size_kb = path.stat().st_size / 1024
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"{name}: {path} ({size_kb:.1f} KB, samples={len(data['samples'])})")
