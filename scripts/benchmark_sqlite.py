"""离线基准。只在临时目录建库，分别测追加一轮、反查快照、搜索历史和恢复会话。"""
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from agent.core.storage.sqlite.runtime_storage import RuntimeStorage
from agent.types.conversation import Message
from agent.types.memory.scope import IdentityScope
from agent.types.memory.source import TurnRecord


def measure(action, repeats=7):
    samples = []
    for i in range(repeats + 1):
        start = perf_counter()
        action(i)
        samples.append((perf_counter() - start) * 1000)
    return round(median(samples[1:]), 3)


def benchmark(path, size):
    store = RuntimeStorage.open(path)
    scope = IdentityScope(tenant_id="cli", user_id="benchmark")
    session = store.sessions.get_or_create("main", scope=scope)
    sid = session.session_id
    with store.db.write() as db:
        db.executemany(
            "INSERT INTO turns(turn_id,session_id,sequence_no,status,started_at,finished_at,"
            "user_message_id,environment_json) VALUES (?,?,?,'completed',?,?,?,?)",
            ((f"t{i}", sid, i, i, i, f"m{i*2}", json.dumps(
                {"snapshot_id": f"env{i}", "prompt": "x" * 1200})) for i in range(size)))
        db.executemany(
            "INSERT INTO messages(message_id,session_id,turn_id,seq_id,role,content_text,source_type,created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            ((f"m{i}", sid, f"t{i//2}", i, "assistant" if i % 2 else "user",
              "项目会议记录和详细说明" * 12 + ("松树编号" if i == 0 else str(i)),
              "assistant_authored" if i % 2 else "user_authored", i) for i in range(size * 2)))
    session = store.sessions.find("main")

    def append(i):
        identity = f"new{i}"
        msg = session.add_message(Message(turn_id=identity, content_text="下一步"))
        session.add_message(Message(role="assistant", turn_id=identity, content_text="完成"))
        store.sessions.commit_turn(session, TurnRecord(
            turn_id=identity, session_id=sid, user_message_id=msg.message_id,
            started_at=size+i, finished_at=size+i, status="completed"), scope=scope)

    def find_snapshot(i):
        key = f"env{size - 1 - i}"
        assert store.executions.get_environment(key)["snapshot_id"] == key

    def search(i):
        assert len(store.archive.search_message_candidates(scope, "松树编号", 5)) == 1

    def restore(i):
        assert store.sessions.find("main").message_count == session.message_count

    results = dict(turns=size, append_ms=measure(append), snapshot_ms=measure(find_snapshot),
                search_ms=measure(search), restore_ms=measure(restore, 3))
    store.db.close()
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        for size in (100, 12000):
            print(json.dumps(benchmark(Path(folder) / f"{size}.db", size)), flush=True)
