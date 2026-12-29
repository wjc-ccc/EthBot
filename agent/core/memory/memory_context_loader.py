"""Freeze Markdown and selected experience content once for the current turn."""
from __future__ import annotations
import inspect
import time
from pathlib import Path
from collections.abc import Callable, Iterable
from agent.core.storage.sqlite.markdown_documents import MarkdownDocuments
from agent.types.memory.document import MemoryManualError
from agent.types.memory.snapshot import (
    ExperienceEntry, LoadedDocument, MemoryDiagnostic, MemorySnapshot,
)
from agent.types.memory.layers import MemoryLayer
from agent.types.memory.scope import IdentityScope, is_personal_scope
from agent.types.memory.protocols import DocumentRegistry, ExperienceRetriever
from agent.types.memory.trace import MemoryRun
from agent.types.memory.context_loader import MemoryContextConfig
from agent.types.prompt import PromptConfig
from .memory_trace import MemoryRecorder, current_recorder, trace_operation


class MemoryContextLoader:
    """One freeze interface owns document loading, registration and automatic recall."""
    def __init__(self, root: str | Path, *, policy_paths: Iterable[str | Path] = (),
                 project_paths: Iterable[str | Path] = (), document_registry: DocumentRegistry | None = None,
                 documents: MarkdownDocuments | None = None, experience_retriever: ExperienceRetriever | None = None,
                 experience_limit: int | None = None, config: MemoryContextConfig | None = None,
                 prompt_config: PromptConfig | None = None, clock: Callable[[], float] = time.time):
        self.config = config or MemoryContextConfig()
        self.prompts = prompt_config or PromptConfig()
        self._documents = documents or MarkdownDocuments(root, policy_paths=policy_paths, project_paths=project_paths)
        self._registry = document_registry
        self._experience_retriever = experience_retriever
        self._experience_limit = self.config.experience_limit if experience_limit is None else experience_limit
        self._clock = clock

    def freeze(self, scope: IdentityScope, *, session_id: str, query: str = "", persist: bool = True) -> MemorySnapshot:
        recorder = current_recorder() or MemoryRecorder(MemoryRun(scope_key=scope.storage_key, name="memory.freeze"))
        with recorder.activate(), trace_operation("memory.freeze", inputs={"query": query}) as evidence:
            snapshot = self._freeze(scope, session_id=session_id, query=query, persist=persist)
            evidence["outputs"] = dict(document_count=len(snapshot.documents),
                pinned_count=len(snapshot.pinned_preferences),
                selected_count=len(snapshot.experience_entries),
                diagnostics=[d.model_dump(mode="json") for d in snapshot.diagnostics])
        return snapshot.model_copy(update={"trace_steps": recorder.snapshot().steps})

    def _freeze(self, scope, *, session_id, query, persist):
        loaded, diagnostics = [], []
        sources = [*((f"policy:{path.name}", MemoryLayer.POLICY, path) for path in self._documents.policy_paths),
            *((f"project:{path.name}", MemoryLayer.PROJECT, path) for path in self._documents.project_paths)]
        if is_personal_scope(scope):
            sources.append((f"user:{self._documents.config.manual_filename}", MemoryLayer.USER, None))
        for source, layer, path in sources:
            try:
                with trace_operation("markdown.read", inputs=dict(source=source, layer=layer.value,
                        path=str(path) if path is not None else None)) as evidence:
                    current = self._documents.read(scope, layer, path, persist=persist)
                    diagnostics.extend(current.diagnostics)
                    reference = "document:" + self._registry.register(current.snapshot) if persist and self._registry is not None else "file:" + current.snapshot.path
                    loaded.append(LoadedDocument(source=source, book=current.snapshot,
                        reference=reference if reference.startswith("document:") else None))
                    evidence.update(status="loaded" if current.snapshot.content.strip() else "skipped", outputs=dict(
                        source_ref=reference, source_version=current.snapshot.content_hash, content=current.snapshot.content,
                        diagnostics=[d.model_dump(mode="json") for d in current.diagnostics],
                        fallback="last_valid_content" if current.diagnostics else None,
                        reason=None if current.snapshot.content.strip() else "empty_content"))
            except (OSError, UnicodeError, MemoryManualError) as exc:
                diagnostics.append(MemoryDiagnostic(code="memory_document_unreadable", message=f"{source}: {exc!r}"))

        pinned: list[ExperienceEntry] = []
        with trace_operation("memory.pinned_preferences", inputs=dict(
            limit=self.config.pinned_preference_limit,
            max_chars=self.config.pinned_preference_max_chars,
        )) as evidence:
            if (
                self._experience_retriever is None
                or not hasattr(self._experience_retriever, "pinned_preferences")
                or not is_personal_scope(scope)
                or self.config.pinned_preference_limit <= 0
                or self.config.pinned_preference_max_chars <= 0
            ):
                pinned_hits = ()
                evidence.update(
                    status="skipped",
                    outputs=dict(
                        reason="disabled" if self.config.pinned_preference_limit <= 0 or self.config.pinned_preference_max_chars <= 0 else "retriever_unavailable",
                        selected=[],
                    ),
                )
            else:
                try:
                    pinned_fn = self._experience_retriever.pinned_preferences
                    kwargs = dict(
                        limit=self.config.pinned_preference_limit,
                        max_chars=self.config.pinned_preference_max_chars,
                    )
                    if "note" in inspect.signature(pinned_fn).parameters:
                        kwargs["note"] = self.prompts.memory_preferences_note
                    pinned_hits = pinned_fn(scope, **kwargs)
                except Exception as exc:
                    pinned_hits = ()
                    evidence.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    diagnostics.append(MemoryDiagnostic(code="memory_pinned_failed", message=str(exc)))
            for hit in pinned_hits:
                pinned.append(
                    ExperienceEntry(
                        reference=hit.reference,
                        match_reason=hit.match_reason,
                        content=hit.content or hit.snippet,
                        kind=hit.kind or "stable_preference",
                        card_id=hit.card_id,
                        revision=hit.revision,
                    )
                )
            evidence["outputs"]["selected"] = [
                dict(
                    source_ref=entry.reference,
                    source_version=str(entry.revision) if entry.card_id and entry.revision else None,
                    content=entry.render(),
                )
                for entry in pinned
            ]

        pinned_ids = tuple(entry.card_id for entry in pinned if entry.card_id)
        selected = []
        with trace_operation("memory.recall", inputs=dict(query=query, limit=self._experience_limit)) as evidence:
            if self._experience_retriever is None or not query.strip():
                hits = ()
                evidence.update(status="skipped", outputs=dict(reason="empty_query" if not query.strip() else "retriever_unavailable", candidates=[], episode_candidates=[]))
            else:
                try:
                    query_vector = (
                        self._experience_retriever.embed_query(query)
                        if hasattr(self._experience_retriever, "embed_query")
                        else None
                    )
                    if hasattr(self._experience_retriever, "recall_hierarchical"):
                        hits, candidates, episode_hits, episode_candidates, terms, stage6_meta = (
                            self._experience_retriever.recall_hierarchical(
                                scope,
                                query,
                                limit=self._experience_limit,
                                episode_limit=self.config.episode_limit,
                                episode_max_chars=self.config.episode_max_chars,
                                exclude_card_ids=pinned_ids,
                                exclude_session_id=session_id,
                                query_vector=query_vector,
                            )
                        )
                    else:
                        if hasattr(self._experience_retriever, "recall_with_trace"):
                            recall_fn = self._experience_retriever.recall_with_trace
                            sig_params = inspect.signature(recall_fn).parameters
                            kwargs = dict(limit=self._experience_limit)
                            if "exclude_card_ids" in sig_params:
                                kwargs["exclude_card_ids"] = pinned_ids
                            if "query_vector" in sig_params:
                                kwargs["query_vector"] = query_vector
                            hits, candidates, terms = recall_fn(scope, query, **kwargs)
                        else:
                            from .retrieval_terms import _terms
                            recall_fn = self._experience_retriever.recall
                            kwargs = dict(limit=self._experience_limit)
                            if "exclude_card_ids" in inspect.signature(recall_fn).parameters:
                                kwargs["exclude_card_ids"] = pinned_ids
                            hits = recall_fn(scope, query, **kwargs)
                            candidates, terms = [], _terms(query)

                        episode_hits = ()
                        episode_candidates = []
                        stage6_meta = {"enabled": False, "mode": "baseline_passthrough", "input_candidates": 0, "output_candidates": 0, "rerank_changes": 0}
                        if (
                            is_personal_scope(scope)
                            and self.config.episode_limit > 0
                            and self.config.episode_max_chars > 0
                            and hasattr(self._experience_retriever, "recall_episodes_with_trace")
                        ):
                            covered_msg_ids = tuple(
                                ref.partition(":")[2]
                                for h in hits
                                for ref in getattr(h, "evidence_refs", ())
                                if ref.startswith("message:")
                            )
                            ep_fn = self._experience_retriever.recall_episodes_with_trace
                            ep_hits, episode_candidates, stage6_meta = ep_fn(
                                scope,
                                query,
                                limit=self.config.episode_limit,
                                max_chars=self.config.episode_max_chars,
                                exclude_session_id=session_id,
                                covered_message_ids=covered_msg_ids,
                                query_vector=query_vector,
                            )
                            episode_hits = ep_hits

                    all_hits = (*hits, *episode_hits)
                    evidence["outputs"] = dict(
                        terms=list(terms),
                        candidates=[
                            dict(c, source_ref="card:" + c["card_id"], source_version=str(c["revision"]))
                            for c in candidates
                        ],
                        episode_candidates=episode_candidates,
                        stage6=stage6_meta,
                    )
                    hits = all_hits
                except Exception as exc:
                    hits = ()
                    evidence.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    diagnostics.append(MemoryDiagnostic(code="memory_recall_failed", message=str(exc)))
            for hit in hits:
                entry = ExperienceEntry(reference=hit.reference, match_reason=hit.match_reason, content=hit.content or hit.snippet,
                    kind=hit.kind or "reusable_experience", card_id=hit.card_id, revision=hit.revision)
                selected.append(entry)
            versions = {entry.reference: str(entry.revision) for entry in selected if entry.card_id and entry.revision}
            evidence["outputs"]["selected"] = [dict(source_ref=entry.reference,
                source_version=versions.get(entry.reference), content=entry.render()) for entry in selected]
        digest = None
        if (
            self._experience_retriever is not None
            and is_personal_scope(scope)
            and hasattr(self._experience_retriever, "read_digest")
        ):
            try:
                digest = self._experience_retriever.read_digest(scope)
            except Exception as exc:
                diagnostics.append(MemoryDiagnostic(code="memory_digest_failed", message=str(exc)))
        return MemorySnapshot(scope=scope, session_id=session_id, documents=tuple(loaded),
            pinned_preferences=tuple(pinned), digest=digest, experience_entries=tuple(selected), built_at=self._clock(),
            diagnostics=tuple(diagnostics), prompts=self.prompts)
