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
            snapshot, entered_context = self._freeze(scope, session_id=session_id, query=query, persist=persist)
            digest_text = (snapshot.digest or "").strip()
            evidence["outputs"] = dict(
                document_count=len(snapshot.documents),
                pinned_count=len(snapshot.pinned_preferences),
                has_digest=bool(digest_text),
                digest_chars=len(digest_text),
                selected_count=len(snapshot.experience_entries),
                entered_context=entered_context,
                diagnostics=[d.model_dump(mode="json") for d in snapshot.diagnostics],
            )
        return snapshot.model_copy(update={"trace_steps": recorder.snapshot().steps})

    def _freeze(self, scope, *, session_id, query, persist):
        from .memory_recall_funnel import build_entered_context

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

        digest = None
        with trace_operation("memory.digest", inputs=dict(scope_key=scope.storage_key)) as digest_ev:
            if (
                self._experience_retriever is None
                or not is_personal_scope(scope)
                or not hasattr(self._experience_retriever, "read_digest")
            ):
                digest_ev.update(status="skipped", outputs=dict(reason="retriever_unavailable", has_digest=False, char_count=0))
            else:
                try:
                    digest = self._experience_retriever.read_digest(scope)
                    digest_clean = (digest or "").strip()
                    digest_ev.update(
                        status="loaded" if digest_clean else "skipped",
                        outputs=dict(
                            source_ref="digest:l2" if digest_clean else None,
                            has_digest=bool(digest_clean),
                            char_count=len(digest_clean),
                            reason=None if digest_clean else "empty_digest",
                        ),
                    )
                except Exception as exc:
                    digest = None
                    digest_ev.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    diagnostics.append(MemoryDiagnostic(code="memory_digest_failed", message=str(exc)))

        loaded_doc_count = sum(1 for doc in loaded if doc.book.content.strip())
        digest_clean = (digest or "").strip()
        pinned_ids = tuple(entry.card_id for entry in pinned if entry.card_id)
        selected = []
        recall_funnel = None
        with trace_operation("memory.recall", inputs=dict(query=query, limit=self._experience_limit)) as evidence:
            if self._experience_retriever is None:
                hits = ()
                evidence.update(
                    status="skipped",
                    outputs=dict(reason="retriever_unavailable", candidates=[], episode_candidates=[]),
                )
            elif not query.strip():
                hits = ()
                outputs = dict(reason="empty_query", candidates=[], episode_candidates=[])
                if hasattr(self._experience_retriever, "recall_hierarchical"):
                    try:
                        _, _, _, _, terms, stage6_meta = self._experience_retriever.recall_hierarchical(
                            scope,
                            query,
                            limit=self._experience_limit,
                            episode_limit=self.config.episode_limit,
                            episode_max_chars=self.config.episode_max_chars,
                            exclude_card_ids=pinned_ids,
                            exclude_session_id=session_id,
                            query_vector=None,
                        )
                        stage6_clean = dict(stage6_meta) if isinstance(stage6_meta, dict) else {}
                        recall_funnel = stage6_clean.pop("recall_funnel", None)
                        all_cards_inv = stage6_clean.pop("all_cards", None)
                        all_ep_summary = stage6_clean.pop("all_episodes_summary", None)
                        if isinstance(recall_funnel, dict) and recall_funnel.get("stages"):
                            s8_meta = recall_funnel["stages"][-1].setdefault("metadata", {})
                            s8_meta.update(
                                pinned_preferences_count=len(pinned),
                                has_l2_digest=bool(digest_clean),
                                l2_digest_chars=len(digest_clean),
                                documents_count=loaded_doc_count,
                            )
                        outputs.update(
                            terms=list(terms),
                            stage6=stage6_clean,
                            recall_funnel=recall_funnel,
                            all_cards=all_cards_inv,
                            all_episodes_summary=all_ep_summary,
                        )
                    except Exception as exc:
                        diagnostics.append(MemoryDiagnostic(code="memory_recall_failed", message=str(exc)))
                evidence.update(status="skipped", outputs=outputs)
            else:
                try:
                    query_vector = (
                        self._experience_retriever.embed_query(query)
                        if hasattr(self._experience_retriever, "embed_query")
                        else None
                    )
                    all_cards_inv = None
                    all_ep_summary = None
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
                        if isinstance(stage6_meta, dict):
                            stage6_meta = dict(stage6_meta)
                            recall_funnel = stage6_meta.pop("recall_funnel", None)
                            all_cards_inv = stage6_meta.pop("all_cards", None)
                            all_ep_summary = stage6_meta.pop("all_episodes_summary", None)
                            if isinstance(recall_funnel, dict) and recall_funnel.get("stages"):
                                s8_meta = recall_funnel["stages"][-1].setdefault("metadata", {})
                                s8_meta.update(
                                    pinned_preferences_count=len(pinned),
                                    has_l2_digest=bool(digest_clean),
                                    l2_digest_chars=len(digest_clean),
                                    documents_count=loaded_doc_count,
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
                    out = dict(
                        terms=list(terms),
                        candidates=[
                            dict(c, source_ref="card:" + c["card_id"], source_version=str(c["revision"]))
                            for c in candidates
                        ],
                        episode_candidates=episode_candidates,
                        stage6=stage6_meta,
                    )
                    if recall_funnel is not None:
                        out["recall_funnel"] = recall_funnel
                    if all_cards_inv is not None:
                        out["all_cards"] = all_cards_inv
                    if all_ep_summary is not None:
                        out["all_episodes_summary"] = all_ep_summary
                    evidence["outputs"] = out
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

        snapshot = MemorySnapshot(scope=scope, session_id=session_id, documents=tuple(loaded),
            pinned_preferences=tuple(pinned), digest=digest, experience_entries=tuple(selected), built_at=self._clock(),
            diagnostics=tuple(diagnostics), prompts=self.prompts)
        entered_context = build_entered_context(
            documents=snapshot.documents,
            pinned_preferences=snapshot.pinned_preferences,
            digest=snapshot.digest,
            digest_rendered=snapshot.render_digest(),
            experience_entries=snapshot.experience_entries,
            recall_funnel=recall_funnel,
        )
        return snapshot, entered_context
