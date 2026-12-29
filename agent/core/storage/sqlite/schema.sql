CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    session_key TEXT NOT NULL,
    is_current INTEGER NOT NULL DEFAULT 1 CHECK(is_current IN (0,1)),
    scope_key TEXT NOT NULL,
    channel TEXT NOT NULL,
    last_active_at INTEGER NOT NULL,
    organization_id TEXT,
    tenant_id TEXT,
    user_id TEXT,
    project_id TEXT,
    author_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    created_at INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL DEFAULT 0,
    last_input_tokens INTEGER
);

CREATE TABLE IF NOT EXISTS turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    sequence_no INTEGER NOT NULL,
    status TEXT NOT NULL,
    started_at INTEGER NOT NULL,
    finished_at INTEGER NOT NULL,
    input_token_count INTEGER,
    output_token_count INTEGER,
    error_text TEXT,
    environment_json TEXT CHECK(environment_json IS NULL OR json_valid(environment_json)),
    memory_pending INTEGER NOT NULL DEFAULT 0 CHECK(memory_pending IN (0,1)),
    user_message_id TEXT NOT NULL DEFAULT '',
    UNIQUE(session_id,sequence_no)
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    turn_id TEXT REFERENCES turns(turn_id),
    seq_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content_text TEXT NOT NULL,
    source_type TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    author_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'completed',
    iteration INTEGER,
    finish_reason TEXT,
    tool_call_id TEXT,
    UNIQUE(session_id,seq_id)
);

CREATE TABLE IF NOT EXISTS audit_events (
    audit_id TEXT PRIMARY KEY,
    actor TEXT NOT NULL,
    operation TEXT NOT NULL,
    target TEXT NOT NULL,
    turn_id TEXT,
    scope_key TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    payload_json TEXT NOT NULL CHECK(json_valid(payload_json))
);

CREATE TABLE IF NOT EXISTS skill_versions (
    name TEXT NOT NULL,
    source TEXT NOT NULL CHECK(source IN ('user','system')),
    revision INTEGER NOT NULL CHECK(revision>=1),
    description TEXT NOT NULL,
    body TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (name, revision)
);

CREATE TABLE IF NOT EXISTS memory_cards (
    card_id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('profile','stable_preference','ongoing_fact','reusable_experience')),
    slot_key TEXT,
    payload_json TEXT NOT NULL CHECK(json_valid(payload_json)),
    keywords_json TEXT NOT NULL CHECK(json_valid(keywords_json)),
    source_refs_json TEXT NOT NULL CHECK(json_valid(source_refs_json)),
    status TEXT NOT NULL CHECK(status IN ('active','disabled','superseded','deleted')),
    revision INTEGER NOT NULL CHECK(revision>=1),
    updated_at INTEGER NOT NULL,
    used_count INTEGER NOT NULL DEFAULT 0 CHECK(used_count>=0),
    judge_count INTEGER NOT NULL DEFAULT 0 CHECK(judge_count>=0 AND judge_count<=used_count),
    effective_count INTEGER NOT NULL DEFAULT 0 CHECK(effective_count>=0 AND effective_count<=judge_count),
    helpful_count INTEGER NOT NULL DEFAULT 0 CHECK(helpful_count>=0 AND helpful_count<=effective_count),
    harmful_count INTEGER NOT NULL DEFAULT 0 CHECK(harmful_count>=0 AND helpful_count+harmful_count<=effective_count),
    embedding_json TEXT CHECK(embedding_json IS NULL OR json_valid(embedding_json)),
    CHECK((kind='reusable_experience' AND slot_key IS NULL) OR (kind<>'reusable_experience' AND slot_key IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS memory_jobs (
    job_id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    job_type TEXT NOT NULL CHECK(job_type IN ('extract','reflection')),
    status TEXT NOT NULL CHECK(status IN ('pending','running','completed','failed')),
    input_json TEXT NOT NULL CHECK(json_valid(input_json)),
    result_json TEXT CHECK(result_json IS NULL OR json_valid(result_json)),
    attempt_count INTEGER NOT NULL DEFAULT 0,
    available_at INTEGER NOT NULL,
    claim_token TEXT,
    lease_expires_at INTEGER,
    created_at INTEGER NOT NULL,
    completed_at INTEGER,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS session_anchors (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id),
    anchor_id TEXT NOT NULL CHECK(length(anchor_id)>0),
    version INTEGER NOT NULL CHECK(version=2),
    covered_start_seq INTEGER NOT NULL CHECK(covered_start_seq>=0),
    covered_end_seq INTEGER NOT NULL CHECK(covered_end_seq>=0),
    covered_start_message_id TEXT NOT NULL CHECK(length(covered_start_message_id)>0),
    covered_end_message_id TEXT NOT NULL CHECK(length(covered_end_message_id)>0),
    covered_turn_count INTEGER NOT NULL CHECK(covered_turn_count>=1),
    source_digest TEXT NOT NULL CHECK(length(source_digest)>0),
    facts_json TEXT NOT NULL CHECK(json_valid(facts_json))
);

CREATE TABLE IF NOT EXISTS admission_verdicts (
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    message_id TEXT NOT NULL CHECK(length(message_id)>0),
    tool_call_id TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL CHECK(action IN ('keep','trim','defer')),
    score REAL NOT NULL CHECK(score BETWEEN 0 AND 1),
    source TEXT NOT NULL CHECK(source IN ('rule','judge','prior')),
    reason TEXT NOT NULL DEFAULT '',
    kind TEXT,
    still_needed REAL,
    missed INTEGER NOT NULL DEFAULT 0 CHECK(missed IN (0,1)),
    PRIMARY KEY(session_id,message_id)
);

CREATE TABLE IF NOT EXISTS memory_documents (
    document_id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    user_id TEXT,
    type TEXT NOT NULL,
    path TEXT,
    content_hash TEXT NOT NULL,
    last_loaded_at INTEGER,
    UNIQUE(scope_key,type,path)
);

CREATE TABLE IF NOT EXISTS memory_document_versions (
    document_id TEXT NOT NULL REFERENCES memory_documents(document_id),
    revision INTEGER NOT NULL CHECK(revision > 0),
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    source_ref TEXT,
    created_at INTEGER NOT NULL,
    PRIMARY KEY(document_id,revision)
);

CREATE TABLE IF NOT EXISTS memory_traces (
    trace_id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL UNIQUE REFERENCES turns(turn_id),
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    scope_key TEXT NOT NULL,
    started_at INTEGER NOT NULL,
    finished_at INTEGER NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_runs (
    run_id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    name TEXT NOT NULL,
    started_at INTEGER NOT NULL,
    finished_at INTEGER,
    status TEXT NOT NULL,
    run_json TEXT NOT NULL CHECK(json_valid(run_json))
);

CREATE TABLE IF NOT EXISTS memory_trace_run_links (
    trace_id TEXT NOT NULL REFERENCES memory_traces(trace_id),
    run_id TEXT NOT NULL REFERENCES memory_runs(run_id),
    source_refs_json TEXT NOT NULL CHECK(json_valid(source_refs_json)),
    PRIMARY KEY(trace_id, run_id)
);

CREATE TABLE IF NOT EXISTS tool_calls (
    tool_call_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    turn_id TEXT REFERENCES turns(turn_id),
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    provider_tool_call_id TEXT,
    readback_reference TEXT,
    error_text TEXT,
    effect_state TEXT,
    finished_at INTEGER,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    arguments_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(arguments_json)),
    result_json TEXT CHECK(result_json IS NULL OR json_valid(result_json))
);

CREATE TABLE IF NOT EXISTS message_attachments (
    message_id TEXT NOT NULL REFERENCES messages(message_id),
    ordinal INTEGER NOT NULL,
    type TEXT NOT NULL,
    path TEXT,
    file_name TEXT,
    mime_type TEXT,
    size_bytes INTEGER,
    PRIMARY KEY(message_id,ordinal)
);

CREATE TABLE IF NOT EXISTS perception_traces (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT,
    turn_id TEXT NOT NULL UNIQUE,
    created_at INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    build_count INTEGER NOT NULL DEFAULT 0,
    build_duration_ms INTEGER NOT NULL DEFAULT 0,
    trigger_input_tokens INTEGER,
    compression_trigger_tokens INTEGER,
    admission_projected_count INTEGER NOT NULL DEFAULT 0,
    protected_error_missing_count INTEGER NOT NULL DEFAULT 0,
    anchor_status TEXT NOT NULL DEFAULT 'not_needed',
    anchor_covered_turns INTEGER NOT NULL DEFAULT 0,
    anchor_builder_attempts INTEGER NOT NULL DEFAULT 0,
    anchor_error_code TEXT,
    admission_mode TEXT NOT NULL DEFAULT 'off',
    admission_candidates INTEGER NOT NULL DEFAULT 0,
    admission_judged_count INTEGER NOT NULL DEFAULT 0,
    admission_judge_failures INTEGER NOT NULL DEFAULT 0,
    admission_judge_latency_ms INTEGER NOT NULL DEFAULT 0,
    admission_rule_count INTEGER NOT NULL DEFAULT 0,
    admission_trimmed_count INTEGER NOT NULL DEFAULT 0,
    admission_deferred_count INTEGER NOT NULL DEFAULT 0,
    admission_missed_count INTEGER NOT NULL DEFAULT 0,
    input_token_count INTEGER,
    output_token_count INTEGER,
    cache_hit_rate REAL,
    readback_miss_rate REAL,
    anchor_input_tokens INTEGER,
    anchor_output_tokens INTEGER,
    builds_json TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(builds_json) AND json_type(builds_json)='array'),
    request_contexts_json TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(request_contexts_json) AND json_type(request_contexts_json)='array')
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_sessions_current ON sessions(session_key) WHERE is_current=1;

CREATE INDEX IF NOT EXISTS idx_sessions_scope ON sessions(scope_key,last_active_at);

CREATE INDEX IF NOT EXISTS idx_messages_turn ON messages(turn_id,seq_id);

CREATE INDEX IF NOT EXISTS idx_memory_cards_scope ON memory_cards(scope_key,status,kind);

CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_active_slot ON memory_cards(scope_key,slot_key) WHERE status='active' AND slot_key IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_memory_jobs_ready ON memory_jobs(job_type,status,available_at);

CREATE INDEX IF NOT EXISTS idx_memory_jobs_scope ON memory_jobs(scope_key,job_type,status);

CREATE INDEX IF NOT EXISTS memory_traces_session_time ON memory_traces(session_id, started_at DESC);

CREATE INDEX IF NOT EXISTS memory_runs_time ON memory_runs(started_at DESC);

CREATE INDEX IF NOT EXISTS memory_trace_links_run ON memory_trace_run_links(run_id);

CREATE INDEX IF NOT EXISTS idx_tools_turn ON tool_calls(turn_id, created_at);

CREATE INDEX IF NOT EXISTS idx_memory_pending_turns ON turns(memory_pending,finished_at);

CREATE INDEX IF NOT EXISTS perception_traces_session_time ON perception_traces(session_id,created_at DESC);

CREATE INDEX IF NOT EXISTS perception_traces_time ON perception_traces(created_at DESC);

-- 即时写入先登记再调用。这里只保存防重信息，完整调用保存在 tool_calls。
CREATE TABLE IF NOT EXISTS action_writes (
    call_id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    provider_id TEXT,
    tool_name TEXT NOT NULL,
    args_digest TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('unknown', 'succeeded', 'failed')),
    UNIQUE (scope_key, turn_id, provider_id),
    UNIQUE (scope_key, turn_id, tool_name, args_digest)
);

CREATE INDEX IF NOT EXISTS unresolved_writes ON action_writes(scope_key, tool_name, args_digest)
    WHERE status='unknown';

-- 按编号查快照只走索引，避免逐条解析所有轮次的环境 JSON。
CREATE INDEX IF NOT EXISTS idx_environment_snapshot ON turns(json_extract(environment_json, '$.snapshot_id'));
CREATE INDEX IF NOT EXISTS idx_tools_session ON tool_calls(session_id, created_at, tool_call_id);
CREATE INDEX IF NOT EXISTS idx_turns_finished ON turns(session_id, finished_at);
CREATE INDEX IF NOT EXISTS idx_pending_session ON turns(session_id, finished_at, turn_id) WHERE memory_pending=1;
CREATE INDEX IF NOT EXISTS idx_job_expiry ON memory_jobs(lease_expires_at) WHERE status='running';
CREATE INDEX IF NOT EXISTS idx_job_reflection ON memory_jobs(
    json_extract(input_json, '$.card_id'), json_extract(input_json, '$.card_revision'),
    json_extract(input_json, '$.model_key')
) WHERE job_type='reflection';

CREATE TABLE IF NOT EXISTS memory_episodes (
    episode_id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    session_id TEXT NOT NULL REFERENCES sessions(session_id),
    turn_id TEXT NOT NULL UNIQUE REFERENCES turns(turn_id),
    user_message_id TEXT NOT NULL,
    source_message_ids_json TEXT NOT NULL CHECK(json_valid(source_message_ids_json)),
    occurred_at INTEGER NOT NULL,
    search_text TEXT NOT NULL,
    display_text TEXT NOT NULL,
    embedding_json TEXT CHECK(embedding_json IS NULL OR json_valid(embedding_json)),
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_episodes_scope ON memory_episodes(scope_key, occurred_at DESC);

CREATE TABLE IF NOT EXISTS memory_digests (
    scope_key TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    source_card_count INTEGER NOT NULL DEFAULT 0,
    source_fingerprint TEXT NOT NULL DEFAULT '',
    revision INTEGER NOT NULL DEFAULT 1,
    updated_at INTEGER NOT NULL
);


