"""SQLite schema and additive column upgrades."""

from __future__ import annotations

import sqlite3


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    cursor = conn.execute(f"PRAGMA table_info({table});")
    columns = {row[1] for row in cursor.fetchall()}
    if column not in columns:
        conn.execute(ddl)


def initialize_schema(conn: sqlite3.Connection, default_preferences: str) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            description TEXT NULL,
            color TEXT NULL,
            preferences_json TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS token_usage_events (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            profile_id INTEGER NULL,
            session_id TEXT NULL,
            model TEXT NOT NULL,
            tool TEXT NOT NULL,
            input_tokens INTEGER NULL,
            output_tokens INTEGER NULL,
            cached_tokens INTEGER NULL,
            thinking_tokens INTEGER NULL,
            context_limit INTEGER NULL,
            source TEXT NOT NULL DEFAULT 'ollama'
        );
        CREATE INDEX IF NOT EXISTS idx_token_usage_scope_date
        ON token_usage_events(profile_id, session_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_token_usage_session_date
        ON token_usage_events(session_id, created_at);

        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            profile_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            model_name TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'free',
            criteria_json TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            reasoning TEXT NULL,
            status TEXT NOT NULL DEFAULT 'completed',
            model TEXT NULL,
            updated_at DATETIME NOT NULL,
            error TEXT NULL,
            generation_started_at DATETIME NULL,
            generation_finished_at DATETIME NULL,
            is_partial INTEGER NOT NULL DEFAULT 0,
            task_id TEXT NULL,
            created_at DATETIME NOT NULL,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created
        ON chat_messages (session_id, created_at);

        CREATE TABLE IF NOT EXISTS chat_attachments (
            id TEXT PRIMARY KEY,
            profile_id INTEGER NOT NULL,
            session_id TEXT NULL,
            message_id INTEGER NULL,
            task_id TEXT NULL,
            status TEXT NOT NULL DEFAULT 'temporary',
            mime_type TEXT NOT NULL,
            original_name TEXT NOT NULL,
            storage_path TEXT NOT NULL,
            thumbnail_path TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            sha256 TEXT NULL,
            error TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE,
            FOREIGN KEY (message_id) REFERENCES chat_messages(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_chat_attachments_profile_created
        ON chat_attachments (profile_id, created_at);

        CREATE INDEX IF NOT EXISTS idx_chat_attachments_session
        ON chat_attachments (session_id, created_at);

        CREATE INDEX IF NOT EXISTS idx_chat_attachments_message
        ON chat_attachments (message_id);

        CREATE INDEX IF NOT EXISTS idx_chat_attachments_task
        ON chat_attachments (task_id);

        CREATE INDEX IF NOT EXISTS idx_chat_attachments_status
        ON chat_attachments (profile_id, status, updated_at);

        CREATE TABLE IF NOT EXISTS transcripts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id INTEGER NOT NULL,
            session_id TEXT NULL,
            name TEXT NOT NULL,
            source_path TEXT NULL,
            content TEXT NOT NULL,
            summary TEXT NULL,
            structured_json TEXT NULL,
            latest_pipeline_run_id INTEGER NULL,
            language TEXT NULL,
            timeline_json TEXT NULL,
            labels_json TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS model_settings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id INTEGER NOT NULL,
            model_name TEXT NOT NULL,
            temperature REAL NULL,
            max_tokens INTEGER NULL,
            output_tokens INTEGER NULL,
            thinking_tokens INTEGER NULL,
            num_ctx INTEGER NULL,
            mem_turns INTEGER NULL,
            ollama_keep_alive TEXT NULL,
            ollama_think TEXT NULL,
            pipeline_enabled INTEGER NULL,
            summary_memory_enabled INTEGER NULL,
            rag_enabled INTEGER NULL,
            default_pipeline_preset TEXT NULL,
            max_transcript_chars INTEGER NULL,
            max_context_chars INTEGER NULL,
            summary_memory_limit INTEGER NULL,
            rag_top_k INTEGER NULL,
            rag_max_context_chars INTEGER NULL,
            pipeline_json TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            UNIQUE(profile_id, model_name),
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at DATETIME NOT NULL
        );

        CREATE TABLE IF NOT EXISTS transcript_pipeline_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transcript_id INTEGER NOT NULL,
            profile_id INTEGER NOT NULL,
            session_id TEXT NULL,
            preset TEXT NOT NULL,
            action TEXT NOT NULL,
            raw_transcript TEXT NOT NULL,
            cleaned_transcript TEXT NULL,
            segments_json TEXT NULL,
            speaker_mapping_json TEXT NULL,
            speaker_overrides_json TEXT NULL,
            structured_json TEXT NULL,
            summary TEXT NULL,
            stage_timings_json TEXT NULL,
            warnings_json TEXT NULL,
            used_settings_json TEXT NULL,
            debug_json TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (transcript_id) REFERENCES transcripts(id) ON DELETE CASCADE,
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE SET NULL
        );

        CREATE INDEX IF NOT EXISTS idx_pipeline_runs_transcript_created
        ON transcript_pipeline_runs (transcript_id, created_at);

        CREATE TABLE IF NOT EXISTS session_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id INTEGER NOT NULL,
            session_id TEXT NULL,
            source_type TEXT NOT NULL,
            source_id TEXT NULL,
            summary TEXT NOT NULL,
            structured_json TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_session_summaries_session_created
        ON session_summaries (session_id, created_at);

        CREATE TABLE IF NOT EXISTS source_documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id INTEGER NOT NULL,
            session_id TEXT NULL,
            source_type TEXT NOT NULL,
            source_id TEXT NULL,
            title TEXT NULL,
            content TEXT NULL,
            metadata_json TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS document_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            profile_id INTEGER NOT NULL,
            session_id TEXT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            metadata_json TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (document_id) REFERENCES source_documents(id) ON DELETE CASCADE,
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS document_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chunk_id INTEGER NOT NULL,
            profile_id INTEGER NOT NULL,
            embedding_model TEXT NOT NULL,
            embedding_json TEXT NULL,
            metadata_json TEXT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (chunk_id) REFERENCES document_chunks(id) ON DELETE CASCADE,
            FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_source_documents_profile_source
        ON source_documents (profile_id, source_type, source_id);

        CREATE INDEX IF NOT EXISTS idx_document_chunks_profile
        ON document_chunks (profile_id, document_id, chunk_index);

        CREATE INDEX IF NOT EXISTS idx_document_embeddings_chunk_model
        ON document_embeddings (chunk_id, embedding_model);

        CREATE INDEX IF NOT EXISTS idx_document_embeddings_profile_model
        ON document_embeddings (profile_id, embedding_model);
        """
    )
    _ensure_column(
        conn,
        "chat_sessions",
        "role",
        "ALTER TABLE chat_sessions ADD COLUMN role TEXT NOT NULL DEFAULT 'free';",
    )
    _ensure_column(
        conn,
        "chat_messages",
        "status",
        "ALTER TABLE chat_messages ADD COLUMN status TEXT NOT NULL DEFAULT 'completed';",
    )
    _ensure_column(
        conn, "chat_messages", "model", "ALTER TABLE chat_messages ADD COLUMN model TEXT NULL;"
    )
    _ensure_column(
        conn,
        "chat_messages",
        "updated_at",
        "ALTER TABLE chat_messages ADD COLUMN updated_at DATETIME NULL;",
    )
    _ensure_column(
        conn, "chat_messages", "error", "ALTER TABLE chat_messages ADD COLUMN error TEXT NULL;"
    )
    _ensure_column(
        conn,
        "chat_messages",
        "generation_started_at",
        "ALTER TABLE chat_messages ADD COLUMN generation_started_at DATETIME NULL;",
    )
    _ensure_column(
        conn,
        "chat_messages",
        "generation_finished_at",
        "ALTER TABLE chat_messages ADD COLUMN generation_finished_at DATETIME NULL;",
    )
    _ensure_column(
        conn,
        "chat_messages",
        "is_partial",
        "ALTER TABLE chat_messages ADD COLUMN is_partial INTEGER NOT NULL DEFAULT 0;",
    )
    _ensure_column(
        conn, "chat_messages", "task_id", "ALTER TABLE chat_messages ADD COLUMN task_id TEXT NULL;"
    )
    _ensure_column(
        conn,
        "chat_messages",
        "reasoning",
        "ALTER TABLE chat_messages ADD COLUMN reasoning TEXT NULL;",
    )
    _ensure_column(
        conn,
        "profiles",
        "preferences_json",
        "ALTER TABLE profiles ADD COLUMN preferences_json TEXT NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "pipeline_enabled",
        "ALTER TABLE model_settings ADD COLUMN pipeline_enabled INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "ollama_keep_alive",
        "ALTER TABLE model_settings ADD COLUMN ollama_keep_alive TEXT NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "ollama_think",
        "ALTER TABLE model_settings ADD COLUMN ollama_think TEXT NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "output_tokens",
        "ALTER TABLE model_settings ADD COLUMN output_tokens INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "thinking_tokens",
        "ALTER TABLE model_settings ADD COLUMN thinking_tokens INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "summary_memory_enabled",
        "ALTER TABLE model_settings ADD COLUMN summary_memory_enabled INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "rag_enabled",
        "ALTER TABLE model_settings ADD COLUMN rag_enabled INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "default_pipeline_preset",
        "ALTER TABLE model_settings ADD COLUMN default_pipeline_preset TEXT NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "max_transcript_chars",
        "ALTER TABLE model_settings ADD COLUMN max_transcript_chars INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "max_context_chars",
        "ALTER TABLE model_settings ADD COLUMN max_context_chars INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "summary_memory_limit",
        "ALTER TABLE model_settings ADD COLUMN summary_memory_limit INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "rag_top_k",
        "ALTER TABLE model_settings ADD COLUMN rag_top_k INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "rag_max_context_chars",
        "ALTER TABLE model_settings ADD COLUMN rag_max_context_chars INTEGER NULL;",
    )
    _ensure_column(
        conn,
        "model_settings",
        "pipeline_json",
        "ALTER TABLE model_settings ADD COLUMN pipeline_json TEXT NULL;",
    )
    _ensure_column(
        conn, "transcripts", "summary", "ALTER TABLE transcripts ADD COLUMN summary TEXT NULL;"
    )
    _ensure_column(
        conn,
        "transcripts",
        "structured_json",
        "ALTER TABLE transcripts ADD COLUMN structured_json TEXT NULL;",
    )
    _ensure_column(
        conn,
        "transcripts",
        "latest_pipeline_run_id",
        "ALTER TABLE transcripts ADD COLUMN latest_pipeline_run_id INTEGER NULL;",
    )
    conn.execute(
        "UPDATE chat_messages SET status = 'completed' WHERE status IS NULL OR status = ''"
    )
    conn.execute(
        "UPDATE chat_messages SET updated_at = created_at WHERE updated_at IS NULL OR updated_at = ''"
    )
    conn.execute("UPDATE chat_messages SET is_partial = 0 WHERE is_partial IS NULL")
    conn.execute(
        "UPDATE model_settings SET output_tokens = max_tokens WHERE output_tokens IS NULL AND max_tokens IS NOT NULL"
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_chat_messages_task
        ON chat_messages (task_id)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_chat_messages_status
        ON chat_messages (session_id, status)
        """
    )
    conn.execute(
        "UPDATE profiles SET preferences_json = COALESCE(preferences_json, ?)",
        (default_preferences,),
    )
