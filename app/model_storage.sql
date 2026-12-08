CREATE TABLE IF NOT EXISTS model_candidates (

    id BIGSERIAL PRIMARY KEY,

    model_type TEXT NOT NULL
        CHECK (model_type IN ('frequence', 'gravite')),

    version TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    artifact BYTEA NOT NULL,

    sha256 TEXT NOT NULL
        CHECK (length(sha256) = 64),

    metadata JSONB NOT NULL,

    is_demo BOOLEAN NOT NULL,

    UNIQUE (model_type, version)

);