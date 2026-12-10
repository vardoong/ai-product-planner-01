CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

ALTER TABLE runs ADD COLUMN policy_project text;
ALTER TABLE runs ADD COLUMN embedding_model text;

CREATE TABLE policy_indexes (
    model text PRIMARY KEY,
    dimensions integer NOT NULL CHECK (dimensions > 0),
    UNIQUE (model, dimensions)
);

CREATE TABLE policy_documents (
    model text NOT NULL REFERENCES policy_indexes(model) ON DELETE CASCADE,
    policy_id text NOT NULL,
    version text NOT NULL,
    title text NOT NULL,
    source_path text NOT NULL,
    first_line integer NOT NULL,
    body text NOT NULL,
    projects text[] NOT NULL,
    valid_from date NOT NULL,
    valid_until date,
    retired boolean NOT NULL,
    PRIMARY KEY (model, policy_id, version),
    CHECK (valid_until IS NULL OR valid_until > valid_from)
);

CREATE TABLE policy_chunks (
    model text NOT NULL,
    dimensions integer NOT NULL,
    policy_id text NOT NULL,
    version text NOT NULL,
    start_line integer NOT NULL,
    end_line integer NOT NULL,
    heading_path text[] NOT NULL,
    content_hash text NOT NULL,
    content text NOT NULL,
    embedding public.vector NOT NULL,
    PRIMARY KEY (model, policy_id, version, start_line),
    FOREIGN KEY (model, dimensions) REFERENCES policy_indexes(model, dimensions) ON DELETE CASCADE,
    FOREIGN KEY (model, policy_id, version)
        REFERENCES policy_documents(model, policy_id, version) ON DELETE CASCADE,
    CHECK (public.vector_dims(embedding) = dimensions)
);
