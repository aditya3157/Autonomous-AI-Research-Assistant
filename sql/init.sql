-- Enable pgvector extension for ML vector similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Top-level research jobs
CREATE TABLE IF NOT EXISTS research_jobs (
    id TEXT PRIMARY KEY,
    objective TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'planning',
    report_markdown TEXT,
    error_message TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);

-- 2. Automatically broken-down subtasks (editable during human approval)
CREATE TABLE IF NOT EXISTS subtasks (
    id SERIAL PRIMARY KEY,
    job_id TEXT REFERENCES research_jobs(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    search_query TEXT NOT NULL,
    approved BOOLEAN DEFAULT TRUE
);

-- 3. Retrieved online sources (Web + arXiv + Semantic Scholar)
CREATE TABLE IF NOT EXISTS sources (
    id SERIAL PRIMARY KEY,
    job_id TEXT REFERENCES research_jobs(id) ON DELETE CASCADE,
    url TEXT NOT NULL,
    title TEXT,
    source_type TEXT NOT NULL,
    credibility_score FLOAT DEFAULT 0.5,
    raw_content TEXT
);

-- 4. Atomic claims extracted from sources + 384-d ML embedding vector
CREATE TABLE IF NOT EXISTS claims (
    id SERIAL PRIMARY KEY,
    job_id TEXT REFERENCES research_jobs(id) ON DELETE CASCADE,
    source_id INT REFERENCES sources(id) ON DELETE CASCADE,
    claim_text TEXT NOT NULL,
    topic_tag TEXT,
    embedding vector(384)
);

-- HNSW vector index for fast cosine-similarity lookups
CREATE INDEX IF NOT EXISTS idx_claims_embedding
ON claims USING hnsw (embedding vector_cosine_ops);

-- 5. Cross-verification & contradiction pairs scored by the ML NLI model
CREATE TABLE IF NOT EXISTS claim_verifications (
    id SERIAL PRIMARY KEY,
    job_id TEXT REFERENCES research_jobs(id) ON DELETE CASCADE,
    claim_a_id INT REFERENCES claims(id) ON DELETE CASCADE,
    claim_b_id INT REFERENCES claims(id) ON DELETE CASCADE,
    verdict TEXT NOT NULL,
    entailment_score FLOAT,
    contradiction_score FLOAT,
    neutral_score FLOAT,
    explanation TEXT
);
