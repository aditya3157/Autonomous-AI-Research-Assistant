import psycopg
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector
from app.config import settings


def get_conn(register_pgvector: bool = True):
    """Open a PostgreSQL connection with dict rows and optional pgvector registration."""
    conn = psycopg.connect(settings.DATABASE_URL, row_factory=dict_row)
    if register_pgvector:
        register_vector(conn)
    return conn


def init_db() -> None:
    """Idempotently initialize pgvector extension, tables, and vector indexes."""
    statements = [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        """
        CREATE TABLE IF NOT EXISTS research_jobs (
            id TEXT PRIMARY KEY,
            objective TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'planning',
            report_markdown TEXT,
            error_message TEXT,
            created_at TIMESTAMP DEFAULT NOW()
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS subtasks (
            id SERIAL PRIMARY KEY,
            job_id TEXT REFERENCES research_jobs(id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            search_query TEXT NOT NULL,
            approved BOOLEAN DEFAULT TRUE
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS sources (
            id SERIAL PRIMARY KEY,
            job_id TEXT REFERENCES research_jobs(id) ON DELETE CASCADE,
            url TEXT NOT NULL,
            title TEXT,
            source_type TEXT NOT NULL,
            credibility_score FLOAT DEFAULT 0.5,
            raw_content TEXT
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS claims (
            id SERIAL PRIMARY KEY,
            job_id TEXT REFERENCES research_jobs(id) ON DELETE CASCADE,
            source_id INT REFERENCES sources(id) ON DELETE CASCADE,
            claim_text TEXT NOT NULL,
            topic_tag TEXT,
            embedding vector(384)
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_claims_embedding
        ON claims USING hnsw (embedding vector_cosine_ops);
        """,
        """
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
        """,
    ]
    with psycopg.connect(settings.DATABASE_URL, autocommit=True) as conn:
        for stmt in statements:
            conn.execute(stmt)


def check_db_health() -> dict:
    """Verify PostgreSQL connectivity and pgvector extension presence."""
    with get_conn(register_pgvector=False) as conn:
        row = conn.execute(
            "SELECT extname FROM pg_extension WHERE extname = 'vector';"
        ).fetchone()
    return {"connected": True, "pgvector_enabled": row is not None}


def create_job(job_id: str, objective: str) -> None:
    with get_conn(register_pgvector=False) as conn:
        conn.execute(
            "INSERT INTO research_jobs (id, objective, status) VALUES (%s, %s, 'planning')",
            (job_id, objective),
        )


def update_job_status(
    job_id: str,
    status: str,
    report_markdown: str | None = None,
    error_message: str | None = None,
) -> None:
    with get_conn(register_pgvector=False) as conn:
        conn.execute(
            """
            UPDATE research_jobs
            SET status = %s,
                report_markdown = COALESCE(%s, report_markdown),
                error_message = %s
            WHERE id = %s
            """,
            (status, report_markdown, error_message, job_id),
        )


def list_jobs(limit: int = 20) -> list[dict]:
    with get_conn(register_pgvector=False) as conn:
        return conn.execute(
            "SELECT id, objective, status, created_at FROM research_jobs ORDER BY created_at DESC LIMIT %s",
            (limit,),
        ).fetchall()


def delete_job(job_id: str) -> bool:
    """Delete a research job and its dependent evidence using FK cascades."""
    with get_conn(register_pgvector=False) as conn:
        row = conn.execute(
            "DELETE FROM research_jobs WHERE id = %s RETURNING id",
            (job_id,),
        ).fetchone()
        return row is not None


def save_subtasks(job_id: str, subtasks: list[dict]) -> None:
    with get_conn(register_pgvector=False) as conn:
        conn.execute("DELETE FROM subtasks WHERE job_id = %s", (job_id,))
        for st in subtasks:
            conn.execute(
                "INSERT INTO subtasks (job_id, title, search_query, approved) VALUES (%s, %s, %s, %s)",
                (job_id, st["title"], st["search_query"], st.get("approved", True)),
            )


def clear_job_evidence(job_id: str) -> None:
    """Remove prior sources, claims, and verifications before re-running retrieval."""
    with get_conn(register_pgvector=False) as conn:
        conn.execute("DELETE FROM sources WHERE job_id = %s", (job_id,))


def save_source(job_id: str, source: dict) -> int:
    with get_conn(register_pgvector=False) as conn:
        row = conn.execute(
            """
            INSERT INTO sources (job_id, url, title, source_type, credibility_score, raw_content)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                job_id,
                source["url"],
                source["title"],
                source["source_type"],
                source["credibility_score"],
                source["raw_content"],
            ),
        ).fetchone()
        return row["id"]


def save_claim(
    job_id: str,
    source_id: int,
    claim_text: str,
    topic_tag: str,
    embedding: list[float],
) -> int:
    with get_conn() as conn:
        row = conn.execute(
            """
            INSERT INTO claims (job_id, source_id, claim_text, topic_tag, embedding)
            VALUES (%s, %s, %s, %s, %s::vector)
            RETURNING id
            """,
            (job_id, source_id, claim_text, topic_tag, embedding),
        ).fetchone()
        return row["id"]


def find_similar_claims_other_sources(
    job_id: str,
    source_id: int,
    embedding: list[float],
    limit: int = 3,
) -> list[dict]:
    """Use pgvector cosine distance (<=>) to find similar claims from distinct sources."""
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT c.id, c.source_id, c.claim_text, s.title AS source_title, s.url AS source_url,
                   1 - (c.embedding <=> %s::vector) AS similarity
            FROM claims c
            JOIN sources s ON c.source_id = s.id
            WHERE c.job_id = %s AND c.source_id != %s
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (embedding, job_id, source_id, embedding, limit),
        ).fetchall()


def save_verification(
    job_id: str,
    claim_a_id: int,
    claim_b_id: int,
    verdict: str,
    entailment_score: float,
    contradiction_score: float,
    neutral_score: float,
    explanation: str = "",
) -> None:
    with get_conn(register_pgvector=False) as conn:
        conn.execute(
            """
            INSERT INTO claim_verifications
            (job_id, claim_a_id, claim_b_id, verdict, entailment_score, contradiction_score, neutral_score, explanation)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                job_id,
                claim_a_id,
                claim_b_id,
                verdict,
                entailment_score,
                contradiction_score,
                neutral_score,
                explanation,
            ),
        )


def get_job_details(job_id: str) -> dict | None:
    with get_conn(register_pgvector=False) as conn:
        job = conn.execute("SELECT * FROM research_jobs WHERE id = %s", (job_id,)).fetchone()
        if not job:
            return None
        subtasks = conn.execute(
            "SELECT * FROM subtasks WHERE job_id = %s ORDER BY id",
            (job_id,),
        ).fetchall()
        sources = conn.execute(
            """
            SELECT id, url, title, source_type, credibility_score
            FROM sources
            WHERE job_id = %s
            ORDER BY id
            """,
            (job_id,),
        ).fetchall()
        claims = conn.execute(
            """
            SELECT c.id, c.source_id, c.claim_text, c.topic_tag, s.title AS source_title, s.url AS source_url
            FROM claims c
            JOIN sources s ON c.source_id = s.id
            WHERE c.job_id = %s
            ORDER BY c.id
            """,
            (job_id,),
        ).fetchall()
        verifications = conn.execute(
            """
            SELECT v.*, ca.claim_text AS claim_a, sa.url AS source_a_url, sa.title AS source_a_title,
                   cb.claim_text AS claim_b, sb.url AS source_b_url, sb.title AS source_b_title
            FROM claim_verifications v
            JOIN claims ca ON v.claim_a_id = ca.id
            JOIN sources sa ON ca.source_id = sa.id
            JOIN claims cb ON v.claim_b_id = cb.id
            JOIN sources sb ON cb.source_id = sb.id
            WHERE v.job_id = %s
            ORDER BY v.contradiction_score DESC, v.entailment_score DESC
            """,
            (job_id,),
        ).fetchall()
        return {
            "job": job,
            "subtasks": subtasks,
            "sources": sources,
            "claims": claims,
            "verifications": verifications,
        }
