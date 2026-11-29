"""Preserve the source text an agent read and the evidence a decision cited."""

from backend import db

VERSION = 8
NAME = "section_evidence"


def upgrade(conn: db.Connection) -> None:
    """Add evidence fields to section reads and decisions."""
    conn.execute(
        "ALTER TABLE section_reads ADD COLUMN evidence TEXT NOT NULL DEFAULT '{}'"
    )
    conn.execute("ALTER TABLE decisions ADD COLUMN evidence TEXT NOT NULL DEFAULT '[]'")
