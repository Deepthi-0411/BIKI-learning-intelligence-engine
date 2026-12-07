"""Values fixed by the database schema. Changing one requires a new Alembic migration."""

# Width of knowledge_chunks.embedding (vector(768)), see migration 0001.
SCHEMA_EMBEDDING_DIMENSIONS = 768
