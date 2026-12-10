-- ========================================================
-- 00_extensions.sql
-- Enables the recommended PostgreSQL extensions for GitRepoReco
-- ========================================================

-- UUID identifier support
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Advanced text search, trigrams and text similarity
CREATE EXTENSION IF NOT EXISTS "pg_trgm";

-- Vector embeddings support for recommendations (pgvector)
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_available_extensions WHERE name = 'vector'
    ) THEN
        CREATE EXTENSION IF NOT EXISTS "vector";
        RAISE NOTICE 'Extension vector (pgvector) enabled successfully.';
    ELSE
        RAISE NOTICE 'Extension vector not available on this PostgreSQL image, ignored.';
    END IF;
END $$;

