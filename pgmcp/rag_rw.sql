-- Creates the writable `rag_rw` role for seeding the `rag` database.
--
-- The read-only `rag_ro` role (used by the rag-postgres MCP server) cannot
-- create roles, so this must be run by a superuser (e.g. `postgres`),
-- with the password passed as a psql variable so it never lives in this
-- (committable) file:
--
--   & "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres -d rag ^
--     -v rag_rw_password='<password>' -f "C:\Users\ASUS\Documents\rag\pgmcp\rag_rw.sql"
--
-- Idempotent: safe to re-run (re-sets the password, re-grants privileges).

CREATE ROLE IF NOT EXISTS rag_rw LOGIN;
ALTER ROLE rag_rw WITH PASSWORD :'rag_rw_password';

GRANT CONNECT ON DATABASE rag TO rag_rw;
GRANT CREATE  ON DATABASE rag TO rag_rw;
GRANT USAGE, CREATE ON SCHEMA public TO rag_rw;
