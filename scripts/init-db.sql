-- Runs once when the Postgres container is first created.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE DATABASE docpilot_test;
\c docpilot_test
CREATE EXTENSION IF NOT EXISTS vector;
