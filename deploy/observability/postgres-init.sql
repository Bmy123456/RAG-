SELECT 'CREATE DATABASE langfuse OWNER rag'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'langfuse')\gexec
