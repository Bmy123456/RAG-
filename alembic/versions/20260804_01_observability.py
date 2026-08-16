"""add RAG observability and evaluation tables"""

from alembic import op
import sqlalchemy as sa

revision = "20260804_01"
down_revision = None
branch_labels = None
depends_on = None

TABLES = (
    "rag_query_runs", "rag_retrieval_results", "rag_evaluations",
    "ingestion_runs", "ingestion_attempts", "evaluation_datasets",
    "evaluation_dataset_items", "evaluation_runs", "evaluation_variants", "experiment_runs",
)


def upgrade():
    from backend.models.user import Base
    import backend.models  # noqa: F401
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind, checkfirst=True)
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())
    for table_name, table in Base.metadata.tables.items():
        if table_name not in existing_tables:
            continue
        existing_columns = {column["name"] for column in inspector.get_columns(table_name)}
        for column in table.columns:
            if column.name not in existing_columns:
                # Compatibility for databases created before Alembic was introduced.
                # Nullable avoids rejecting legacy rows; ORM defaults cover new writes.
                op.add_column(table_name, sa.Column(column.name, column.type, nullable=True))
        existing_indexes = {index["name"] for index in inspector.get_indexes(table_name)}
        for index in table.indexes:
            if index.name and index.name not in existing_indexes:
                op.create_index(
                    index.name, table_name, [column.name for column in index.columns], unique=index.unique,
                )
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())
    additions = {
        "feedbacks": (
            ("trace_id", sa.String(32)), ("request_id", sa.String(36)), ("user_id_hash", sa.String(64)),
        ),
        "query_logs": (
            ("trace_id", sa.String(32)), ("request_id", sa.String(36)), ("user_id_hash", sa.String(64)),
        ),
    }
    for table_name, columns in additions.items():
        if table_name not in existing_tables:
            continue
        existing = {column["name"] for column in inspector.get_columns(table_name)}
        for column_name, column_type in columns:
            if column_name not in existing:
                op.add_column(table_name, sa.Column(column_name, column_type, nullable=True))
                op.create_index(f"ix_{table_name}_{column_name}", table_name, [column_name])


def downgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    for table_name in ("feedbacks", "query_logs"):
        if table_name not in inspector.get_table_names():
            continue
        existing = {column["name"] for column in inspector.get_columns(table_name)}
        for column_name in ("trace_id", "request_id", "user_id_hash"):
            if column_name in existing:
                op.drop_index(f"ix_{table_name}_{column_name}", table_name=table_name)
                op.drop_column(table_name, column_name)
    for name in reversed(TABLES):
        op.drop_table(name)
