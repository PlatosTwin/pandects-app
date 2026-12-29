"""Allow more than 2 GiB of traffic in one hourly usage bucket."""

from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_TABLES = ("api_usage_hourly", "web_usage_hourly", "mcp_usage_hourly")


def _resize(*, widen: bool) -> None:
    if op.get_context().dialect.name == "postgresql":
        # Change both columns in one rewrite per table. Abort the migration
        # if a busy table prevents prompt acquisition of the exclusive lock.
        op.execute("SET LOCAL lock_timeout = '5s'")
        target = "BIGINT" if widen else "INTEGER"
        for table in _TABLES:
            op.execute(
                f"ALTER TABLE {table} ALTER COLUMN request_bytes TYPE {target}, "
                f"ALTER COLUMN response_bytes TYPE {target}"
            )
        return

    # SQLite needs a table copy to change the declared column types.
    for table in _TABLES:
        with op.batch_alter_table(table) as batch:
            for column in ("request_bytes", "response_bytes"):
                batch.alter_column(
                    column,
                    existing_type=sa.Integer() if widen else sa.BigInteger(),
                    type_=sa.BigInteger() if widen else sa.Integer(),
                    existing_nullable=False,
                )


def upgrade() -> None:
    _resize(widen=True)


def downgrade() -> None:
    # PostgreSQL rejects out-of-range totals instead of truncating them.
    _resize(widen=False)
