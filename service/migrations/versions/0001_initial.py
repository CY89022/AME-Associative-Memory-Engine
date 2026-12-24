"""Initial evidence-bound schema and scoped RLS."""

from pathlib import Path

from alembic import op

from ame.config import Settings

revision = "0001"
down_revision = None


def upgrade():
    schema = Path(__file__).parent.parent / "schema.sql"
    sql = schema.read_text(encoding="utf-8").replace("__DIM__", str(Settings().embedding_dimensions))
    # psycopg must receive no parameter collection: PostgreSQL format('%I', ...) is SQL, not a bind.
    with op.get_bind().connection.driver_connection.cursor() as cursor:
        cursor.execute(sql)


def downgrade():
    raise RuntimeError("Destructive downgrade is intentionally unsupported; restore a backup instead")
