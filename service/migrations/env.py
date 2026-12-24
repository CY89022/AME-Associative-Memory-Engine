from alembic import context
from sqlalchemy import create_engine

from ame.config import Settings

engine = create_engine(Settings().migration_url, connect_args={"connect_timeout": 5})
with engine.connect() as connection:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()
