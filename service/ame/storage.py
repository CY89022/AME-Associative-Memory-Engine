"""Scoped SQL repository primitives; no connection is exposed without RLS context."""

import json
from contextlib import contextmanager
from uuid import uuid4

from sqlalchemy import create_engine, text

from ame.config import Identity, Settings


def dumps(v):
    return json.dumps(v, ensure_ascii=False, default=str, sort_keys=True, separators=(",", ":"))


class Repository:
    def __init__(self, connection, identity):
        self.connection, self.identity = connection, identity

    def execute(self, sql, **params):
        return self.connection.execute(text(sql), params)

    def rows(self, sql, **params):
        return [dict(r) for r in self.execute(sql, **params).mappings()]

    def one(self, sql, **params):
        r = self.execute(sql, **params).mappings().first()
        return dict(r) if r else None

    def insert(self, table, values, json_fields=()):
        # Table/column names are internal constants only.
        data = {"tenant_id": self.identity.tenant_id, "subject_id": self.identity.subject_id, **values}
        columns = ",".join(data)
        binds = ",".join(f"CAST(:{k} AS jsonb)" if k in json_fields else f":{k}" for k in data)
        return self.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({binds})",
            **{k: dumps(v) if k in json_fields else v for k, v in data.items()},
        )

    def lock_scope(self):
        self.execute("SELECT epoch FROM user_scope FOR UPDATE")

    def bump(self):
        self.execute("UPDATE user_scope SET epoch=epoch+1")

    def audit(self, operation, entity_id, **details):
        self.insert(
            "audit",
            {
                "id": uuid4(),
                "operation": operation,
                "entity_id": entity_id,
                "details": details,
                "trace_id": uuid4(),
            },
            ("details",),
        )


class Database:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.engine = create_engine(
            settings.database_url, pool_pre_ping=True, connect_args={"connect_timeout": 5}
        )

    @contextmanager
    def transaction(self, identity: Identity, repeatable=False):
        with self.engine.begin() as connection:
            if repeatable:
                connection.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
            connection.execute(
                text("SELECT set_config('ame.tenant_id',:t,true), set_config('ame.subject_id',:s,true)"),
                {"t": str(identity.tenant_id), "s": str(identity.subject_id)},
            )
            yield Repository(connection, identity)

    def ensure_scope(self, identity):
        with self.transaction(identity) as r:
            r.execute(
                "INSERT INTO user_scope(tenant_id,subject_id) VALUES(:t,:s) ON CONFLICT DO NOTHING",
                t=identity.tenant_id,
                s=identity.subject_id,
            )

    def check(self):
        with self.engine.connect() as c:
            role = c.execute(
                text("SELECT rolsuper,rolbypassrls FROM pg_roles WHERE rolname=current_user")
            ).first()
            if role[0] or role[1]:
                raise RuntimeError("unsafe_database_role")
            version = c.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            dim = c.execute(
                text(
                    "SELECT atttypmod FROM pg_attribute WHERE attrelid='embedding'::regclass AND attname='vector'"
                )
            ).scalar_one()
            if version != "0003" or dim != self.settings.embedding_dimensions:
                raise RuntimeError("schema_or_dimension_mismatch")
