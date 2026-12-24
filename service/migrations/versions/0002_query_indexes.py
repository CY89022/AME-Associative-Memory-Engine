"""Indexes for scoped provenance checks, graph dependencies and state projection."""

from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade():
    indexes = {
        "evidence_fact_scope": "evidence(tenant_id,subject_id,fact_id)",
        "evidence_source_scope": "evidence(tenant_id,subject_id,source_id)",
        "nodes_source_scope": "memory_node(tenant_id,subject_id,source_id)",
        "nodes_status_scope": "memory_node(tenant_id,subject_id,node_type,status)",
        "facts_slot_scope": "atomic_fact(tenant_id,subject_id,slot_key)",
        "facts_event_scope": "atomic_fact(tenant_id,subject_id,event_id)",
        "sources_conversation_scope": "source_message(tenant_id,subject_id,source_app,conversation_id,sent_at)",
        "dependencies_source_scope": "dependency(tenant_id,subject_id,parent_source_id)",
        "dependencies_node_scope": "dependency(tenant_id,subject_id,parent_node_id)",
        "revision_source_scope": "revision(tenant_id,subject_id,source_id)",
    }
    for name, table in indexes.items():
        op.execute(f"CREATE INDEX {name} ON {table}")


def downgrade():
    raise RuntimeError("Restore backup instead of destructive downgrade")
