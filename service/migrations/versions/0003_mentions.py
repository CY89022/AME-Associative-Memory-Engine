"""Evidence-bound entity mentions and resumable backfill cursor."""

from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade():
    op.execute(
        "ALTER TABLE evidence ADD CONSTRAINT evidence_chain UNIQUE(tenant_id,subject_id,id,fact_id,source_id)"
    )
    op.execute("""CREATE TABLE fact_entity_mention (
      id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
      fact_id uuid NOT NULL, entity_id uuid NOT NULL, evidence_id uuid NOT NULL, source_id uuid NOT NULL,
      role text NOT NULL CHECK(role IN ('SUBJECT','OBJECT','SPEAKER','PLACE','RELATED')),
      start_pos integer NOT NULL CHECK(start_pos>=0), end_pos integer NOT NULL CHECK(end_pos>start_pos),
      resolution text NOT NULL CHECK(resolution IN ('RESOLVED','UNRESOLVED')), extractor_version text NOT NULL,
      UNIQUE(tenant_id,subject_id,fact_id,entity_id,role,source_id,start_pos,end_pos),
      FOREIGN KEY(tenant_id,subject_id,entity_id) REFERENCES entity(tenant_id,subject_id,id),
      FOREIGN KEY(tenant_id,subject_id,evidence_id,fact_id,source_id)
        REFERENCES evidence(tenant_id,subject_id,id,fact_id,source_id) ON DELETE CASCADE
    )""")
    op.execute("""CREATE TABLE graph_backfill (
      tenant_id uuid NOT NULL, subject_id uuid NOT NULL, version text NOT NULL, cursor_id uuid,
      complete boolean NOT NULL DEFAULT false, PRIMARY KEY(tenant_id,subject_id,version),
      FOREIGN KEY(tenant_id,subject_id) REFERENCES user_scope)""")
    for name in ("entity_id,fact_id", "fact_id", "source_id"):
        suffix = name.replace(",", "_")
        op.execute(f"CREATE INDEX mentions_{suffix} ON fact_entity_mention(tenant_id,subject_id,{name})")
    for table in ("fact_entity_mention", "graph_backfill"):
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"""CREATE POLICY scope_policy ON {table} USING (
          tenant_id=nullif(current_setting('ame.tenant_id',true),'')::uuid AND
          subject_id=nullif(current_setting('ame.subject_id',true),'')::uuid) WITH CHECK (
          tenant_id=nullif(current_setting('ame.tenant_id',true),'')::uuid AND
          subject_id=nullif(current_setting('ame.subject_id',true),'')::uuid)""")
        op.execute(f"GRANT SELECT,INSERT,UPDATE,DELETE ON {table} TO ame_app")
    op.execute("""CREATE FUNCTION check_mention_span() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
      IF NOT EXISTS(SELECT 1 FROM evidence e JOIN source_message s ON s.id=e.source_id
        JOIN memory_node n ON n.id=e.fact_id WHERE e.id=NEW.evidence_id
        AND e.fact_id=NEW.fact_id AND e.source_id=NEW.source_id
        AND e.start_pos<=NEW.start_pos AND NEW.end_pos<=e.end_pos
        AND NEW.end_pos<=char_length(s.text) AND s.deleted_at IS NULL
        AND n.status NOT IN ('TOMBSTONED','RETRACTED')) THEN
        RAISE EXCEPTION 'mention requires accessible evidence span' USING ERRCODE='23514';
      END IF; RETURN NEW;
    END $$""")
    op.execute(
        "CREATE TRIGGER valid_mention BEFORE INSERT OR UPDATE ON fact_entity_mention FOR EACH ROW EXECUTE FUNCTION check_mention_span()"
    )


def downgrade():
    raise RuntimeError("Restore backup instead of destructive downgrade")
