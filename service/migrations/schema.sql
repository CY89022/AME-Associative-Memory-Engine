CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE user_scope (
 tenant_id uuid NOT NULL, subject_id uuid NOT NULL, epoch bigint NOT NULL DEFAULT 0,
 PRIMARY KEY(tenant_id,subject_id)
);
CREATE TABLE source_message (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 source_app text NOT NULL, external_message_id text NOT NULL, conversation_id text NOT NULL,
 project_id text, role text NOT NULL CHECK(role IN ('user','assistant','tool')),
 text text, payload_hash text NOT NULL, sent_at timestamptz NOT NULL,
 received_at timestamptz NOT NULL DEFAULT now(), status text NOT NULL DEFAULT 'RECEIVED',
 deleted_at timestamptz, correction jsonb,
 UNIQUE(tenant_id,subject_id,id), UNIQUE(tenant_id,subject_id,source_app,external_message_id),
 FOREIGN KEY(tenant_id,subject_id) REFERENCES user_scope
);
CREATE TABLE entity (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 kind text NOT NULL, name text NOT NULL, normalized text NOT NULL, scope_key text NOT NULL,
 aliases jsonb NOT NULL DEFAULT '[]', external_id text, unresolved boolean NOT NULL DEFAULT false,
 UNIQUE(tenant_id,subject_id,id), FOREIGN KEY(tenant_id,subject_id) REFERENCES user_scope
);
CREATE INDEX entity_lookup ON entity(tenant_id,subject_id,kind,scope_key,normalized);
CREATE TABLE memory_node (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 source_id uuid NOT NULL, node_type text NOT NULL CHECK(node_type IN ('FACT','EVENT')),
 canonical_text text NOT NULL, status text NOT NULL DEFAULT 'DRAFT'
 CHECK(status IN ('DRAFT','ACTIVE','SUPERSEDED','DISPUTED','RETRACTED','TOMBSTONED')),
 version bigint NOT NULL DEFAULT 1, created_at timestamptz NOT NULL DEFAULT now(),
 UNIQUE(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,source_id) REFERENCES source_message(tenant_id,subject_id,id)
);
CREATE TABLE event (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 event_key text NOT NULL, happened_from timestamptz, happened_to timestamptz, time_precision text NOT NULL,
 UNIQUE(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,id) REFERENCES memory_node(tenant_id,subject_id,id) ON DELETE CASCADE
);
CREATE TABLE atomic_fact (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 subject_entity_id uuid NOT NULL, predicate text NOT NULL,
 object_entity_id uuid, object_literal text, polarity text NOT NULL CHECK(polarity IN ('POSITIVE','NEGATIVE')),
 modality text NOT NULL CHECK(modality IN ('ASSERTED','PLANNED','REPORTED','HYPOTHETICAL')),
 speaker_entity_id uuid NOT NULL, event_id uuid NOT NULL, fact_kind text NOT NULL CHECK(fact_kind IN ('EVENT','STATE')),
 base_valid_from timestamptz, base_valid_to timestamptz, valid_from timestamptz, valid_to timestamptz,
 time_precision text NOT NULL, time_expression text, slot_key text NOT NULL,
 tokens jsonb NOT NULL, unresolved boolean NOT NULL DEFAULT false,
 UNIQUE(tenant_id,subject_id,id),
 CHECK((object_entity_id IS NULL) <> (object_literal IS NULL)),
 CHECK(valid_from IS NULL OR valid_to IS NULL OR valid_from<=valid_to),
 FOREIGN KEY(tenant_id,subject_id,id) REFERENCES memory_node(tenant_id,subject_id,id) ON DELETE CASCADE,
 FOREIGN KEY(tenant_id,subject_id,subject_entity_id) REFERENCES entity(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,object_entity_id) REFERENCES entity(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,speaker_entity_id) REFERENCES entity(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,event_id) REFERENCES event(tenant_id,subject_id,id)
);
CREATE TABLE evidence (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 fact_id uuid NOT NULL, source_id uuid NOT NULL, start_pos integer NOT NULL CHECK(start_pos>=0),
 end_pos integer NOT NULL CHECK(end_pos>start_pos), quote text NOT NULL,
 role text NOT NULL CHECK(role IN ('SUPPORT','CONTEXT')),
 UNIQUE(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,fact_id) REFERENCES atomic_fact(tenant_id,subject_id,id) ON DELETE CASCADE,
 FOREIGN KEY(tenant_id,subject_id,source_id) REFERENCES source_message(tenant_id,subject_id,id)
);
CREATE TABLE embedding (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 model_id text NOT NULL, vector vector(__DIM__) NOT NULL,
 UNIQUE(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,id) REFERENCES atomic_fact(tenant_id,subject_id,id) ON DELETE CASCADE
);
CREATE INDEX embedding_hnsw ON embedding USING hnsw(vector vector_cosine_ops) WITH(m=16,ef_construction=64);
CREATE TABLE memory_edge (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 src_id uuid NOT NULL, dst_id uuid NOT NULL, relation text NOT NULL,
 learned_weight double precision NOT NULL DEFAULT 0 CHECK(learned_weight=0),
 UNIQUE(tenant_id,subject_id,src_id,dst_id,relation),
 FOREIGN KEY(tenant_id,subject_id,src_id) REFERENCES memory_node(tenant_id,subject_id,id) ON DELETE CASCADE,
 FOREIGN KEY(tenant_id,subject_id,dst_id) REFERENCES memory_node(tenant_id,subject_id,id) ON DELETE CASCADE
);
CREATE TABLE dependency (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 parent_source_id uuid, parent_node_id uuid, child_node_id uuid NOT NULL,
 CHECK((parent_source_id IS NULL) <> (parent_node_id IS NULL)),
 FOREIGN KEY(tenant_id,subject_id,parent_source_id) REFERENCES source_message(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,parent_node_id) REFERENCES memory_node(tenant_id,subject_id,id) ON DELETE CASCADE,
 FOREIGN KEY(tenant_id,subject_id,child_node_id) REFERENCES memory_node(tenant_id,subject_id,id) ON DELETE CASCADE
);
CREATE TABLE revision (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 target_id uuid NOT NULL, replacement_id uuid NOT NULL, source_id uuid NOT NULL,
 kind text NOT NULL CHECK(kind IN ('STATE_CHANGE','RETRACTION')), effective_at timestamptz NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now(), active boolean NOT NULL DEFAULT true,
 FOREIGN KEY(tenant_id,subject_id,target_id) REFERENCES atomic_fact(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,replacement_id) REFERENCES atomic_fact(tenant_id,subject_id,id),
 FOREIGN KEY(tenant_id,subject_id,source_id) REFERENCES source_message(tenant_id,subject_id,id)
);
CREATE TABLE job (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL, source_id uuid NOT NULL,
 kind text NOT NULL DEFAULT 'INGEST', status text NOT NULL DEFAULT 'PENDING'
 CHECK(status IN ('PENDING','RUNNING','RETRY_WAIT','SUCCEEDED','FAILED','CANCELLED')),
 stage text NOT NULL DEFAULT 'RECEIVED', attempts integer NOT NULL DEFAULT 0,
 lease_token uuid, lease_until timestamptz, available_at timestamptz NOT NULL DEFAULT now(),
 error_code text, artifacts jsonb NOT NULL DEFAULT '{}', result jsonb NOT NULL DEFAULT '{}',
 created_at timestamptz NOT NULL DEFAULT now(),
 UNIQUE(tenant_id,subject_id,id), UNIQUE(tenant_id,subject_id,source_id,kind),
 FOREIGN KEY(tenant_id,subject_id,source_id) REFERENCES source_message(tenant_id,subject_id,id)
);
CREATE INDEX job_ready ON job(tenant_id,subject_id,status,available_at);
CREATE TABLE audit (
 id uuid PRIMARY KEY, tenant_id uuid NOT NULL, subject_id uuid NOT NULL,
 operation text NOT NULL, entity_id uuid NOT NULL, details jsonb NOT NULL DEFAULT '{}',
 trace_id uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
 FOREIGN KEY(tenant_id,subject_id) REFERENCES user_scope
);
CREATE TABLE model_binding (
 tenant_id uuid NOT NULL, subject_id uuid NOT NULL, model_id text NOT NULL,
 PRIMARY KEY(tenant_id,subject_id), FOREIGN KEY(tenant_id,subject_id) REFERENCES user_scope
);
DO $$ DECLARE t text; BEGIN
 FOREACH t IN ARRAY ARRAY['user_scope','source_message','entity','memory_node','event','atomic_fact',
  'evidence','embedding','memory_edge','dependency','revision','job','audit','model_binding'] LOOP
  EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY',t);
  EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY',t);
  EXECUTE format('CREATE POLICY scope_policy ON %I USING (tenant_id = nullif(current_setting(''ame.tenant_id'',true),'''')::uuid AND subject_id = nullif(current_setting(''ame.subject_id'',true),'''')::uuid) WITH CHECK (tenant_id = nullif(current_setting(''ame.tenant_id'',true),'''')::uuid AND subject_id = nullif(current_setting(''ame.subject_id'',true),'''')::uuid)',t);
  EXECUTE format('GRANT SELECT,INSERT,UPDATE,DELETE ON %I TO ame_app',t);
 END LOOP;
END $$;
GRANT USAGE ON SCHEMA public TO ame_app;
GRANT SELECT ON alembic_version TO ame_app;

CREATE FUNCTION check_active_evidence() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF EXISTS(SELECT 1 FROM memory_node n WHERE n.id=NEW.id AND n.node_type='FACT'
  AND n.status IN ('ACTIVE','DISPUTED','SUPERSEDED') AND NOT EXISTS(
   SELECT 1 FROM evidence e JOIN source_message s ON s.id=e.source_id
   WHERE e.fact_id=n.id AND e.role='SUPPORT' AND s.deleted_at IS NULL
   AND substring(s.text FROM e.start_pos+1 FOR e.end_pos-e.start_pos)=e.quote)) THEN
  RAISE EXCEPTION 'active fact requires valid evidence' USING ERRCODE='23514';
 END IF;
 RETURN NEW;
END $$;
CREATE CONSTRAINT TRIGGER valid_evidence AFTER INSERT OR UPDATE ON memory_node
 DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION check_active_evidence();
