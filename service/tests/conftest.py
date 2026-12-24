import os
from uuid import uuid4

import pytest

from ame.config import Identity, Settings
from ame.providers import Provider
from ame.storage import Database
from ame.worker import Worker


@pytest.fixture
def integration():
    if os.getenv("AME_RUN_INTEGRATION") != "1":
        pytest.skip("Set AME_RUN_INTEGRATION=1 with migrated PostgreSQL")
    settings = Settings(provider="offline", embedding_dimensions=64)
    db = Database(settings)
    db.check()
    tenant = uuid4()
    a = Identity(tenant_id=tenant, subject_id=uuid4(), source_app="chat")
    b = Identity(tenant_id=tenant, subject_id=uuid4(), source_app="chat")
    other = Identity(tenant_id=uuid4(), subject_id=uuid4(), source_app="chat")
    for scope in (a, b, other):
        db.ensure_scope(scope)
    p = Provider(settings)
    yield db, a, b, other, p, Worker(db, p)
    db.engine.dispose()
