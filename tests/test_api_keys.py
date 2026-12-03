import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import update

from src.security import keys as keys_cli
from src.storage.api_keys import APIKeyRecord, APIKeyStore, KeyStoreError
from tests.conftest import make_image_bytes

DAY = timedelta(days=1)


def _post(c, key):
    return c.post("/api/v1/inspections", headers={"X-API-Key": key},
                  files={"file": ("x.png", make_image_bytes(), "image/png")}, data={"product_id": "P1"})


# ---------------------------------------------------------------- store

def test_key_format_and_only_hash_is_stored(key_store, tmp_path):
    key, info = key_store.create("hat1-kamera", ["inspect"], DAY)
    assert re.fullmatch(r"iva_[0-9a-f]{12}_[A-Za-z0-9_-]{43}", key)
    assert key.split("_")[1] == info.key_id
    db_bytes = Path(tmp_path / "test.db").read_bytes()
    assert key.encode() not in db_bytes
    assert key.split("_", 2)[2].encode() not in db_bytes  # secret part never stored


def test_verify_returns_principal_with_scopes(key_store):
    key, info = key_store.create("hat1-kamera", ["inspect"], DAY)
    p = key_store.verify(key)
    assert p.key_id == info.key_id and p.name == "hat1-kamera" and p.scopes == {"inspect"}


@pytest.mark.parametrize("bad", [None, "", "iva_", "x" * 500, "iva_000000000000_" + "A" * 43])
def test_verify_rejects_garbage(key_store, bad):
    assert key_store.verify(bad) is None


def test_tampered_secret_is_rejected(key_store):
    key, _ = key_store.create("m", ["read"], DAY)
    tampered = key[:-1] + ("A" if key[-1] != "A" else "B")
    assert key_store.verify(tampered) is None


def test_revoke_by_name_and_by_id(key_store):
    k1, i1 = key_store.create("a", ["read"], DAY)
    k2, _ = key_store.create("b", ["read"], DAY)
    assert key_store.revoke(i1.key_id) == 1 and key_store.verify(k1) is None
    assert key_store.revoke("b") == 1 and key_store.verify(k2) is None
    assert key_store.revoke("b") == 0  # already revoked


def test_expired_key_is_rejected(key_store, db_url):
    key, info = key_store.create("m", ["read"], DAY)
    with key_store._session.begin() as s:
        s.execute(update(APIKeyRecord).where(APIKeyRecord.key_id == info.key_id)
                  .values(expires_at=datetime.now(UTC) - timedelta(seconds=1)))
    assert key_store.verify(key) is None


def test_rotate_with_grace_keeps_old_key_until_grace_ends(key_store):
    old, _ = key_store.create("hat1", ["inspect"], DAY)
    new, info, retired = key_store.rotate("hat1", DAY, grace=timedelta(hours=1))
    assert retired == 1 and info.scopes == ("inspect",)
    assert key_store.verify(old) is not None and key_store.verify(new) is not None
    # an emergency revoke still works during the grace period
    assert key_store.revoke("hat1") == 2
    assert key_store.verify(old) is None and key_store.verify(new) is None


def test_rotate_without_grace_disables_old_key(key_store):
    old, _ = key_store.create("hat1", ["inspect"], DAY)
    new, _, _ = key_store.rotate("hat1", DAY, grace=timedelta(0))
    assert key_store.verify(old) is None and key_store.verify(new) is not None


@pytest.mark.parametrize("name,scopes", [("../x", ["read"]), ("a b", ["read"]), ("ok", []), ("ok", ["admin"])])
def test_create_validates_input(key_store, name, scopes):
    with pytest.raises(KeyStoreError):
        key_store.create(name, scopes, DAY)


def test_last_used_is_recorded(key_store):
    key, _ = key_store.create("m", ["read"], DAY)
    assert key_store.list()[0].last_used_at is None
    key_store.verify(key)
    assert key_store.list()[0].last_used_at is not None


# ---------------------------------------------------------------- API scopes

def test_scope_enforcement(make_client, key_store):
    read_only, _ = key_store.create("panel-ro", ["read"], DAY)
    inspect_only, _ = key_store.create("hat1-kamera", ["inspect"], DAY)
    with make_client() as c:
        assert _post(c, read_only).status_code == 403
        assert c.get("/api/v1/inspections", headers={"X-API-Key": read_only}).status_code == 200
        assert _post(c, inspect_only).status_code == 201
        assert c.get("/api/v1/inspections", headers={"X-API-Key": inspect_only}).status_code == 403
        assert c.get("/api/v1/stats", headers={"X-API-Key": inspect_only}).status_code == 403


def test_revocation_is_immediate_without_restart(make_client, key_store):
    key, _ = key_store.create("hat2", ["read"], DAY)
    with make_client() as c:
        assert c.get("/api/v1/inspections", headers={"X-API-Key": key}).status_code == 200
        key_store.revoke("hat2")
        assert c.get("/api/v1/inspections", headers={"X-API-Key": key}).status_code == 401


def test_audit_records_machine_key_id(make_client, key_store, db_url):
    key, info = key_store.create("hat3", ["inspect"], DAY)
    with make_client() as c:
        assert _post(c, key).status_code == 201
    from sqlalchemy import create_engine, text

    with create_engine(db_url).connect() as conn:
        assert conn.execute(text("select api_key_id from inspections")).scalar() == info.key_id


# ---------------------------------------------------------------- CLI

def test_cli_create_list_rotate_revoke(key_store, capsys):
    assert keys_cli.main(["create", "--name", "hat1-kamera", "--scope", "inspect"], store=key_store) == 0
    out = capsys.readouterr().out
    key = re.search(r"iva_[0-9a-f]{12}_[A-Za-z0-9_-]{43}", out).group(0)
    assert key_store.verify(key) is not None

    assert keys_cli.main(["list"], store=key_store) == 0
    listing = capsys.readouterr().out
    assert "hat1-kamera" in listing and key not in listing and key.split("_", 2)[2] not in listing

    assert keys_cli.main(["rotate", "hat1-kamera", "--quiet"], store=key_store) == 0
    new_key = capsys.readouterr().out.strip()
    assert key_store.verify(key) is None and key_store.verify(new_key) is not None

    assert keys_cli.main(["revoke", "hat1-kamera"], store=key_store) == 0
    assert key_store.verify(new_key) is None
    assert keys_cli.main(["revoke", "hat1-kamera"], store=key_store) == 1


def test_cli_rejects_bad_input(key_store, capsys):
    assert keys_cli.main(["create", "--name", "../etc", "--scope", "read"], store=key_store) == 2
    assert keys_cli.main(["create", "--name", "x", "--scope", "read", "--expires-days", "0"], store=key_store) == 2
    with pytest.raises(SystemExit):
        keys_cli.main(["create", "--name", "x", "--scope", "admin"], store=key_store)


def test_store_isolated_per_database(tmp_path):
    a = APIKeyStore(f"sqlite:///{(tmp_path / 'a.db').as_posix()}")
    b = APIKeyStore(f"sqlite:///{(tmp_path / 'b.db').as_posix()}")
    key, _ = a.create("m", ["read"], DAY)
    assert a.verify(key) is not None and b.verify(key) is None
