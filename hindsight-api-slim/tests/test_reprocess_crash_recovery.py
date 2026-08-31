"""Tests for issue #3899: reprocess must not be silently classified as crash recovery.

When a document's content is unchanged, a normal retain uses delta retain (or crash
recovery in streaming mode) to avoid duplicate work. However, an explicit reprocess
(`POST /documents/{id}/reprocess` or `force_reextract=True`) must force full re-extraction
under current engine settings, deleting old memory units and inserting fresh ones.
"""

from datetime import datetime, timezone

import httpx
import pytest
import pytest_asyncio

from hindsight_api.api import create_app


@pytest_asyncio.fixture
async def api_client(memory):
    """Create an async test client for the FastAPI app."""
    app = create_app(memory, initialize_memory=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.asyncio
async def test_reprocess_reextracts_facts_and_replaces_units(memory, request_context):
    """reprocess_document must re-extract facts and replace memory units even when content is identical."""
    bank_id = f"test_reprocess_facts_{datetime.now(timezone.utc).timestamp()}"

    try:
        # Initial retain
        retain_res = await memory.retain_batch_async(
            bank_id=bank_id,
            contents=[{"content": "Alice works at Google on AI research.", "document_id": "doc-reprocess-test"}],
            request_context=request_context,
        )
        initial_unit_ids = retain_res[0]
        assert len(initial_unit_ids) > 0

        # Reprocess the document
        result = await memory.reprocess_document(
            bank_id=bank_id,
            document_id="doc-reprocess-test",
            request_context=request_context,
        )

        assert result is not None
        assert "operation_id" in result
        assert result["items_count"] == 1

        # Fetch units in database after reprocess via engine API
        units_page = await memory.list_memory_units(
            bank_id=bank_id,
            document_id="doc-reprocess-test",
            request_context=request_context,
        )
        reprocessed_unit_ids = [u["id"] for u in units_page["items"]]

        assert len(reprocessed_unit_ids) > 0
        # Old units must be replaced with newly extracted units
        assert set(reprocessed_unit_ids).isdisjoint(set(initial_unit_ids)), (
            f"Reprocess was a no-op! Units remained identical: {reprocessed_unit_ids}"
        )

        # Document retain_params must not persist force_reextract
        doc = await memory.get_document("doc-reprocess-test", bank_id, request_context=request_context)
        assert doc is not None
        retain_params = doc.get("retain_params") or {}
        assert "force_reextract" not in retain_params
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
async def test_force_reextract_flag_bypasses_delta_and_recovery(memory, request_context):
    """retain_batch_async with force_reextract=True bypasses delta retain and replaces units."""
    bank_id = f"test_force_reextract_{datetime.now(timezone.utc).timestamp()}"

    try:
        # Initial retain
        retain_res = await memory.retain_batch_async(
            bank_id=bank_id,
            contents=[{"content": "Bob lives in Paris and studies math.", "document_id": "doc-force-test"}],
            request_context=request_context,
        )
        initial_unit_ids = retain_res[0]
        assert len(initial_unit_ids) > 0

        # Retain with identical content but force_reextract=True
        re_retain_res = await memory.retain_batch_async(
            bank_id=bank_id,
            contents=[{"content": "Bob lives in Paris and studies math.", "document_id": "doc-force-test"}],
            force_reextract=True,
            request_context=request_context,
        )
        new_unit_ids = re_retain_res[0]
        assert len(new_unit_ids) > 0
        assert set(new_unit_ids).isdisjoint(set(initial_unit_ids)), (
            f"force_reextract did not replace units: {new_unit_ids}"
        )
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
async def test_normal_retain_unchanged_content_preserves_units(memory, request_context):
    """Normal retain (force_reextract=False) with unchanged content uses delta metadata-only update."""
    bank_id = f"test_normal_delta_{datetime.now(timezone.utc).timestamp()}"

    try:
        # Initial retain
        retain_res = await memory.retain_batch_async(
            bank_id=bank_id,
            contents=[{"content": "Charlie is a software engineer in Berlin.", "document_id": "doc-delta-test"}],
            request_context=request_context,
        )
        initial_unit_ids = retain_res[0]
        assert len(initial_unit_ids) > 0

        # Normal retain with identical content — should preserve existing units via delta retain
        await memory.retain_batch_async(
            bank_id=bank_id,
            contents=[{"content": "Charlie is a software engineer in Berlin.", "document_id": "doc-delta-test"}],
            request_context=request_context,
        )

        units_page = await memory.list_memory_units(
            bank_id=bank_id,
            document_id="doc-delta-test",
            request_context=request_context,
        )
        current_unit_ids = [u["id"] for u in units_page["items"]]

        assert set(current_unit_ids) == set(initial_unit_ids)
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)


@pytest.mark.asyncio
async def test_http_reprocess_replaces_memory_units(api_client, memory, request_context):
    """HTTP endpoint POST .../documents/{id}/reprocess end-to-end replaces memory units."""
    bank_id = f"test_http_reprocess_{datetime.now(timezone.utc).timestamp()}"

    try:
        # Retain via HTTP
        retain_resp = await api_client.post(
            f"/v1/default/banks/{bank_id}/memories",
            json={"items": [{"content": "Alice works at Google on AI.", "document_id": "doc-http-rep"}]},
        )
        assert retain_resp.status_code == 200

        list_resp = await api_client.get(
            f"/v1/default/banks/{bank_id}/memories/list",
            params={"document_id": "doc-http-rep"},
        )
        assert list_resp.status_code == 200
        initial_units = [u["id"] for u in list_resp.json()["items"]]
        assert len(initial_units) > 0

        # Reprocess via HTTP
        reprocess_resp = await api_client.post(f"/v1/default/banks/{bank_id}/documents/doc-http-rep/reprocess")
        assert reprocess_resp.status_code == 200
        assert reprocess_resp.json()["success"] is True

        # Check units after reprocess
        list_after_resp = await api_client.get(
            f"/v1/default/banks/{bank_id}/memories/list",
            params={"document_id": "doc-http-rep"},
        )
        assert list_after_resp.status_code == 200
        reprocessed_units = [u["id"] for u in list_after_resp.json()["items"]]

        assert len(reprocessed_units) > 0
        assert set(reprocessed_units).isdisjoint(set(initial_units))
    finally:
        await memory.delete_bank(bank_id, request_context=request_context)
