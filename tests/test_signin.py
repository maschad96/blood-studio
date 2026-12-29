"""Exercise browser sign-in against a fake issuer without sending credentials or opening a browser."""

import asyncio
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
import signin  # noqa: E402
import worker  # noqa: E402


def test_first_launch_is_quiet(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("First launch should not create a session")

    monkeypatch.setattr(signin, "account", unexpected)
    assert asyncio.run(signin.session(tmp_path, interactive=False)) is None
    assert not (tmp_path / "session").exists()


def test_browser_flow_and_saved_session(tmp_path, monkeypatch):
    metadata = json.loads((ROOT / "docs/client-metadata.json").read_text())
    issuer = signin.HIGGSFIELD_OAUTH_ISSUER
    resource = signin.HIGGSFIELD_MCP_URL
    assert metadata["client_id"] == signin.CLIENT_ID
    assert metadata["token_endpoint_auth_method"] == "none"

    def server(request):
        url = str(request.url)
        if url == resource:
            return httpx2.Response(401, headers={"WWW-Authenticate": 'Bearer realm="MCP"'})
        if url.endswith("/.well-known/oauth-protected-resource/mcp"):
            return httpx2.Response(200, json={"resource": resource, "authorization_servers": [issuer]})
        if url.endswith("/.well-known/oauth-authorization-server/_clerk"):
            return httpx2.Response(200, json={
                "issuer": issuer,
                "authorization_endpoint": issuer + "/authorize",
                "token_endpoint": issuer + "/token",
                "code_challenge_methods_supported": ["S256"],
                "response_types_supported": ["code"],
                "client_id_metadata_document_supported": True,
                "authorization_response_iss_parameter_supported": True,
            })
        assert url == issuer + "/token"
        fields = parse_qs(request.content.decode())
        assert fields["code"] == ["test-code"]
        assert fields["redirect_uri"] == metadata["redirect_uris"]
        assert fields["client_id"] == [signin.CLIENT_ID]
        assert fields["code_verifier"]
        return httpx2.Response(200, json={
            "access_token": "test-access", "token_type": "Bearer", "expires_in": 3600,
        })

    def client():
        return httpx2.AsyncClient(transport=httpx2.MockTransport(server))

    sdk = signin.OAuthApp
    monkeypatch.setattr(signin, "OAuthApp", lambda *a, **kw: sdk(*a, http_client_factory=client, **kw))
    opened = []

    async def simulate_browser(url):
        # The SDK opens a single-use loopback URL that redirects to the issuer.
        assert urlsplit(url).hostname == "127.0.0.1"
        async with httpx2.AsyncClient(trust_env=False, follow_redirects=False) as local:
            redirect = await local.get(url)
        parts = urlsplit(redirect.headers["location"])
        fields = parse_qs(parts.query)
        assert parts.hostname == "higgsfield.ai"
        assert fields["client_id"] == [signin.CLIENT_ID]
        assert fields["redirect_uri"] == metadata["redirect_uris"]
        assert fields["code_challenge_method"] == ["S256"]
        assert set(fields["scope"][0].split()) == {"openid", "email", "offline_access"}
        opened.append(parts.path)
        await submit_callback(
            fields["redirect_uri"][0] + "?" + urlencode({
                "code": "test-code", "state": fields["state"][0], "iss": issuer,
            })
        )

    async def submit_callback(callback):
        assert urlsplit(callback).hostname == "127.0.0.1"
        async with httpx2.AsyncClient(trust_env=False) as local:
            reply = await local.get(callback)
            assert reply.status_code == 200

    async def exercise():
        auth = await signin.session(tmp_path, interactive=True)
        assert await auth.get_access_token() == "test-access"
        restored = await signin.session(tmp_path, interactive=False)
        assert await restored.get_access_token() == "test-access"
        assert len(opened) == 1

    monkeypatch.setattr(signin, "_open_url", simulate_browser)
    asyncio.run(exercise())


def test_browser_failure_is_private(tmp_path, monkeypatch):
    async def canceled(*args, **kwargs):
        raise RuntimeError("test-only callback detail")

    monkeypatch.setattr(signin, "session", canceled)
    client = worker.HiggsfieldMCPClient(
        endpoint=signin.HIGGSFIELD_MCP_URL, auth_token="", api_key="", api_secret="",
        catalog_cache_path=tmp_path / "catalog.json"
    )
    events = []
    studio = worker.Studio(tmp_path / "projects", tmp_path / "cache", events.append, client=client)
    asyncio.run(studio.handle({"cmd": "connect"}))
    assert not studio.connecting
    assert "Sign-in did not finish" in str(events)
    assert "test-only callback detail" not in str(events)
