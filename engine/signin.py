"""Local sign-in for the official Higgsfield MCP server.

The MCP SDK runs PKCE, listens on loopback, checks state and issuer, and
refreshes the session. No browser credential belongs in the repository.
"""

from __future__ import annotations

import asyncio
import webbrowser
from pathlib import Path

from mcp.client.oauth import FileOAuthStore, OAuthApp, ServerSettings, UserAuth, authorize_in_browser

from mcp_client import HIGGSFIELD_MCP_URL, HIGGSFIELD_OAUTH_ISSUER

# jsDelivr serves this public GitHub file as application/json. It contains no secrets.
CLIENT_ID = "https://cdn.jsdelivr.net/gh/maschad96/blood-studio@main/docs/client-metadata.json"
CALLBACK = "http://127.0.0.1:53729/{issuer_hash}/callback"


async def _open_url(url: str) -> None:
    # Do not echo the authorization URL to the worker's JSON event stream.
    if not await asyncio.to_thread(webbrowser.open, url):
        raise RuntimeError("Could not open a browser. Check your default browser and try Connect again.")


def account(directory: Path) -> UserAuth:
    app = OAuthApp(
        "Blood Studio",
        store=FileOAuthStore(directory / "session", encryption_key=None),
        redirect_uri=CALLBACK,
        client_metadata_url=CLIENT_ID,
        server_settings={
            HIGGSFIELD_MCP_URL: ServerSettings(
                client_registration="metadata_document",
                issuer=HIGGSFIELD_OAUTH_ISSUER,
                resource=HIGGSFIELD_MCP_URL,
                scopes=("openid", "email", "offline_access"),
            )
        },
    )
    return app.auth(HIGGSFIELD_MCP_URL, user_id="local")


async def session(directory: Path, *, interactive: bool) -> UserAuth | None:
    """Only a deliberate click on Connect can open a browser."""
    if not interactive and not (directory / "session").is_dir():
        return None
    auth = account(directory)
    if interactive:
        await authorize_in_browser(auth, open_url=_open_url)
    elif await auth.get_tokens() is None:
        return None
    return auth
