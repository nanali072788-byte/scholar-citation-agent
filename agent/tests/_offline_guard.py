"""Zero-network enforcement guard for all offline deterministic `agent/tests/test_*.py` suites.

Guarantees that running `python -m unittest discover -s agent/tests -v` NEVER opens a network
socket or reads live `.env` credentials to talk to external services — even when `.env` is
present and populated in the repository root.

Allows anonymous in-process `AF_UNIX` `socket.socketpair()` file descriptors required by Python's
`asyncio` selector event loop self-pipe while blocking all `AF_INET`/`AF_INET6` sockets, DNS
resolution (`getaddrinfo`), `create_connection`, and outbound `.connect()` calls.
"""
from __future__ import annotations

import os
import socket
from typing import Any

_GUARD_INSTALLED = False
_ORIG_SOCKET = socket.socket
_ORIG_CREATE_CONNECTION = socket.create_connection
_ORIG_GETADDRINFO = socket.getaddrinfo
_AF_UNIX = getattr(socket, "AF_UNIX", None)


def _blocked_network_call(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError(
        "Network access is strictly forbidden in offline deterministic agent tests "
        "(live gateway tests must run via `python -m unittest discover -s agent/tests/live -v`)."
    )


class _OfflineGuardedSocket(_ORIG_SOCKET):  # type: ignore[misc]
    """Blocks all IPv4/IPv6 network sockets and any external `.connect()` call."""

    def __init__(
        self,
        family: int = -1,
        type: int = -1,
        proto: int = -1,
        fileno: int | None = None,
    ) -> None:
        eff_family = socket.AF_INET if family == -1 else family
        if _AF_UNIX is not None and eff_family == _AF_UNIX and fileno is not None:
            # Allow anonymous local `socket.socketpair()` self-pipe used by `asyncio` event loops.
            super().__init__(family, type, proto, fileno)
            return
        _blocked_network_call(family, type, proto, fileno)

    def connect(self, address: Any) -> None:
        _blocked_network_call(address)

    def connect_ex(self, address: Any) -> int:
        _blocked_network_call(address)
        return 1

    def sendto(self, *args: Any, **kwargs: Any) -> int:
        _blocked_network_call(*args, **kwargs)
        return 0


def install_offline_network_guard() -> None:
    """Disable `.env` auto-loading and block outbound TCP/UDP/DNS sockets in offline tests."""
    global _GUARD_INSTALLED
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    os.environ["AGENT_OFFLINE_ONLY"] = "1"
    # Scrub live LLM/API keys from process env during offline test runs so no code path can
    # accidentally dispatch live paid requests even if `.env` was loaded earlier.
    for env_key in ("LLM_API_KEY", "OPENALEX_API_KEY", "S2_API_KEY"):
        os.environ.pop(env_key, None)

    if not _GUARD_INSTALLED:
        socket.socket = _OfflineGuardedSocket  # type: ignore[assignment]
        socket.create_connection = _blocked_network_call  # type: ignore[assignment]
        socket.getaddrinfo = _blocked_network_call  # type: ignore[assignment]
        _GUARD_INSTALLED = True
