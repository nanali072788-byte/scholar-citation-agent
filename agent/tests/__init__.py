"""Offline deterministic test package for the agent (`agent/tests`).

Importing `agent.tests` activates the offline zero-network socket guard so offline tests
never access the network even when `.env` is configured in the repository root.
Live gateway integration tests live under `agent/tests/live/`.
"""
from __future__ import annotations

from ._offline_guard import install_offline_network_guard

install_offline_network_guard()
