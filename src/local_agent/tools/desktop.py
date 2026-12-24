"""Future desktop automation interfaces (NOT implemented or enabled in MVP)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict


class DesktopActionSpec(BaseModel):
    """Contract placeholder for future permission-gated desktop UI actions."""

    model_config = ConfigDict(extra="forbid")

    action_type: str
    target_window: str | None = None
    parameters: dict[str, Any] = {}


class BaseDesktopController(ABC):
    """Abstract interface for future PyAutoGUI/accessibility desktop automation."""

    @abstractmethod
    def capture_screen(self) -> dict[str, Any]:
        """Capture the active screen as a stored artifact."""

    @abstractmethod
    def get_active_window(self) -> dict[str, Any]:
        """Return metadata about the active foreground window."""

    @abstractmethod
    def perform_action(self, action: DesktopActionSpec) -> dict[str, Any]:
        """Execute a strictly permission-checked desktop action."""


class DisabledDesktopController(BaseDesktopController):
    """MVP stub ensuring desktop control cannot run until explicitly implemented."""

    def capture_screen(self) -> dict[str, Any]:
        raise NotImplementedError("Desktop automation is planned for a future milestone.")

    def get_active_window(self) -> dict[str, Any]:
        raise NotImplementedError("Desktop automation is planned for a future milestone.")

    def perform_action(self, action: DesktopActionSpec) -> dict[str, Any]:
        raise NotImplementedError("Desktop automation is planned for a future milestone.")
