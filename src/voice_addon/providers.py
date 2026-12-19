"""Finding voice providers by name.

A provider registers itself as an entry point in the ``voice_addon.providers`` group,
in the ``pyproject.toml`` of whatever package holds it:

    [project.entry-points."voice_addon.providers"]
    myvoice = "my_package.voice:MyVoice"

The built-in ones are registered the same way, so a provider in another package is
found exactly like Gemini. What a provider class must offer is ``voice.Provider``.
"""

from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any

from voice_addon.voice import Provider

GROUP = "voice_addon.providers"
BUILT_IN = ("gemini",)  # shipped here, installed with the extra of the same name
NONE_INSTALLED = (
    'No voice provider is installed. Install one, for example: pip install "voice-addon[gemini]"'
)


def _registered() -> dict[str, Any]:
    return {point.name: point for point in entry_points(group=GROUP)}


def names() -> list[str]:
    """Every registered provider, installed or not."""
    return sorted(_registered())


def load(name: str) -> type:
    """The provider class registered under ``name``."""
    point = _registered().get(name.lower())
    if point is None:
        known = ", ".join(names()) or "none"
        raise ValueError(f"Unknown voice provider {name!r}. Known: {known}.")
    return point.load()


def is_available(name: str) -> bool:
    """Whether the packages the provider needs are installed."""
    try:
        cls = load(name)
    except Exception:  # noqa: BLE001 - a broken plugin counts as not there
        return False
    check = getattr(cls, "available", None)
    return bool(check()) if callable(check) else True


def available() -> list[str]:
    """The providers that can be used right now."""
    return [name for name in names() if is_available(name)]


def make(name: str | None = None, **options: Any) -> Provider:
    """A provider by name, or the only installed one when ``name`` is ``None``.

    ``options`` go to its constructor (``api_key``, ``model``, ``voice``, ``language``,
    ``transcriber``).
    """
    if name is None:
        ready = available()
        if not ready:
            raise ValueError(NONE_INSTALLED)
        if len(ready) > 1:
            raise ValueError(
                f"Several voice providers are installed ({', '.join(ready)}): "
                "pick one with provider=... or --provider."
            )
        name = ready[0]
    load(name)  # an unknown name says so
    if not is_available(name):
        hint = f': pip install "voice-addon[{name}]"' if name in BUILT_IN else "."
        raise ValueError(f"The voice provider {name!r} is not installed{hint}")
    return load(name)(**options)
