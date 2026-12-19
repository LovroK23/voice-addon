"""voice-addon: a natural voice for any agent harness.

from voice_addon import VoiceAddon
from voice_addon.gemini import Gemini

VoiceAddon("npx -y @agentclientprotocol/codex-acp", provider=Gemini(api_key=key)).run()

The voice comes from a provider (``voice.Provider``); Gemini is the first.
"""

__version__ = "0.4.0"

from voice_addon.addon import VoiceAddon
from voice_addon.remote import RemoteAudio
from voice_addon.voice import Provider, Transcriber, VoiceEngine

__all__ = [
    "Provider",
    "RemoteAudio",
    "Transcriber",
    "VoiceAddon",
    "VoiceEngine",
    "__version__",
]
