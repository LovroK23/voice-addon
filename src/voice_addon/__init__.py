"""voice-addon: a natural voice for any agent harness.

from voice_addon import VoiceAddon
from voice_addon.gemini import Gemini

VoiceAddon("npx -y @agentclientprotocol/codex-acp", provider=Gemini(api_key=key)).run()

The voice comes from a provider (``voice.Provider``): one speech-to-speech model, or
a ``Cascade`` made of speech to text, a text model and text to speech.
"""

__version__ = "0.5.0"

from voice_addon.addon import VoiceAddon
from voice_addon.cascade import Cascade
from voice_addon.remote import RemoteAudio
from voice_addon.voice import Provider, Transcriber, VoiceEngine

__all__ = [
    "Cascade",
    "Provider",
    "RemoteAudio",
    "Transcriber",
    "VoiceAddon",
    "VoiceEngine",
    "__version__",
]
