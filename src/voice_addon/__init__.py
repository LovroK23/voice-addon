"""voice-addon: a natural voice for any agent harness.

from voice_addon import VoiceAddon

VoiceAddon("npx -y @agentclientprotocol/codex-acp", api_key=key).run()
"""

__version__ = "0.0.1"

from voice_addon.addon import VoiceAddon

__all__ = ["VoiceAddon", "__version__"]
