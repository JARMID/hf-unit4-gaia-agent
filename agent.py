"""Root entrypoint exposing GaiaAgent and BasicAgent for Hugging Face Unit 4."""

from gaia_agent.orchestrator import AgentConfig, GaiaAgent

BasicAgent = GaiaAgent

__all__ = ["AgentConfig", "BasicAgent", "GaiaAgent"]
