"""FlashAttention reference implementations with explicit, testable backends."""
from .api import AttentionInfo, flash_attention
from .backends import BackendStatus, BackendUnavailableError, backend_status

__version__ = "0.1.0"
__all__ = ["AttentionInfo", "BackendStatus", "BackendUnavailableError", "backend_status", "flash_attention"]
