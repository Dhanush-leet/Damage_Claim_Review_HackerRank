import os
import json
import threading
from datetime import datetime
from typing import Optional, Dict, Any

class StructuredLogger:
    _lock = threading.Lock()

    def __init__(self, log_file_path: str = "logs/log.txt"):
        self.log_file_path = log_file_path
        # Ensure parent directories exist
        log_dir = os.path.dirname(self.log_file_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def log_agent_call(
        self,
        claim_id: str,
        agent_name: str,
        prompt: str,
        response: str,
        decision: Optional[str] = None,
        latency_ms: Optional[float] = None,
        tokens_used: Optional[int] = None,
        metadata: Optional[dict] = None
    ):
        """
        Logs a detailed agent execution entry.
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "claim_id": claim_id,
            "agent_name": agent_name,
            "prompt": prompt,
            "response": response,
            "decision": decision,
            "latency_ms": latency_ms,
            "tokens_used": tokens_used,
            "metadata": metadata or {}
        }
        
        with self._lock:
            with open(self.log_file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def log_info(self, message: str, claim_id: Optional[str] = None):
        """Logs general information messages."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "claim_id": claim_id,
            "level": "INFO",
            "message": message
        }
        with self._lock:
            with open(self.log_file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def log_error(self, message: str, claim_id: Optional[str] = None, exception: Optional[str] = None):
        """Logs error entries."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "claim_id": claim_id,
            "level": "ERROR",
            "message": message,
            "exception": exception
        }
        with self._lock:
            with open(self.log_file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
