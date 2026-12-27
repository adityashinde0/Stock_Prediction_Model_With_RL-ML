"""
Artifact Integrity Helpers
Provides fail-closed SHA-256 sidecar creation and verification for persisted ML/DL checkpoints.
"""

import hashlib
import hmac
import logging
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger("ArtifactIntegrity")

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_sidecar_path(artifact_path: Path) -> Path:
    """Returns the canonical `.sha256` sidecar path alongside `artifact_path`."""
    return artifact_path.with_name(f"{artifact_path.name}.sha256")


def write_sha256_sidecar(artifact_path: Path) -> Path:
    """Computes the SHA-256 digest of `artifact_path` and writes its `.sha256` sidecar."""
    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest().lower()
    sidecar_path = sha256_sidecar_path(artifact_path)
    sidecar_path.write_text(f"{digest}  {artifact_path.name}\n", encoding="utf-8")
    return sidecar_path


def verify_sha256_sidecar(
    artifact_path: Path,
    log: Optional[logging.Logger] = None,
) -> bool:
    """
    Verifies `artifact_path` against its `.sha256` sidecar.

    - If no sidecar exists: logs a warning and returns True (legacy checkpoint compatibility).
    - If the sidecar is unreadable, malformed, or mismatched: logs an error and returns False.
    """
    active_logger = log or logger
    sidecar_path = sha256_sidecar_path(artifact_path)
    if not sidecar_path.exists():
        active_logger.warning(
            f"No SHA-256 sidecar found at {sidecar_path}; "
            f"loading legacy/unverified checkpoint {artifact_path.name}."
        )
        return True

    try:
        content = sidecar_path.read_text(encoding="utf-8").strip()
    except Exception as exc:
        active_logger.error(f"Failed to read SHA-256 sidecar {sidecar_path}: {exc}")
        return False

    tokens = content.split()
    if not tokens or not _SHA256_HEX_RE.match(tokens[0]):
        active_logger.error(
            f"Malformed SHA-256 sidecar {sidecar_path}: expected 64-char hex digest."
        )
        return False

    expected_hex = tokens[0].lower()
    try:
        actual_hex = hashlib.sha256(artifact_path.read_bytes()).hexdigest().lower()
    except Exception as exc:
        active_logger.error(f"Failed to hash artifact {artifact_path}: {exc}")
        return False

    if not hmac.compare_digest(actual_hex, expected_hex):
        active_logger.error(
            f"SHA-256 mismatch for {artifact_path.name}: "
            f"expected {expected_hex}, got {actual_hex}. Refusing to deserialize."
        )
        return False
    return True
