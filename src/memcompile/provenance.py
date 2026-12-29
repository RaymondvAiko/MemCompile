"""Immutable byte-offset source provenance references."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True)
class SourceRef:
    """Exact pointer into an immutable append-only source turn."""

    record_id: str
    start_byte: int
    end_byte: int
    thread: str = "default"
    offset: int = 0
    line_lo: int = 1
    line_hi: int = 1
    revision: str = ""

    def cite(self) -> str:
        """Compact human- and tool-readable provenance locator."""
        return f"{self.record_id}:L{self.line_lo}-{self.line_hi}"

    def resolve(self, raw_bytes: bytes) -> str:
        """Recover the exact original UTF-8 text from authoritative source bytes."""
        if self.start_byte < 0 or self.end_byte < self.start_byte or self.end_byte > len(raw_bytes):
            raise ValueError(f"SourceRef byte range [{self.start_byte}, {self.end_byte}) out of bounds ({len(raw_bytes)})")
        if self.revision and sha256(raw_bytes).hexdigest() != self.revision:
            raise ValueError(f"Source revision mismatch for {self.record_id}")
        return raw_bytes[self.start_byte : self.end_byte].decode("utf-8", errors="strict")

    def verify(self, raw_bytes: bytes, excerpt: str) -> bool:
        """Return True iff excerpt is an exact verbatim substring of the resolved source range."""
        if not excerpt:
            return False
        try:
            resolved = self.resolve(raw_bytes)
        except (ValueError, UnicodeDecodeError):
            return False
        norm_resolved = resolved.replace("\r\n", "\n")
        norm_excerpt = excerpt.replace("\r\n", "\n")
        return norm_excerpt in norm_resolved
