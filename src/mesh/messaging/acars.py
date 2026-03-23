"""ACARS message handling — format, sequencing, deduplication, and ACK."""

from __future__ import annotations

import time
import uuid
import threading
from typing import Optional

from mesh.core.types import ACARSMessage


class MessageSequencer:
    """Track sequence numbers per (src, dst) pair."""

    def __init__(self) -> None:
        self._seqs: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()

    def next_seq(self, src: str, dst: str) -> int:
        with self._lock:
            key = (src, dst)
            seq = self._seqs.get(key, 0) + 1
            self._seqs[key] = seq
            return seq


class DeduplicationFilter:
    """Prevent duplicate message delivery using msg_id tracking."""

    def __init__(self, max_age_s: float = 600.0) -> None:
        self._seen: dict[str, float] = {}
        self._max_age = max_age_s
        self._lock = threading.Lock()

    def is_duplicate(self, msg_id: str) -> bool:
        with self._lock:
            self._purge()
            if msg_id in self._seen:
                return True
            self._seen[msg_id] = time.time()
            return False

    def _purge(self) -> None:
        cutoff = time.time() - self._max_age
        expired = [k for k, t in self._seen.items() if t < cutoff]
        for k in expired:
            del self._seen[k]


class ACKTracker:
    """Track pending acknowledgments for reliable delivery."""

    def __init__(self, timeout_s: float = 30.0) -> None:
        self._pending: dict[str, ACARSMessage] = {}
        self._timeout = timeout_s
        self._lock = threading.Lock()

    def expect_ack(self, msg: ACARSMessage) -> None:
        if msg.ack_required:
            with self._lock:
                self._pending[msg.msg_id] = msg

    def receive_ack(self, msg_id: str) -> bool:
        with self._lock:
            if msg_id in self._pending:
                del self._pending[msg_id]
                return True
            return False

    def get_timed_out(self) -> list[ACARSMessage]:
        now = time.time()
        with self._lock:
            timed_out = [
                msg
                for msg in self._pending.values()
                if now > msg.timestamp + self._timeout
            ]
            for msg in timed_out:
                del self._pending[msg.msg_id]
            return timed_out

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)


def create_message(
    src_icao: str,
    dst_icao: str,
    payload: bytes,
    sequencer: MessageSequencer,
    ack_required: bool = True,
) -> ACARSMessage:
    """Create a new ACARS message with proper sequencing."""
    return ACARSMessage(
        msg_id=str(uuid.uuid4()),
        src_icao=src_icao,
        dst_icao=dst_icao,
        payload=payload,
        seq=sequencer.next_seq(src_icao, dst_icao),
        timestamp=time.time(),
        ack_required=ack_required,
    )
