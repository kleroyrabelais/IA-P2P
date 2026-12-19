"""T-085. Installation locale de référence à deux versions, sans exécution."""

import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import Struct

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

LIMIT = 4 * 1024 * 1024
MANIFEST = Struct(">8sBQ I32s")
MAGIC = b"P2Pupd01"
CHANNELS = ("stable", "beta")
MAX_STATE = 2 * (MANIFEST.size + 64 + LIMIT)
STAGES = ("verified", "opened", "partial", "written", "synced", "closed", "committed")


class UpdateError(ValueError):
    """Refus explicite du paquet ou de l'état local."""


@dataclass(frozen=True)
class Release:
    version: int
    package: bytes

    @property
    def payload(self):
        return self.package[MANIFEST.size + 64:]


def manifest(channel: str, version: int, payload: bytes) -> bytes:
    if channel not in CHANNELS or type(version) is not int or not 0 < version < 2**64:
        raise UpdateError("E_VERSION")
    if type(payload) is not bytes or not 0 < len(payload) <= LIMIT:
        raise UpdateError("E_MANIFEST_MISMATCH")
    return MANIFEST.pack(MAGIC, CHANNELS.index(channel), version, len(payload),
                         sha256(payload).digest())


@dataclass(frozen=True)
class Installation:
    root: Path
    key: Ed25519PublicKey
    channel: str = "stable"
    revoked: frozenset[int] = frozenset()

    def _parse(self, data: bytes) -> tuple[Release, bytes]:
        start = MANIFEST.size + 64
        if type(data) is not bytes or not start < len(data) <= MAX_STATE:
            raise UpdateError("E_MANIFEST_MISMATCH")
        magic, channel, version, size, digest = MANIFEST.unpack_from(data)
        end = start + size
        if magic != MAGIC or not 0 < size <= LIMIT or end > len(data):
            raise UpdateError("E_MANIFEST_MISMATCH")
        try:
            self.key.verify(data[MANIFEST.size:start], data[:MANIFEST.size])
        except InvalidSignature:
            raise UpdateError("E_UNTRUSTED") from None
        if not version or channel >= len(CHANNELS) or CHANNELS[channel] != self.channel:
            raise UpdateError("E_VERSION")
        if sha256(data[start:end]).digest() != digest:
            raise UpdateError("E_MANIFEST_MISMATCH")
        return Release(version, data[:end]), data[end:]

    def _state(self):
        with (self.root / "installed").open("rb") as stream:
            active, rest = self._parse(stream.read(MAX_STATE + 1))
        backup = None
        if rest:
            backup, rest = self._parse(rest)
            if rest or backup.version == active.version:
                raise UpdateError("E_MANIFEST_MISMATCH")
        return active, backup

    def _allowed(self, release):
        if release.version in self.revoked:
            raise UpdateError("E_VERSION")
        return release

    def recover(self) -> Release:
        # Un fichier en préparation n'est jamais candidat au démarrage.
        return self._allowed(self._state()[0])

    def install(self, package: bytes, *, initial=False, checkpoint=lambda stage: None):
        candidate, rest = self._parse(package)
        if rest:
            raise UpdateError("E_MANIFEST_MISMATCH")
        self._allowed(candidate)
        if initial:
            if (self.root / "installed").exists():
                raise UpdateError("E_VERSION")
            active = None
        else:
            active, backup = self._state()
            if candidate.version <= max(active.version, backup.version if backup else 0):
                raise UpdateError("E_VERSION")
        self._commit(candidate, active, checkpoint)

    def restore(self, *, checkpoint=lambda stage: None):
        active, backup = self._state()
        if backup is None or backup.version >= active.version:
            raise UpdateError("E_VERSION")
        self._commit(self._allowed(backup), active, checkpoint)

    def _commit(self, candidate, backup, checkpoint):
        checkpoint("verified")
        pending = self.root / "pending"
        with pending.open("wb") as stream:
            checkpoint("opened")
            split = len(candidate.package) // 2
            stream.write(candidate.package[:split])
            stream.flush()
            checkpoint("partial")
            stream.write(candidate.package[split:])
            if backup:
                stream.write(backup.package)
            stream.flush()
            checkpoint("written")
            os.fsync(stream.fileno())
            checkpoint("synced")
        checkpoint("closed")
        os.replace(pending, self.root / "installed")
        checkpoint("committed")
