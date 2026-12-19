"""T-073. Offre expérimentale de taille fixe, uniquement sur canal authentifié."""
import struct

from .calibration import MAX_DELTA, MAX_KL, Verified
from .errors import ErrorCode, ProtocolError
from .prefill_codec import _size, prefer_mixed
from .protocol import Compression, Phase

OFFER = struct.Struct("!4sBB32sIQQ")
# version, phase, capacité, profil signé, positions, bits/s, coût local en ns


def offer(verified: Verified, rows, phase, link_bps, cost_ns, mode=Compression.INT8_MIXED):
    if (type(mode) is not Compression or mode not in (Compression.NONE, Compression.INT8_MIXED)
            or type(phase) is not Phase or phase not in (Phase.PREFILL, Phase.DECODE)
            or (phase is Phase.DECODE and mode is not Compression.NONE)):
        raise ProtocolError(ErrorCode.E_UNSUPPORTED, "phase ou compression interdite")
    _size(verified.profile, rows)
    if (type(link_bps) is not int or not 0 < link_bps < 2**63
            or type(cost_ns) is not int or not 0 <= cost_ns < 2**63):
        raise ProtocolError(ErrorCode.E_MALFORMED, "débit ou coût invalide")
    return OFFER.pack(b"T731", phase, mode, verified.digest, rows, link_bps, cost_ns)


def negotiate(verified: Verified, local, remote):
    """Chaque côté vérifie les deux offres avant de confirmer la décision."""
    parsed = []
    for packet in (local, remote):
        if type(packet) is not bytes or len(packet) != OFFER.size:
            raise ProtocolError(ErrorCode.E_MALFORMED, "taille d'offre incorrecte")
        version, phase, mode, digest, rows, bps, cost = OFFER.unpack(packet)
        if version != b"T731":
            raise ProtocolError(ErrorCode.E_UNSUPPORTED, "version inconnue")
        if digest != verified.digest:
            raise ProtocolError(ErrorCode.E_MANIFEST_MISMATCH, "désaccord de profil")
        try:
            phase, mode = Phase(phase), Compression(mode)
        except ValueError:
            raise ProtocolError(ErrorCode.E_UNSUPPORTED, "capacité inconnue") from None
        offer(verified, rows, phase, bps, cost, mode)
        parsed.append((phase, rows, bps, mode, cost))
    a, b = parsed
    if a[:3] != b[:3]:
        raise ProtocolError(ErrorCode.E_MALFORMED, "conditions de transfert différentes")
    if Compression.NONE in (a[3], b[3]):
        return Compression.NONE
    if prefer_mixed(verified.profile, rows, phase=phase, link_bps=bps,
                    encode_ms=a[4]/1e6, decode_ms=b[4]/1e6, kl=verified.kl,
                    delta_ppl=verified.delta_ppl, max_kl=MAX_KL, max_delta_ppl=MAX_DELTA):
        return Compression.INT8_MIXED
    return Compression.NONE
