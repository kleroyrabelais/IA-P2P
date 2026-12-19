"""Politique expérimentale E8 pour chaque destinataire du flux résiduel M1."""
from .errors import AdmissionError, ErrorCode
from .protocol import PrivacyProfile


def require_placement(profile: PrivacyProfile, depth: int, *, local: bool, member: bool,
                      approved: bool, sensitive: bool) -> None:
    """Contrôler avant chaque envoi. Les faits de confiance viennent du client."""
    if (type(profile) is not PrivacyProfile or type(depth) is not int
            or any(type(v) is not bool for v in (local, member, approved, sensitive))):
        raise AdmissionError(ErrorCode.E_MALFORMED)
    if not 0 <= depth <= 28:
        raise AdmissionError(ErrorCode.E_LIMIT)
    if local:
        return
    if (profile in (PrivacyProfile.PUBLIC, PrivacyProfile.LOCAL)
            or not member or not 25 <= depth <= 27
            or ((sensitive or profile is PrivacyProfile.TRUSTED) and not approved)):
        raise AdmissionError(ErrorCode.E_UNTRUSTED)


def require_stage(profile: PrivacyProfile, start: int, end: int, *, local: bool, member: bool,
                  approved: bool, sensitive: bool) -> None:
    """Valider [start, end) avant attribution, y compris la sortie visible du bloc."""
    if type(start) is not int or type(end) is not int or start >= end:
        raise AdmissionError(ErrorCode.E_MALFORMED)
    for depth in (start, end):
        require_placement(profile, depth, local=local, member=member,
                          approved=approved, sensitive=sensitive)
