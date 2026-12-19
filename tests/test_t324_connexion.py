import json

import pytest

from bench import t324_connexion as bench
from p2pinfer.errors import ErrorCode


@pytest.mark.parametrize("args", [(0, 1, 1), (2001, 1, 1), (1, 0, 1), (1, 1, 11)])
def test_bounds(args):
    with pytest.raises(ValueError):
        bench.run(*args)


def test_each_case_has_its_own_outcome_and_no_address():
    pytest.importorskip("noise.connection")
    report = bench.run(3, 2, 1)
    cases = report["cas"]
    # Sous Windows, un pare-feu peut faire expirer le port fermé : le banc le signale, le test l'admet.
    assert all(cases[name]["conforme"] for name in ("connexion", "refus_par_le_pair", "refus_local"))
    assert set(cases["port_ferme"]["attempts"]["direct"]) <= {"tcp_refused", "tcp_timeout"}
    assert cases["connexion"]["ok"]["handshake_ms"]["count"] == 3
    assert cases["refus_par_le_pair"]["issues_du_pair"] == {"E_UNTRUSTED": 2}
    assert cases["refus_par_le_pair"]["failed"]["handshake_closed"]["tcp_ms"]["count"] == 2
    assert cases["refus_local"]["failed"] == {} == cases["refus_par_le_pair"]["ok"]
    assert all(case["fallback"] == "not_attempted" for case in cases.values())
    assert bench.HOST not in json.dumps(report)


def test_peer_failure_is_not_an_identity_refusal(monkeypatch):
    pytest.importorskip("noise.connection")
    real = bench._Channel

    def broken(sock, route, initiator):
        if not route.approved and route.profile is bench.PrivacyProfile.TRUSTED:
            raise bench.P2PError(ErrorCode.E_INTERNAL, "panne")
        return real(sock, route, initiator)

    monkeypatch.setattr(bench, "_Channel", broken)
    case = bench.run(1, 1, 1)["cas"]["refus_par_le_pair"]
    assert case["attempts"] == {"direct": {"handshake_closed": 1}} and not case["conforme"]
