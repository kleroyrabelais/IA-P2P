"""Tests du dimensionnement mémoire (CDC §1.6, §3.5, §10)."""

from fractions import Fraction

import pytest

from p2pinfer.errors import AdmissionError, ErrorCode, P2PError
from p2pinfer.memory import (
    GIB, KIB, MIB, activation_bytes_per_token, boundary_journal_bytes, display_reserve,
    estimate_4bit_weights, head_return_bytes, kv_bytes, kv_bytes_per_token, m2_is_valid,
    output_head_bytes, output_head_compute_s, partition_vram_required, transfer_time_s,
    usable_vram,
)


# --- §10.2 ---
def test_kv_per_token_cdc_examples():
    assert kv_bytes_per_token(80, 8, 128, 2) == 327680 == 320 * KIB
    assert kv_bytes_per_token(20, 8, 128, 2) == 81920 == 80 * KIB


def test_kv_totals_cdc_examples():
    per = kv_bytes_per_token(80, 8, 128, 2)
    assert kv_bytes(per, 8192) == 2.5 * GIB
    assert kv_bytes(per, 131072) == 40 * GIB
    # §10.3 : étage 20 couches, 6000 tokens ≈ 470 Mio
    assert round(kv_bytes(81920, 6000) / MIB) == 469
    assert kv_bytes(81920, 1000, concurrency=3) == 3 * 81920 * 1000


@pytest.mark.parametrize("args", [(80, 8, 128, 3), (80, 0, 128, 2), (80, 8, 0, 2),
                                  (5000, 8, 128, 2), (-1, 8, 128, 2)])
def test_kv_per_token_rejects(args):
    with pytest.raises(AdmissionError):
        kv_bytes_per_token(*args)


@pytest.mark.parametrize("bad", [1.5, True, "8", None])
def test_rejects_non_int(bad):
    with pytest.raises(AdmissionError) as ei:
        kv_bytes_per_token(bad, 8, 128, 2)
    assert ei.value.code is ErrorCode.E_MALFORMED


def test_kv_bytes_limits():
    with pytest.raises(AdmissionError):
        kv_bytes(81920, 1 << 30)
    with pytest.raises(AdmissionError):
        kv_bytes(81920, 100, concurrency=0)


# --- §1.6 / §5.5 ---
def test_usable_vram():
    assert usable_vram(8 * GIB) == 7 * GIB                 # 10 % < 1 Gio
    assert usable_vram(16 * GIB) == 16 * GIB - (-(-16 * GIB // 10))
    assert usable_vram(10 * GIB) == 9 * GIB                # égalité
    assert usable_vram(512 * MIB) == 0
    assert display_reserve(24 * GIB) == -(-24 * GIB // 10)
    with pytest.raises(AdmissionError):
        usable_vram(-1)


def test_estimate_4bit():
    assert estimate_4bit_weights(10) == 6
    assert estimate_4bit_weights(13_000_000_000) == 7_800_000_000
    assert estimate_4bit_weights(11) == 7  # arrondi vers le haut


# --- §10.1 ---
def test_partition_breakdown():
    bd = partition_vram_required(weights=1000, kv_per_token=10, context=100, concurrency=2,
                                 activations=50, buffers=30, fragmentation=20)
    assert bd.kv == 2000
    assert bd.subtotal == 3100
    assert bd.margin == 310
    assert bd.total == 3410
    bd2 = partition_vram_required(1001, 0, 0, margin_frac=0.25)
    assert bd2.margin == 251  # ceil(250.25)
    assert bd2.margin_frac == Fraction(1, 4)


@pytest.mark.parametrize("m", [0.05, 0.0999, -1, 2, float("nan"), float("inf"), "x"])
def test_partition_margin_floor(m):
    with pytest.raises(AdmissionError):
        partition_vram_required(1000, 10, 10, margin_frac=m)


def test_partition_rejects_negative():
    with pytest.raises(AdmissionError):
        partition_vram_required(-1, 10, 10)
    with pytest.raises(P2PError):
        partition_vram_required(1, 10, 10, buffers=1 << 60)


# --- Règle M2 ---
def test_m2_profile_s_valid():
    w = estimate_4bit_weights(13_000_000_000)
    kv = kv_bytes(kv_bytes_per_token(40, 8, 128, 2), 4096)
    v = m2_is_valid(w, kv, 256 * MIB, [8 * GIB, 8 * GIB])
    assert v.valid, v.reasons
    assert not v.fits_single_host and v.fits_sum
    assert v.usable_per_host == (7 * GIB, 7 * GIB)
    assert v.required == w + kv + 256 * MIB + v.margin


def test_m2_fits_one_host_invalid():
    v = m2_is_valid(2 * GIB, 0, 0, [8 * GIB, 8 * GIB])
    assert not v.valid and v.fits_single_host
    assert any("seul hôte" in r for r in v.reasons)


def test_m2_too_big_invalid():
    v = m2_is_valid(20 * GIB, 0, 0, [8 * GIB, 8 * GIB])
    assert not v.valid and not v.fits_sum


def test_m2_margin_boundary():
    # base × 1,1 == Σ utile exactement : valide ; un octet de plus : invalide.
    usable = 2 * 7 * GIB
    base = usable * 10 // 11
    hosts = [8 * GIB, 8 * GIB]
    ok = m2_is_valid(base, 0, 0, hosts)
    assert ok.required <= usable and ok.valid
    big = m2_is_valid(base + 10, 0, 0, hosts)
    assert big.required > usable and not big.valid


def test_m2_margin_counts_toward_single_host():
    # sans marge le modèle tiendrait sur un hôte ; avec 10 % il ne tient plus.
    w = 7 * GIB - 100
    v = m2_is_valid(w, 0, 0, [8 * GIB, 8 * GIB])
    assert not v.fits_single_host and v.valid


def test_m2_single_host_list_invalid():
    v = m2_is_valid(10 * GIB, 0, 0, [8 * GIB])
    assert not v.valid


@pytest.mark.parametrize("hosts", [[], "8", None, [1.5, 2]])
def test_m2_rejects_bad_hosts(hosts):
    with pytest.raises(AdmissionError):
        m2_is_valid(1, 0, 0, hosts)


def test_m2_rejects_low_margin():
    with pytest.raises(AdmissionError):
        m2_is_valid(1, 0, 0, [8 * GIB, 8 * GIB], margin=0.05)


# --- §3.5 tête de sortie ---
def test_output_head_cdc_example():
    hb = output_head_bytes(128_000, 8192, 2)
    assert abs(hb / GIB - 2) < 0.1
    assert abs(output_head_bytes(128_000, 8192, 1) / GIB - 1) < 0.05
    assert abs(output_head_compute_s(hb, 500e9) - 0.004) < 0.0005
    assert abs(output_head_compute_s(hb, 50e9) - 0.040) < 0.005
    c = head_return_bytes("C", 128_000, 8192, 2)
    assert abs(c / KIB - 250) < 1
    assert abs(transfer_time_s(c, 20e6) - 0.100) < 0.005
    assert abs(transfer_time_s(c, 1e9) - 0.002) < 0.0005
    d = head_return_bytes("D", 128_000, 8192, 2)
    assert d == 16 * KIB
    assert abs(transfer_time_s(d, 20e6) - 0.0066) < 0.0002
    b = head_return_bytes("B", 128_000, 8192, 2, k=64)
    assert 0.3 * KIB < b < 0.6 * KIB
    assert head_return_bytes("A", 128_000, 8192, 2) == 4


def test_head_rejects():
    with pytest.raises(AdmissionError) as ei:
        head_return_bytes("Z", 10, 10, 2)
    assert ei.value.code is ErrorCode.E_UNSUPPORTED
    with pytest.raises(AdmissionError):
        head_return_bytes("B", 10, 10, 2, k=11)
    with pytest.raises(AdmissionError):
        output_head_compute_s(10, 0)
    with pytest.raises(AdmissionError):
        transfer_time_s(10, float("nan"))


# --- §3.2 / §10.5 ---
def test_activation_and_journal():
    assert activation_bytes_per_token(8192, 2) == 16 * KIB
    assert activation_bytes_per_token(8192, 4) == 32 * KIB
    assert boundary_journal_bytes(8192, 8192, 2) == 128 * MIB
    assert boundary_journal_bytes(4000, 8192, 2) == 62.5 * MIB
    assert boundary_journal_bytes(4000, 8192, 2, first_boundary=True) == 16000
    # ≈ 5 fois moins que le KV de l'étage
    assert kv_bytes(81920, 8192) == 640 * MIB == 5 * boundary_journal_bytes(8192, 8192, 2)
    with pytest.raises(AdmissionError):
        boundary_journal_bytes(10, 0, 2)


# --- régressions revue adversariale ---

@pytest.mark.parametrize("bad", ["1e999999999", "1e-1", " 0.1", "0.1\n", "nan", "inf", "1/10", "-0.1"])
def test_margin_str_strict_decimal(bad):
    with pytest.raises(AdmissionError) as ei:
        partition_vram_required(GIB, 0, 0, margin_frac=bad)
    assert ei.value.code is ErrorCode.E_MALFORMED


def test_margin_float_and_str_ok():
    assert partition_vram_required(1000, 0, 0, margin_frac=0.15).margin == 150
    assert partition_vram_required(1000, 0, 0, margin_frac="0.2").margin == 200


def test_huge_int_rate_refused_explicitly():
    with pytest.raises(AdmissionError):
        transfer_time_s(10, 10 ** 400)
    with pytest.raises(AdmissionError):
        output_head_compute_s(10, 10 ** 400)


# --- T-202 : cas limites supplémentaires (CDC §10.2, §3.5, §1.6) ---

def test_kv_cdc_example_80_layers_full_model():
    """§10.2 : 80 couches, 8 têtes KV, dim 128, FP16 → 320 Kio/token ; 2,5 Gio @8192 ; 40 Gio @131072."""
    per = kv_bytes_per_token(80, 8, 128, 2)
    assert per == 327_680
    assert kv_bytes(per, 8_192) == 2.5 * GIB
    assert kv_bytes(per, 131_072) == 40 * GIB
    # étage de 20 couches : 80 Kio/token (§10.2, §10.3)
    assert kv_bytes_per_token(20, 8, 128, 2) == 80 * KIB
    # §10.3 : 6 000 tokens sur un étage de 20 couches ≈ 470 Mio (NVMe à 3 Go/s ≈ 0,2 s)
    assert abs(kv_bytes(81_920, 6_000) / MIB - 469.0) < 0.5


def test_kv_zero_context_and_concurrency_bounds():
    assert kv_bytes(81_920, 0) == 0            # contexte nul : rien réservé
    assert kv_bytes(0, 8_192) == 0             # KV nul : pas d'erreur, total nul
    with pytest.raises(AdmissionError):
        kv_bytes(81_920, 100, concurrency=-1)
    with pytest.raises(AdmissionError):
        kv_bytes_per_token(80, 8, 128, 0)      # bytes_per_value=0 hors plage


def test_usable_vram_boundaries():
    from p2pinfer.memory import usable_vram as uv
    assert uv(0) == 0                           # borne basse : pas d'erreur, borné à 0
    assert uv(1) == 0                             # 1 octet : réserve max(1 Gio, 0) → 0
    assert uv(10 * GIB) == 9 * GIB                 # 10 % == 1 Gio : égalité exacte
    assert uv(10 * GIB + 1) == 10 * GIB + 1 - (-(-(10 * GIB + 1) // 10))
    with pytest.raises(AdmissionError):
        uv(True)                                    # bool refusé (pas un entier acceptable)
    with pytest.raises(AdmissionError):
        uv(1 << 51)                                  # au-delà de MAX_BYTES (1 Pio)


def test_display_reserve_never_below_1gib():
    from p2pinfer.memory import display_reserve as dr
    assert dr(1) == GIB                             # plancher : max(1 Gio, 10 %)
    assert dr(10 * GIB) == GIB                        # 10 % == 1 Gio
    assert dr(11 * GIB) == -(-11 * GIB // 10) > GIB   # au-delà, 10 % domine


def test_head_option_b_k_bounds():
    """§3.5 option B : top-k borné par min(MAX_TOPK, vocab)."""
    assert head_return_bytes("B", 128_000, 8192, 2, k=1) == 1 * (4 + 2)
    assert head_return_bytes("B", 128_000, 8192, 2, k=64) == 64 * (4 + 2)
    # k > vocab : refus explicite (k est borné à [1, min(MAX_TOPK, vocab)])
    with pytest.raises(AdmissionError):
        head_return_bytes("B", 10, 8192, 2, k=64)
    with pytest.raises(AdmissionError):
        head_return_bytes("B", 10, 8192, 2, k=0)      # k >= 1 requis
    with pytest.raises(AdmissionError):
        head_return_bytes("B", 10, 8192, 2, k=True)   # bool refusé


def test_head_option_a_constant_and_c_d_scaling():
    """§3.5 : A constant (4 o), C = vocab×b, D = d×b."""
    assert head_return_bytes("A", 1, 1, 1) == 4
    assert head_return_bytes("A", 128_000, 8192, 4) == 4   # indépendant de vocab/d/b
    assert head_return_bytes("C", 128_000, 8192, 1) == 128_000
    assert head_return_bytes("D", 128_000, 8192, 4) == 8192 * 4


def test_head_compute_and_transfer_zero_bytes():
    assert output_head_compute_s(0, 500e9) == 0.0
    assert transfer_time_s(0, 20e6) == 0.0
    with pytest.raises(AdmissionError):
        transfer_time_s(0, 0)                           # débit <= 0 refusé
    with pytest.raises(AdmissionError):
        transfer_time_s(-1, 20e6)


def test_m2_margin_one_is_allowed():
    """marge = 1 (100 %) est la borne haute autorisée (§1.6 : marge >= 10 %)."""
    v = m2_is_valid(1 * GIB, 0, 0, [8 * GIB, 8 * GIB], margin=1)
    assert v.margin == 1 * GIB and v.required == 2 * GIB
    with pytest.raises(AdmissionError):
        m2_is_valid(1, 0, 0, [8 * GIB, 8 * GIB], margin="1.000000000001")  # > 1 refusé


def test_m2_hosts_count_bounds():
    with pytest.raises(AdmissionError):
        m2_is_valid(1, 0, 0, list(range(1025)))          # > MAX_HOSTS hôtes


def test_estimate_4bit_zero_and_max():
    assert estimate_4bit_weights(0) == 0
    with pytest.raises(AdmissionError):
        estimate_4bit_weights(-1)
    with pytest.raises(AdmissionError):
        estimate_4bit_weights(1 << 45)                   # > MAX_PARAMS


def test_partition_vram_zero_everything():
    bd = partition_vram_required(0, 0, 0, concurrency=1)
    assert bd.total == 0 and bd.margin == 0


def test_boundary_journal_first_boundary_ignores_bpv():
    """§10.5 : première frontière = 4 o/token (ids de token), indépendamment de b."""
    assert boundary_journal_bytes(8_192, 8192, 2, first_boundary=True) == 8_192 * 4
    assert boundary_journal_bytes(8_192, 8192, 4, first_boundary=True) == 8_192 * 4
    with pytest.raises(AdmissionError):
        boundary_journal_bytes(-1, 8192, 2)
