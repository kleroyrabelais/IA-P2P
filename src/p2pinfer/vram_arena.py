"""Arène VRAM bornée d'un worker CUDA : borne d'allocateur, admission KV, surveillance (CDC §5.5).

Le quota VRAM d'un worker (``QuotaSpec.vram_bytes``) est appliqué en trois temps :

1. **avant le chargement des poids** : l'arène doit tenir dans la VRAM utile de l'hôte
   (totale − réserve d'affichage) et contenir les poids de la partition, estimés depuis la
   configuration épinglée ; sinon ``E_NO_CAPACITY`` sans allocation de poids. Puis l'allocateur
   PyTorch est borné à l'arène (``cap_torch_allocator``) : une allocation au-delà lève
   ``OutOfMemoryError``, convertie en ``E_NO_CAPACITY`` par le moteur ;
2. **après le chargement** : la capacité KV vaut ``arène − mémoire réservée par l'allocateur``.
   Chaque réservation KV prend un bail :class:`~p2pinfer.host_quota.VramGuard` ; une
   réservation qui dépasserait l'arène est refusée (``E_NO_CAPACITY``) avant allocation ;
3. **en service** : le garde sonde la VRAM toutes les secondes ; sous pression externe il
   refuse les nouvelles admissions (``E_NO_CAPACITY``) et vide le cache de l'allocateur.

Limites (voir ``docs/quotas.md``) : contexte CUDA et workspace cuBLAS hors borne de
l'allocateur ; les activations transitoires d'un forward ne prennent pas de bail (un
dépassement lève ``OutOfMemoryError`` sous la borne, converti en ``E_NO_CAPACITY``).

Ce module n'importe torch que dans :meth:`VramArena.for_m1_cuda` (testable sans GPU).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

from p2pinfer.errors import AdmissionError, EngineError, ErrorCode
from p2pinfer.host_quota import (CUDA_CONTEXT_MARGIN_BYTES, DEFAULT_PROBE_PERIOD_S, MIN_VRAM_BYTES,
                                 VramGuard, VramSample, nvidia_smi_probe)
from p2pinfer.memory import GIB, MAX_BYTES, display_reserve, usable_vram

# Commit RAM hôte d'un worker M1 hors VRAM (import torch + transformers, tenseur CPU transitoire
# du plus gros poids, journaux) sous Job Object Windows. Mesuré par test_vram_arena_gpu
# (P2P_GPU_TESTS=1) et arrondi avec marge : voir docs/quotas.md.
M1_WORKER_HOST_RAM_BYTES = 12 * GIB

LEASE_TTL_S = 30.0   # bail confirmé dès l'allocation KV réussie : le TTL ne court qu'entre les deux


def _err(code: ErrorCode, msg: str) -> AdmissionError:
    return AdmissionError(code, msg)


def _int_bytes(name: str, value: object, lo: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _err(ErrorCode.E_MALFORMED, f"{name} doit être un entier d'octets")
    if not lo <= value <= MAX_BYTES:
        raise _err(ErrorCode.E_LIMIT, f"{name}={value} hors de [{lo}, {MAX_BYTES}]")
    return value


# ---------------------------------------------------------------------------------------------
# Tailles M1 (profil épinglé QwenM1Config, BF16)
# ---------------------------------------------------------------------------------------------


def m1_stage_weight_bytes(start: int, end: int) -> int:
    """Octets BF16 des poids de la partition M1 ``[start, end)``, calculés depuis la configuration."""
    from p2pinfer.model import PartitionSpec
    from p2pinfer.qwen_m1 import QwenM1Config

    cfg = QwenM1Config().validate()
    PartitionSpec(start, end, start == 0, end == cfg.n_layers).validate(cfg)
    if start == end:
        raise EngineError(ErrorCode.E_UNSUPPORTED, "M1 exige au moins une couche")
    d, kv, ffn = cfg.d_model, cfg.n_kv_heads * cfg.head_dim, cfg.ffn_dim
    per_layer = (d * d + d             # q_proj (poids + biais)
                 + 2 * (kv * d + kv)   # k_proj, v_proj
                 + d * d               # o_proj
                 + 3 * d * ffn         # gate, up, down
                 + 2 * d)              # deux RMSNorm
    params = (end - start) * per_layer
    if start == 0:
        params += cfg.vocab_size * d                    # embed_tokens
    if end == cfg.n_layers:
        params += d + (0 if cfg.tie_embeddings else cfg.vocab_size * d)   # norm finale, lm_head
    return 2 * params


def m1_kv_bytes(layers: int, max_context: int) -> int:
    """Octets KV réservés par ``QwenM1Engine.kv_reserve`` (K et V, 4 têtes KV × 128, BF16)."""
    from p2pinfer.qwen_m1 import QwenM1Config

    cfg = QwenM1Config()
    if type(layers) is not int or not 1 <= layers <= cfg.n_layers:
        raise EngineError(ErrorCode.E_LIMIT, "nombre de couches M1 hors bornes")
    if type(max_context) is not int or not 1 <= max_context <= cfg.max_context:
        raise EngineError(ErrorCode.E_LIMIT, "contexte M1 hors bornes")
    return layers * max_context * cfg.n_kv_heads * cfg.head_dim * 2 * 2


# ---------------------------------------------------------------------------------------------
# Arène
# ---------------------------------------------------------------------------------------------


class VramArena:
    """Arène VRAM d'un worker : validation avant chargement, borne, baux KV, sonde de pression.

    Les accès au GPU sont injectés (``allocator_cap``, ``reserved_bytes``, ``probe``) : la logique
    est testée sans GPU ; :meth:`for_m1_cuda` les branche sur torch et ``nvidia-smi``.
    """

    def __init__(self, vram_bytes: int, *, total_bytes: int, weights_bytes: int,
                 probe: Callable[[], VramSample], allocator_cap: Callable[[int], float],
                 reserved_bytes: Callable[[], int], on_pressure: Optional[Callable[[], None]] = None,
                 period_s: float = DEFAULT_PROBE_PERIOD_S, clock: Callable[[], float] = time.monotonic,
                 context_bytes: int = 0, context_source: str = "none") -> None:
        self.vram_bytes = _int_bytes("vram_bytes", vram_bytes, MIN_VRAM_BYTES)
        self.total = _int_bytes("total_bytes", total_bytes, MIN_VRAM_BYTES)
        self.weights_bytes = _int_bytes("weights_bytes", weights_bytes)
        usable = usable_vram(self.total)
        if self.vram_bytes > usable:
            raise _err(ErrorCode.E_NO_CAPACITY,
                       f"arène {self.vram_bytes} o > VRAM utile {usable} o (réserve d'affichage déduite)")
        if self.weights_bytes > self.vram_bytes:
            raise _err(ErrorCode.E_NO_CAPACITY,
                       f"poids de la partition {self.weights_bytes} o > arène {self.vram_bytes} o")
        self.probe, self.allocator_cap, self.reserved_bytes = probe, allocator_cap, reserved_bytes
        self.on_pressure, self.period_s, self.clock = on_pressure, period_s, clock
        self.context_bytes = _int_bytes("context_bytes", context_bytes)
        self.context_source = context_source
        self.fraction: Optional[float] = None
        self.loaded_bytes: Optional[int] = None
        self.guard: Optional[VramGuard] = None

    def apply(self) -> float:
        """Borne l'allocateur à l'arène ; à appeler avant le chargement des poids."""
        if self.fraction is not None:
            raise _err(ErrorCode.E_INVALID_STATE, "borne d'allocateur déjà appliquée")
        self.fraction = float(self.allocator_cap(self.vram_bytes))
        return self.fraction

    def bind(self, engine: Any, kv_size: Callable[[int], int]) -> "VramBoundedEngine":
        """Après chargement : capacité KV = arène − réservé ; démarre la sonde ; enveloppe le moteur."""
        if self.fraction is None:
            raise _err(ErrorCode.E_INVALID_STATE, "poids chargés sans borne d'allocateur")
        if self.guard is not None:
            raise _err(ErrorCode.E_INVALID_STATE, "arène déjà liée à un moteur")
        loaded = _int_bytes("reserved_bytes", int(self.reserved_bytes()))
        if loaded > self.vram_bytes:  # la borne l'interdit : incohérence, jamais ignorée
            raise _err(ErrorCode.E_INTERNAL, "mémoire réservée au-delà de l'arène")
        self.loaded_bytes = loaded
        own_probe = self.probe
        if self.context_bytes:
            base = self.probe

            def own_probe() -> VramSample:  # le contexte CUDA du worker n'est pas « externe »
                s = base()
                own = None if s.own_bytes is None else s.own_bytes + self.context_bytes
                return VramSample(s.total_bytes, s.free_bytes, own)

        guard = VramGuard(self.total, own_probe, quota=self.vram_bytes - loaded, period_s=self.period_s,
                          on_pressure=self.on_pressure, clock=self.clock)
        guard.check()
        guard.start()
        self.guard = guard
        return VramBoundedEngine(engine, self, kv_size)

    @property
    def kv_capacity_bytes(self) -> Optional[int]:
        return None if self.guard is None else self.guard.capacity

    def stop(self) -> None:
        if self.guard is not None:
            self.guard.stop()

    def report(self) -> dict[str, Any]:
        """État compact (octets, drapeaux, compteurs) : aucun contenu de session."""
        st = self.guard.state if self.guard is not None else None
        return {"arena_bytes": self.vram_bytes, "allocator_fraction": self.fraction,
                "weights_bytes_estimate": self.weights_bytes, "loaded_bytes": self.loaded_bytes,
                "kv_capacity_bytes": self.kv_capacity_bytes,
                "kv_leased_bytes": None if self.guard is None else self.guard.budget.used(),
                "display_reserve_bytes": display_reserve(self.total), "total_bytes": self.total,
                "context_bytes": self.context_bytes, "context_source": self.context_source,
                "probe_period_s": self.period_s,
                "pressure": None if st is None else st.pressure,
                "own_source": None if st is None else st.own_source,
                "probe_errors": None if st is None else st.probe_errors}

    # -- branchement CUDA ------------------------------------------------------------------------

    @classmethod
    def for_m1_cuda(cls, vram_bytes: int, start: int, end: int, device: int = 0,
                    period_s: float = DEFAULT_PROBE_PERIOD_S) -> "VramArena":  # pragma: no cover - CUDA
        """Arène d'un worker Qwen M1 : validée avant toute allocation de poids.

        Sonde de pression : ``nvidia-smi`` (même référentiel que la recette VRAM c), la part
        propre étant la mémoire réservée par l'allocateur plus le contexte CUDA du worker, mesuré
        par ``nvidia-smi`` avant et après sa création et borné à :data:`CUDA_CONTEXT_MARGIN_BYTES`.
        Sans ``nvidia-smi`` : sonde ``torch.cuda.mem_get_info`` sans correction de contexte, ce
        qui est plus strict ; la source est déclarée (``context_source``), jamais masquée.
        """
        import torch

        from p2pinfer.host_quota import cap_torch_allocator

        vram = _int_bytes("vram_bytes", vram_bytes, MIN_VRAM_BYTES)   # avant tout appel CUDA
        weights = m1_stage_weight_bytes(start, end)
        if not torch.cuda.is_available():
            raise EngineError(ErrorCode.E_UNSUPPORTED, "quota VRAM : CUDA requis")
        smi = nvidia_smi_probe(device)
        try:
            before = smi()
        except Exception:
            before = None
        free, total = torch.cuda.mem_get_info(device)   # crée le contexte ; aucun poids alloué
        ctx, source = 0, "unmeasured"
        if before is not None:
            try:
                after = smi()
                used = (after.total_bytes - after.free_bytes) - (before.total_bytes - before.free_bytes)
                ctx = max(0, min(CUDA_CONTEXT_MARGIN_BYTES, used - int(torch.cuda.memory_reserved(device))))
                source = "nvidia-smi"
            except Exception:
                before = None

        def reserved() -> int:
            return int(torch.cuda.memory_reserved(device))

        if before is not None:
            total_bytes = before.total_bytes

            def probe() -> VramSample:
                s = smi()
                return VramSample(s.total_bytes, s.free_bytes, reserved())
        else:
            total_bytes = int(total)

            def probe() -> VramSample:
                f, t = torch.cuda.mem_get_info(device)
                return VramSample(int(t), int(f), reserved())

        def cap(nbytes: int) -> float:
            # La fraction se rapporte à total_memory, qui peut différer de quelques Mio du total sondé.
            return cap_torch_allocator(min(nbytes, torch.cuda.get_device_properties(device).total_memory),
                                       device)

        return cls(vram, total_bytes=total_bytes, weights_bytes=weights, probe=probe, allocator_cap=cap,
                   reserved_bytes=reserved, on_pressure=torch.cuda.empty_cache, period_s=period_s,
                   context_bytes=ctx, context_source=source)


class VramBoundedEngine:
    """Moteur enveloppé : chaque réservation KV prend un bail de l'arène avant d'allouer.

    Tout autre attribut est délégué au moteur (``forward``, ``cancel``, ``_sessions``, ...).
    """

    def __init__(self, engine: Any, arena: VramArena, kv_size: Callable[[int], int]) -> None:
        if arena.guard is None:
            raise _err(ErrorCode.E_INVALID_STATE, "arène sans garde")
        self.__dict__.update(_engine=engine, _arena=arena, _kv_size=kv_size, _leases={},
                             _lease_lock=threading.Lock())

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_engine"], name)

    def kv_reserve(self, session_id: str, max_context: int) -> None:
        guard = self._arena.guard
        nbytes = self._kv_size(max_context)          # contexte validé avant le bail
        lease = guard.admit(session_id, nbytes, LEASE_TTL_S)   # E_NO_CAPACITY : arène ou pression
        allocated = False
        try:
            self._engine.kv_reserve(session_id, max_context)
            allocated = True
            guard.budget.confirm(lease.lease_id, guard.clock())
        except BaseException:
            try:
                guard.release(lease.lease_id)
            except AdmissionError:
                pass   # bail déjà échu (confirmation tardive) : rien à rendre côté arène
            if allocated:   # KV alloué mais bail perdu : rendu, jamais orphelin
                self._engine.kv_release(session_id)
            raise
        with self._lease_lock:
            self._leases[session_id] = lease.lease_id

    def kv_release(self, session_id: str) -> None:
        try:
            self._engine.kv_release(session_id)
        finally:
            with self._lease_lock:
                lease_id = self._leases.pop(session_id, None)
            if lease_id is not None:
                self._arena.guard.release(lease_id)
