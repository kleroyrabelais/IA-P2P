"""T-360. Paliers KV de M1 (VRAM, RAM, NVMe chiffré) contre le recalcul, §8.9 et §10.3.

A. Coût unitaire : une session de n positions descend dans un palier, remonte, puis calcule le
   token suivant. Le recalcul direct obtient ces logits par un seul Prefill de n + 1 tokens :
   c'est le témoin du verdict. ``recalcul`` (Prefill de n, puis Decode) sert au contrôle bit à bit.
B. Même budget VRAM, huit sessions pour quatre places, même ordre d'accès : recalcul, RAM, RAM + NVMe.
   Seule la VRAM est constante. La mémoire totale de chaque politique est publiée.

Banc interne : il manipule les attributs privés de ``QwenM1Engine``, qui n'annonce toujours aucun
instantané KV. Sur disque, rien n'est en clair : AES-256-GCM, clé neuve à chaque descente, gardée
en RAM. Lancer depuis la racine avec ``py -m bench.t360_kv_tiers``.
"""
import argparse
import ctypes
import json
import mmap
import os
import platform
import random
import secrets
import shutil
import sys
import tempfile
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from bench.m1_common import _run, deterministic_cuda, dump_compact, file_sha256, gpu_state
from p2pinfer.admission import ResourceBudget
from p2pinfer.engine import Phase
from p2pinfer.errors import EngineError, ErrorCode

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "models/qwen-m1-signed"
REPORT = ROOT / "bench/results/t360_kv_tiers_rtx5090.json"
LAYOUT = "qwen-kv-v1/bf16/layer-kv-batch-head-position-dim"
POSITION = 2 * 4 * 128 * 2     # octets par couche et par position
SECTOR = 4096
SEED = 360
CONTEXTS = (128, 512, 2048)
REPS, WARMUP = 30, 3
MIN_P95 = 30                   # ni p95 ni verdict au-dessous
ARMS = ("vram", "ram", "nvme", "recalcul_direct", "recalcul", "recalcul_moteur")
SESSIONS, PLACES, ACCESSES, ROUNDS = 8, 4, 32, 3
POLICIES = {"vram": (0, 0), "vram+ram": (2, 0), "vram+ram+nvme": (2, 3)}   # sessions par palier
FREE_VRAM, FREE_DISK = 23 << 30, 2 << 30


def require(ok, code, message):
    if not ok:
        raise EngineError(code, message)


def sync():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


class Chrono(dict):
    """Durées en ms, cumulées par nom et bornées par deux synchronisations CUDA."""

    @contextmanager
    def __call__(self, name):
        sync()
        start = perf_counter()
        yield
        sync()
        self[name] = self.get(name, 0.0) + 1000 * (perf_counter() - start)


# --- Fichier sans cache de l'OS ------------------------------------------------------------------

FLAGS = {"FILE_FLAG_NO_BUFFERING": 0x20000000, "FILE_FLAG_WRITE_THROUGH": 0x80000000,
         "FILE_FLAG_DELETE_ON_CLOSE": 0x04000000}


def _kernel32():
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    k.CreateFileW.restype = w.HANDLE
    k.SetFilePointerEx.argtypes = [w.HANDLE, ctypes.c_longlong, w.LPVOID, w.DWORD]
    k.SetEndOfFile.argtypes = k.CloseHandle.argtypes = [w.HANDLE]
    for function in (k.ReadFile, k.WriteFile):
        function.argtypes = [w.HANDLE, w.LPVOID, w.DWORD, w.LPVOID, w.LPVOID]
    return k


class DirectFile:
    """Fichier temporaire exclusif, supprimé par Windows à la fermeture du descripteur."""

    def __init__(self, folder, size):
        require(os.name == "nt", ErrorCode.E_UNSUPPORTED, "lecture sans cache : Windows requis")
        self._k = _kernel32()
        name = str(Path(folder) / f"t360-{secrets.token_hex(8)}.kv")
        # Lecture et écriture, aucun partage, création seulement si le nom est libre.
        self._h = self._k.CreateFileW(name, 0xC0000000, 0, None, 1, sum(FLAGS.values()), None)
        if self._h == ctypes.c_void_p(-1).value:
            self._h = None
            raise EngineError(ErrorCode.E_UNSUPPORTED,
                              f"ouverture sans cache refusée (erreur {ctypes.get_last_error()})")
        try:
            self._seek(size)
            require(self._k.SetEndOfFile(self._h), ErrorCode.E_NO_CAPACITY, "espace disque insuffisant")
        except BaseException:
            self.close()
            raise

    def _seek(self, offset):
        require(self._k.SetFilePointerEx(self._h, offset, None, 0),
                ErrorCode.E_INTERNAL, "positionnement disque refusé")

    def _move(self, function, offset, buffer, size):
        self._seek(offset)
        done = ctypes.c_ulong()
        ok = function(self._h, ctypes.addressof(ctypes.c_char.from_buffer(buffer)), size,
                      ctypes.byref(done), None)
        require(ok, ErrorCode.E_INTERNAL, f"transfert disque refusé (erreur {ctypes.get_last_error()})")
        require(done.value == size, ErrorCode.E_UNTRUSTED, "fichier KV tronqué")

    def write(self, offset, buffer, size):
        self._move(self._k.WriteFile, offset, buffer, size)

    def read(self, offset, buffer, size):
        self._move(self._k.ReadFile, offset, buffer, size)

    def close(self):
        if self._h is not None:
            self._k.CloseHandle(self._h)
            self._h = None


def probe_unbuffered(folder):
    """Sans cache, Windows refuse une écriture non alignée. Son succès trahirait un cache actif."""
    file = DirectFile(folder, SECTOR)
    try:
        buffer = mmap.mmap(-1, SECTOR)
        file.write(0, buffer, SECTOR)
        try:
            file.write(0, buffer, 1)
        except EngineError:
            return
        raise EngineError(ErrorCode.E_UNSUPPORTED, "le système met le fichier en cache")
    finally:
        file.close()


def disk_info(folder):
    """Modèle et bus du disque, sans chemin. Un bus autre que NVMe est refusé."""
    drive = Path(folder).resolve().drive.rstrip(":")
    require(len(drive) == 1 and drive.isalpha(), ErrorCode.E_UNSUPPORTED, "lecteur local requis")
    raw = _run(["powershell", "-NoProfile", "-Command", f"Get-Partition -DriveLetter {drive} | Get-Disk | "
                "Select-Object FriendlyName,BusType | ConvertTo-Json -Compress"], 60)
    disk = json.loads(raw) if isinstance(raw, str) and raw.startswith("{") else {}
    require(disk.get("BusType") == "NVMe", ErrorCode.E_UNSUPPORTED, "disque NVMe non établi")
    return dict(modele=disk["FriendlyName"], bus="NVMe")


def hardware():
    """CPU, pilote et alimentation : le chiffrement et les copies en dépendent."""
    return dict(cpu=platform.processor(), plan_alimentation=_run(["powercfg", "/getactivescheme"]),
                pilote=_run(["nvidia-smi", "-i", "0", "--query-gpu=driver_version", "--format=csv,noheader"]))


# --- Descente et remontée ------------------------------------------------------------------------

@dataclass(frozen=True)
class Meta:
    """Ce que le demandeur attend d'un KV. Lie chaque couche chiffrée, jamais relu du disque."""
    identity: object
    session: str
    n: int
    layers: int

    def aad(self, layer):
        i = self.identity
        return json.dumps([LAYOUT, i.config.architecture, i.spec.start, i.spec.end, i.model_fingerprint,
                           i.numeric_class, self.session, self.layers, self.n, layer]).encode()


class Slot:
    """KV en clair en RAM, épinglé pendant la mesure, donc jamais paginé sur disque."""

    def __init__(self, layers, n, pin):
        self.size = n * POSITION
        # 16 octets de plus : update_into exige une marge en sortie.
        self.raw = torch.zeros(layers * self.size + 16, dtype=torch.uint8, pin_memory=pin)
        self.kv = self.raw[:-16].view(torch.bfloat16).view(layers, 2, 1, 4, n, 128)
        self.bytes = memoryview(self.raw.numpy())

    @property
    def nbytes(self):
        return self.raw.numel()

    def layer(self, i):
        return self.bytes[i * self.size:(i + 1) * self.size]

    def finite(self):
        """BF16 non fini : 7f80-7fff ou ff80-ffff. Deux maximums, sans copie temporaire du KV."""
        bits = self.kv.view(torch.int16).numpy()
        return int(bits.max()) < 0x7F80 and int(bits.view("uint16").max()) < 0xFF80

    def zero(self):
        self.raw.zero_()


def stride(n):
    """Octets d'une couche sur disque, arrondis au secteur."""
    return -(-n * POSITION // SECTOR) * SECTOR


class Buffers:
    """Tampons réutilisés : une couche contiguë sur le GPU, une couche chiffrée alignée en RAM."""

    def __init__(self, layers, n, device, slots, pin):
        self.stage = torch.zeros((2, 1, 4, n, 128), dtype=torch.bfloat16, device=device)
        self.io = mmap.mmap(-1, stride(n) + SECTOR)
        self.slots = [Slot(layers, n, pin) for _ in range(slots)]

    def clean(self):
        return not self.stage.any() and not any(s.raw.any() for s in self.slots)


@torch.inference_mode()
def save(engine, sid, slot, stage, t):
    try:
        return _save(engine, sid, slot, stage, t)
    except BaseException:
        stage.zero_()
        sync()
        slot.zero()
        raise


def _save(engine, sid, slot, stage, t):
    """Copie le préfixe confirmé en RAM. La session reste en place."""
    with engine._lock:
        s = engine._sessions.get(sid)
        require(s is not None and not s.cancelled.is_set(), ErrorCode.E_INVALID_STATE, "session absente ou annulée")
        layers = s.cache.layers
        meta = Meta(engine.replay_identity(), sid, s.length, len(layers))
        require(s.length > 0 and all(x.length == s.length for x in layers)
                and slot.kv.shape == (len(layers), *stage.shape) and stage.shape[3] == s.length,
                ErrorCode.E_INVALID_STATE, "préfixe KV incohérent")
        with t("descente/copie"):
            for i, layer in enumerate(layers):
                stage.copy_(layer.storage[:, :, :, :meta.n])
                slot.kv[i].copy_(stage, non_blocking=True)
            stage.zero_()
        return meta


@torch.inference_mode()
def load(engine, meta, slot, stage, context, t):
    try:
        _load(engine, meta, slot, stage, context, t)
    except BaseException:
        stage.zero_()
        sync()
        slot.zero()
        raise


def _load(engine, meta, slot, stage, context, t):
    """Vérifie tout, puis réserve et remplit la session. Un échec libère la réservation."""
    n = meta.n
    with engine._lock:
        require(engine.replay_identity() == meta.identity, ErrorCode.E_NUMERIC_CLASS, "identité KV incompatible")
        require(type(n) is int and 1 <= n <= context and slot.kv.shape == (meta.layers, *stage.shape)
                and stage.shape[3] == n and meta.layers == meta.identity.spec.end - meta.identity.spec.start,
                ErrorCode.E_MALFORMED, "disposition KV incompatible")
        with t("remontee/verification"):
            require(slot.finite(), ErrorCode.E_MALFORMED, "KV non fini")
        with t("remontee/reservation"):
            engine.kv_reserve(meta.session, context)
        try:
            s = engine._sessions[meta.session]
            with t("remontee/copie"):
                for i, layer in enumerate(s.cache.layers):
                    stage.copy_(slot.kv[i], non_blocking=True)
                    layer.storage[:, :, :, :n].copy_(stage)
                    layer.crop(n)
                stage.zero_()
            s.length = n
        except BaseException:
            stage.zero_()
            engine.kv_release(meta.session)
            raise


class Sealed:
    """KV chiffré sur disque. La clé et les étiquettes restent en RAM."""

    def __init__(self, file):
        self.file = file
        self.key = bytearray(os.urandom(32))
        self.tags = []

    def cipher(self, meta, layer, tag=None):
        # La clé ne sert qu'à une descente : l'indice de couche suffit comme nonce unique.
        c = Cipher(algorithms.AES(self.key), modes.GCM(layer.to_bytes(12, "big"), tag))
        c = c.encryptor() if tag is None else c.decryptor()
        c.authenticate_additional_data(meta.aad(layer))
        return c

    def close(self):
        """Oublie la clé, puis supprime le fichier. Les copies internes d'OpenSSL échappent à Python."""
        self.key[:] = bytes(len(self.key))
        self.file.close()


def seal(meta, slot, io, opener, t):
    try:
        return _seal(meta, slot, io, opener, t)
    except BaseException:
        slot.zero()
        raise
    finally:
        ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(io)), 0, len(io))


def _seal(meta, slot, io, opener, t):
    step = stride(meta.n)
    with t("descente/ecriture"):
        sealed = Sealed(opener(meta.layers * step))
    try:
        for i in range(meta.layers):
            with t("descente/chiffrement"):
                c = sealed.cipher(meta, i)
                c.update_into(slot.layer(i), io)
                c.finalize()
                sealed.tags.append(c.tag)
            with t("descente/ecriture"):
                sealed.file.write(i * step, io, step)
        return sealed
    except BaseException:
        sealed.close()
        raise


def unseal(sealed, meta, slot, io, t):
    """Déchiffre toute la session en RAM. ``meta`` vient du demandeur. Tout écart efface le clair."""
    step = stride(meta.n)
    try:
        require(len(sealed.tags) == meta.layers == len(slot.kv) and slot.size == meta.n * POSITION,
                ErrorCode.E_MALFORMED, "disposition KV incompatible")
        for i in range(meta.layers):
            with t("remontee/lecture"):
                sealed.file.read(i * step, io, step)
            with t("remontee/dechiffrement"):
                c = sealed.cipher(meta, i, sealed.tags[i])
                c.update_into(memoryview(io)[:slot.size], slot.bytes[i * slot.size:])
                c.finalize()
    except BaseException as exc:
        slot.zero()
        if isinstance(exc, InvalidTag):
            raise EngineError(ErrorCode.E_UNTRUSTED, "KV sur disque altéré ou étranger") from None
        raise
    finally:
        ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(io)), 0, len(io))


# --- Calcul --------------------------------------------------------------------------------------

@torch.inference_mode()
def recompute(engine, sid, ids, context, t):
    """Prefill direct : mêmes noyaux que ``forward``, mais la tête ne voit que la dernière position.

    Renvoie ses logits, encore sur le GPU."""
    with engine._lock:
        with t("remontee/reservation"):
            engine.kv_reserve(sid, context)
        try:
            s = engine._sessions[sid]
            with t("remontee/prefill"):
                x = ids.unsqueeze(0).to(s.cache.layers[0].storage.device)
                out = engine.model.model(input_ids=x, past_key_values=s.cache, use_cache=True)
                y = engine.model.lm_head(out.last_hidden_state[:, -1:])
                require(torch.isfinite(y).all(), ErrorCode.E_MALFORMED, "sortie M1 non finie")
            s.length = len(ids)
            return y[0, -1]
        except BaseException:
            engine.kv_release(sid)
            raise


def decode(engine, sid, token, n):
    return engine.forward(sid, {"token_ids": token}, n, Phase.DECODE)["logits"][-1].clone()


def same_bits(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


class Reference:
    """Session jamais interrompue. Sa copie du KV reste sur le GPU, hors du budget mesuré."""

    def __init__(self, engine, sid, ids, context):
        self.sid, self.ids, self.token, self.n, self.context = sid, ids[:-1], ids[-1:], len(ids) - 1, context
        engine.kv_reserve(sid, context)
        self.kv, self.gap, self.logits = [], None, None
        try:
            engine.forward(sid, {"token_ids": self.ids}, 0, Phase.PREFILL)
            for layer in engine._sessions[sid].cache.layers:
                self.kv.append(layer.storage[:, :, :, :self.n].clone())
            self.logits = decode(engine, sid, self.token, self.n)
            engine.kv_truncate(sid, self.n)
        except BaseException:
            self.close()
            engine.kv_release(sid)
            raise

    @torch.inference_mode()
    def close(self):
        for plane in self.kv:
            plane.zero_()
        if self.logits is not None:
            self.logits.zero_()

    def check(self, engine, logits):
        """Égalité des octets KV et des logits, puis retour à n positions."""
        s = engine._sessions[self.sid]
        require(s.length == self.n + 1 and same_bits(logits, self.logits)
                and all(same_bits(layer.storage[:, :, :, :self.n], kv)
                        for layer, kv in zip(s.cache.layers, self.kv, strict=True)),
                ErrorCode.E_INTERNAL, "reprise différente de la session non interrompue")
        engine.kv_truncate(self.sid, self.n)

    def recompute_direct(self, engine, t):
        """Prefill des n + 1 tokens : les logits du token suivant sans Decode séparé."""
        return recompute(engine, self.sid, torch.cat((self.ids, self.token)), self.context, t).cpu()

    @torch.inference_mode()
    def restore(self, engine, logits):
        """Après un recalcul direct, dont les noyaux diffèrent : note l'écart et remet le KV de référence."""
        s = engine._sessions[self.sid]
        require(s.length == self.n + 1 and logits.shape == self.logits.shape,
                ErrorCode.E_INTERNAL, "recalcul direct incomplet")
        self.gap = max(self.gap or 0.0, (logits.float() - self.logits.float()).abs().max().item())
        engine.kv_truncate(self.sid, self.n)
        for layer, kv in zip(s.cache.layers, self.kv, strict=True):
            layer.storage[:, :, :, :self.n].copy_(kv)


def prompts(count, n, vocab):
    """n ids uniformes par session, suivis du token imposé au Decode. Rien n'est publié."""
    g = torch.Generator().manual_seed(SEED)
    return [torch.randint(0, vocab, (n + 1,), generator=g) for _ in range(count)]


# --- Statistiques --------------------------------------------------------------------------------

def quantile(values, q):
    x = sorted(values)
    k = q * (len(x) - 1)
    i = int(k)
    return x[i] + (k - i) * (x[min(i + 1, len(x) - 1)] - x[i])


def stats(values):
    out = dict(n=len(values), mediane=median(values), min=min(values), max=max(values))
    if len(values) >= MIN_P95:
        out.update(p05=quantile(values, .05), p95=quantile(values, .95))
    return out


def decide(tier, recalc):
    """Intervalles p05-p95 disjoints, sinon indécis."""
    if min(len(tier), len(recalc)) < MIN_P95:
        return "non évalué"
    if quantile(tier, .95) < quantile(recalc, .05):
        return "restaurer"
    if quantile(recalc, .95) < quantile(tier, .05):
        return "recalculer"
    return "indécis"


# --- Protocole A ---------------------------------------------------------------------------------

def trial(engine, ref, arm, buffers, opener):
    """Part d'une session vivante à n positions et y revient. Renvoie les durées en ms."""
    t, sid, slot, sealed = Chrono(), ref.sid, buffers.slots[0], None
    try:
        if arm in ("ram", "nvme"):
            with t("descente"):
                meta = save(engine, sid, slot, buffers.stage, t)
                if arm == "nvme":
                    sealed = seal(meta, slot, buffers.io, opener, t)
                    with t("descente/effacement_ram"):
                        slot.zero()
        if arm != "vram":
            with t("liberation_vram"):
                engine.kv_release(sid)
        with t("reprise"):
            if arm not in ("vram", "recalcul_direct"):
                with t("remontee"):
                    if arm == "recalcul":
                        recompute(engine, sid, ref.ids, ref.context, t)
                    elif arm == "recalcul_moteur":
                        engine.kv_reserve(sid, ref.context)
                        engine.forward(sid, {"token_ids": ref.ids}, 0, Phase.PREFILL)
                    else:
                        if arm == "nvme":
                            unseal(sealed, meta, slot, buffers.io, t)
                        load(engine, meta, slot, buffers.stage, ref.context, t)
            if arm == "recalcul_direct":
                logits = ref.recompute_direct(engine, t)
            else:
                with t("decode"):
                    logits = decode(engine, sid, ref.token, ref.n)
        if arm in ("ram", "nvme"):
            with t("effacement_palier"):
                slot.zero()
                if sealed is not None:
                    sealed.close()
        (ref.restore if arm == "recalcul_direct" else ref.check)(engine, logits)
        t["bilan"] = sum(t.get(k, 0.0) for k in ("descente", "liberation_vram", "reprise", "effacement_palier"))
        return dict(t)
    finally:
        slot.zero()
        if sealed is not None:
            sealed.close()


def summarize(rows):
    """Distribution de chaque étape, détails en médiane, échantillons bruts de la reprise.

    Verdict de chaque palier contre les deux recalculs ; ``recalcul_direct`` est celui qui compte."""
    arms = {}
    for arm, samples in rows.items():
        arms[arm] = {k: stats([s[k] for s in samples]) for k in samples[0] if "/" not in k}
        arms[arm]["details_mediane"] = {k: median(s[k] for s in samples) for k in samples[0] if "/" in k}
        arms[arm]["reprises_ms"] = [round(s["reprise"], 2) for s in samples]
    verdicts = {arm: {"contre_" + other: {key: decide([s[key] for s in rows[arm]], [s[key] for s in rows[other]])
                                          for key in ("reprise", "bilan")}
                      for other in ("recalcul_direct", "recalcul")} for arm in ("ram", "nvme")}
    return dict(bras=arms, verdicts=verdicts)


def protocol_a(engine, contexts, reps, warmup, opener, device, pin):
    layers = engine.spec.end - engine.spec.start
    rng, out = random.Random(SEED), {}
    for n in contexts:
        buffers = Buffers(layers, n, device, 1, pin)
        ref = Reference(engine, f"a{n}", prompts(1, n, engine.cfg.vocab_size)[0], n + 1)
        rows = {arm: [] for arm in ARMS}
        try:
            for rep in range(-warmup, reps):
                for arm in rng.sample(ARMS, len(ARMS)):
                    row = trial(engine, ref, arm, buffers, opener)
                    if rep >= 0:
                        rows[arm].append(row)
        finally:
            ref.close()
            if ref.sid in engine._sessions:
                engine.kv_release(ref.sid)
        require(buffers.clean(), ErrorCode.E_INTERNAL, "tampon non effacé")
        result = out[str(n)] = dict(octets_kv=layers * n * POSITION, octets_fichier=layers * stride(n),
                                    ecart_logits_max_recalcul_direct=ref.gap, **summarize(rows))
        print(f"A, {n} positions, reprise médiane en ms :",
              {arm: round(r["reprise"]["mediane"], 1) for arm, r in result["bras"].items()},
              {arm: v["contre_recalcul_direct"] for arm, v in result["verdicts"].items()}, flush=True)
    return out


# --- Protocole B ---------------------------------------------------------------------------------

class Tier:
    """Sessions d'un palier, la plus ancienne en tête. Efface avant de rendre le budget."""

    def __init__(self, places, nbytes, erase):
        self.nbytes, self.erase, self.peak = nbytes, erase, 0
        self.budget = ResourceBudget(places * nbytes, zeroizer=self._zero)
        self.items, self.leases = OrderedDict(), {}

    def _zero(self, lease):
        if lease.session_id in self.items:
            self.erase(self.items.pop(lease.session_id))

    def put(self, sid, make):
        """Réserve le budget avant d'allouer ou d'écrire."""
        lease = self.budget.reserve(sid, self.nbytes, 60, 0, evict_retained=False)
        self.leases[sid] = lease.lease_id
        self.peak = max(self.peak, self.budget.used())
        try:
            self.items[sid] = make()
        except BaseException:
            self.drop(sid)
            raise
        self.budget.confirm(lease.lease_id, 0)
        return self.items[sid]

    def drop(self, sid):
        self.budget.release(self.leases.pop(sid))

    def close(self):
        for sid in list(self.leases):
            self.drop(sid)


class Pool:
    """Éviction de la session la moins récemment utilisée, en cascade. Tout est bloquant."""

    def __init__(self, engine, refs, buffers, opener, ram, nvme):
        self.engine, self.refs, self.buffers, self.opener, self.ram_max = engine, refs, buffers, opener, ram
        # Un tampon de transit s'ajoute aux sessions retenues : il permet d'échanger deux sessions.
        slots = ram + 1 if ram else 0
        require(slots <= len(buffers.slots), ErrorCode.E_NO_CAPACITY, "tampons RAM insuffisants")
        self.free = buffers.slots[:slots]
        self.vram, self.metas, self.kv_peak = OrderedDict(), {}, 0
        self.ram = Tier(slots, buffers.slots[0].nbytes, self._erase_slot)
        self.nvme = Tier(nvme, len(buffers.slots[0].kv) * stride(refs[0].n), Sealed.close)

    def _erase_slot(self, slot):
        slot.zero()
        self.free.append(slot)

    def _evict(self, incoming, t):
        """Libère une place VRAM. ``incoming`` ne descend jamais avant sa propre remontée."""
        victim = next(iter(self.vram))
        if self.ram_max:
            with t("descentes"):
                slot = self.ram.put(victim, self.free.pop)
                self.metas[victim] = save(self.engine, victim, slot, self.buffers.stage, t)
        self.engine.kv_release(victim)
        del self.vram[victim]
        others = [sid for sid in self.ram.items if sid != incoming]
        if len(others) > self.ram_max:
            oldest = others[0]
            if self.nvme.budget.available() >= self.nvme.nbytes:
                with t("descentes"):
                    slot, meta = self.ram.items[oldest], self.metas[oldest]
                    self.nvme.put(oldest, lambda: seal(meta, slot, self.buffers.io, self.opener, t))
            self.ram.drop(oldest)

    def access(self, i):
        """Remet la session en VRAM et calcule son token suivant. Renvoie l'origine et les durées."""
        ref, t, sid, logits = self.refs[i], Chrono(), self.refs[i].sid, None
        with t("acces"):
            origin = ("vram" if sid in self.vram else "ram" if sid in self.ram.items
                      else "nvme" if sid in self.nvme.items else "recalcul")
            if origin != "vram":
                if len(self.vram) >= PLACES:
                    self._evict(sid, t)
                if origin == "recalcul":
                    logits = ref.recompute_direct(self.engine, t)
                else:
                    meta = self.metas[sid]
                    if origin == "nvme":
                        slot = self.ram.put(sid, self.free.pop)
                        unseal(self.nvme.items[sid], meta, slot, self.buffers.io, t)
                        self.nvme.drop(sid)
                    load(self.engine, meta, self.ram.items[sid], self.buffers.stage, ref.context, t)
                    self.ram.drop(sid)
            self.vram[sid] = None
            self.vram.move_to_end(sid)
            if origin != "recalcul":
                logits = decode(self.engine, sid, ref.token, ref.n)
        self.kv_peak = max(self.kv_peak, sum(s.nbytes for s in self.engine._sessions.values()))
        (ref.restore if origin == "recalcul" else ref.check)(self.engine, logits)
        return origin, dict(t)

    def close(self):
        for sid in list(self.engine._sessions):
            self.engine.kv_release(sid)
        self.vram.clear()
        self.ram.close()
        self.nvme.close()
        require(not self.ram.budget.used() and not self.nvme.budget.used() and self.buffers.clean(),
                ErrorCode.E_INTERNAL, "palier non effacé")


def access_order(count, seed):
    """Tirage uniforme sans répétition immédiate."""
    rng, order = random.Random(seed), []
    while len(order) < count:
        i = rng.randrange(SESSIONS)
        if order[-1:] != [i]:
            order.append(i)
    return order


def policy_report(runs, pool, vram):
    rows = [row for run in runs for row in run["acces"]]
    nvme = pool.nvme.budget.capacity
    ram = pool.ram.budget.capacity + (len(pool.buffers.io) if nvme else 0)
    origins = {}
    for name in ("vram", "ram", "nvme", "recalcul"):
        times = [t["acces"] for origin, t in rows if origin == name]
        origins[name] = dict(acces=len(times), mediane_ms=median(times) if times else None)
    peaks = [max(run["pics"][i] for run in runs) for i in range(3)]
    return dict(acces_ms=stats([t["acces"] for _, t in rows]),
                total_ms=[sum(t["acces"] for _, t in run["acces"]) for run in runs],
                remplissage_ms=[run["remplissage"] for run in runs],
                descentes_ms=sum(t.get("descentes", 0.0) for _, t in rows), origines=origins,
                octets=dict(vram_budget=vram, vram_reservee_pic=peaks[0], ram_allouee=ram,
                            ram_reservee_pic=peaks[1], nvme_budget=nvme, nvme_reserve_pic=peaks[2],
                            total_alloue=vram + ram + nvme))


def compare_policies(policies):
    """Plus rapide ou plus lente seulement si tous les passages le confirment."""
    base, out = policies["vram"], {}
    for name, p in policies.items():
        if name == "vram":
            continue
        mine, theirs = p["total_ms"], base["total_ms"]
        if p["acces_ms"]["n"] < MIN_P95 or len(mine) < ROUNDS:
            speed = "non évalué"
        elif max(mine) < min(theirs):
            speed = "plus rapide"
        else:
            speed = "plus lente" if min(mine) > max(theirs) else "indécis"
        out[name] = dict(contre_vram_seule=speed, gain_temps=median(theirs) / median(mine),
                         rapport_memoire_totale=p["octets"]["total_alloue"] / base["octets"]["total_alloue"])
    return out


def protocol_b(engine, n, accesses, rounds, opener, device, pin):
    with ExitStack() as cleanup:
        return _protocol_b(engine, n, accesses, rounds, opener, device, pin, cleanup)


def _protocol_b(engine, n, accesses, rounds, opener, device, pin, cleanup):
    layers, context = engine.spec.end - engine.spec.start, n + 1
    vram = PLACES * layers * context * POSITION
    engine.kv_budget_bytes = vram      # le moteur refuse lui-même une cinquième réservation
    refs = []
    for i, ids in enumerate(prompts(SESSIONS, n, engine.cfg.vocab_size)):
        refs.append(Reference(engine, f"b{i}", ids, context))
        cleanup.callback(refs[-1].close)
        engine.kv_release(f"b{i}")
    buffers = Buffers(layers, n, device, 1 + max(ram for ram, _ in POLICIES.values()), pin)
    names, runs, pools = list(POLICIES), {name: [] for name in POLICIES}, {}
    orders = [access_order(accesses, SEED + r) for r in range(rounds)]
    for r, order in enumerate(orders):
        shift = r % len(names)
        for name in names[shift:] + names[:shift]:
            pool = pools[name] = Pool(engine, refs, buffers, opener, *POLICIES[name])
            try:
                fill = sum(pool.access(i)[1]["acces"] for i in range(SESSIONS))
                rows = [pool.access(i) for i in order]
            finally:
                pool.close()
            runs[name].append(dict(acces=rows, remplissage=fill,
                                   pics=(pool.kv_peak, pool.ram.peak, pool.nvme.peak)))
            print(f"B, passage {r + 1}/{rounds}, {name} : {sum(t['acces'] for _, t in rows):.0f} ms", flush=True)
    policies = {name: policy_report(runs[name], pools[name], vram) for name in names}
    return dict(positions=n, sessions=SESSIONS, places_vram=PLACES, ordres=orders, politiques=policies,
                octets_hors_total=dict(tampon_gpu=n * POSITION, references_gpu=SESSIONS * layers * n * POSITION),
                ecart_logits_max_recalcul_direct=max(ref.gap for ref in refs), verdict=dict(
                    comparaison=compare_policies(policies),
                    portee="budget constant pour la VRAM seulement : les politiques avec RAM ou NVMe "
                           "disposent de plus de mémoire totale, voir octets.total_alloue"))


# --- Exécution -----------------------------------------------------------------------------------

def run(args):
    from p2pinfer.manifest import load_manifest
    from p2pinfer.qwen_m1 import QwenM1Engine

    deterministic_cuda(SEED)
    require(torch.cuda.mem_get_info()[0] >= FREE_VRAM, ErrorCode.E_NO_CAPACITY, "23 Gio de VRAM libres requis")
    require(shutil.disk_usage(args.cache).free >= FREE_DISK, ErrorCode.E_NO_CAPACITY, "2 Gio de disque requis")
    disk, machine = disk_info(args.cache), hardware()
    contexts, reps, warmup = ((128,), 2, 1) if args.essai else (CONTEXTS, REPS, WARMUP)
    n, accesses, rounds = (128, 6, 1) if args.essai else (max(CONTEXTS), ACCESSES, ROUNDS)
    with tempfile.TemporaryDirectory(prefix="t360-", dir=args.cache) as folder:
        probe_unbuffered(folder)
        print("chargement et vérification des poids signés", flush=True)
        keys = json.loads((args.folder / "trusted-keys.json").read_bytes())
        engine = QwenM1Engine(args.folder, 0, 28, PLACES * 28 * (n + 1) * POSITION,
                              manifest=load_manifest((args.folder / "manifest.json").read_bytes()),
                              trusted_keys={k: bytes.fromhex(v) for k, v in keys.items()})

        def opener(size):
            return DirectFile(folder, size)

        before, start = gpu_state(), perf_counter()
        a = protocol_a(engine, contexts, reps, warmup, opener, "cuda", True)
        b = protocol_b(engine, n, accesses, rounds, opener, "cuda", True)
        seconds, after = perf_counter() - start, gpu_state()
        require(not engine._sessions and not os.listdir(folder), ErrorCode.E_INTERNAL, "session ou fichier restant")
    return dict(
        tache="T-360", essai=args.essai, manifest_sha256=engine.fingerprint, classe_numerique=engine.numerical_class(),
        banc_sha256=file_sha256(Path(__file__)), gpu=torch.cuda.get_device_name(0), disque=disk, **machine,
        disposition=LAYOUT, chiffrement="AES-256-GCM, clé par descente, étiquettes en RAM",
        drapeaux_fichier=list(FLAGS), ecriture_non_alignee_refusee=True,
        repetitions=reps, chauffe=warmup, graine=SEED, duree_mesures_s=seconds,
        regle="restaurer ou recalculer si les intervalles p05-p95 sont disjoints ; reprise : jusqu'aux logits "
              "du token suivant ; bilan : descente, libération, reprise et effacement ; témoin principal : "
              "recalcul_direct, un Prefill de n + 1 tokens, seul recalcul du scénario à budget VRAM constant",
        paliers_kv_et_logits_identiques=True, sessions_restantes=0, fichiers_restants=0,
        cout_unitaire=a, budget_vram_constant=b, gpu_avant=before, gpu_apres=after,
        limites=["un GPU, un processus, 28 couches, prompts synthétiques",
                 "reprise au token suivant, pas un tour de chat",
                 "lecture, chiffrement et copie en séquence, sans recouvrement",
                 "relecture peu après l'écriture : le cache interne du disque n'est pas exclu",
                 "recalcul et recalcul_moteur paient un Decode séparé, évitable : ne pas conclure sur eux seuls",
                 "recalcul_direct n'est pas identique bit à bit (autres noyaux) : écart de logits publié, KV de "
                 "référence remis hors mesure",
                 "total_alloue exclut octets_hors_total (tampon GPU, KV de contrôle gardé sur le GPU) et les "
                 "temporaires du moteur ; les pics sont des réservations déclarées, pas des mesures",
                 "scénario à budget VRAM constant : descentes bloquantes, comptées dans le temps d'accès",
                 "effacement non garanti pour les copies de clé d'OpenSSL et les temporaires de l'allocateur CUDA",
                 "aucune extrapolation hors des longueurs mesurées", "BF16 sans perte, aucun format quantifié"])


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, nargs="?", default=FOLDER, help="partitions M1 signées")
    parser.add_argument("--report", type=Path, help=f"défaut en mesure : {REPORT.name} ; aucun en essai")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()), help="dossier sur disque NVMe")
    parser.add_argument("--essai", action="store_true", help="chemin GPU complet, 128 positions, sans verdict")
    args = parser.parse_args(argv)
    path = args.report or (None if args.essai else REPORT)
    if path and (path.is_dir() or not path.parent.is_dir()):
        parser.error("--report : fichier dans un dossier existant requis")
    report = run(args)
    text = dump_compact(report)
    if path:
        try:
            path.write_text(text + "\n", encoding="utf-8")
        except OSError:
            print(text)            # les mesures ne sont pas perdues
            raise
    print(json.dumps(report["budget_vram_constant"]["verdict"], ensure_ascii=False, indent=1))
    print(f"{report['duree_mesures_s']:.0f} s de mesures, {len(text.encode())} octets, {path or 'rapport non écrit'}")


if __name__ == "__main__":
    main()
