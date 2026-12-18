"""T-093. Répétition de mise en service sur un lot de deux PC : seuils d'arrêt et restauration.

Le contrôleur tourne sur le principal. Il construit des versions du code depuis une révision Git,
les dépose sur les deux machines, lance un nœud par machine et décide de l'arrêt d'après les seuils
figés dans ``bench/t093_objectifs.json``. Chaque nœud vérifie seul la version avant de l'importer.

Les régressions ne touchent que les copies déposées. ``src/`` n'est jamais modifié.
Ce module ne doit pas importer ``p2pinfer`` au chargement : un nœud importe la version vérifiée.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import queue
import random
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

ROOT = Path(__file__).resolve().parents[1]
OBJECTIVES = ROOT / "bench" / "t093_objectifs.json"
DOMAIN = b"p2pinfer/t093-registre/v1"
MAX_FILES, MAX_BYTES, MAX_REGISTER = 500, 32 << 20, 1 << 16
LENGTHS = (8, 12, 16, 20, 24)  # ids synthétiques ; la première requête sert de contrôle et de chauffe
USAGES = ("pilote", "restauration")

# Modifications textuelles des copies déposées. Chaque repère doit exister une seule fois.
FORWARD = "        out = self.w.engine.forward(s.key, {name: x}, f.index, phase)\n"
SAMPLE = "        tok = sample_option_a(logits, params, f.session_id, st.token_index, hist)\n"
WORKER = "src/p2pinfer/worker.py"
CANDIDATES = {
    "controle": (WORKER, FORWARD, "        # T-093 : candidate sans régression\n" + FORWARD),
    "latence": (WORKER, FORWARD, "        if self.w.is_last:\n            time.sleep(0.040)\n" + FORWARD),
    # Faute absente des requêtes courtes : elle n'apparaît qu'à partir de la position 40.
    "fonction": (WORKER, SAMPLE, SAMPLE + "        if f.index >= 40:\n"
                                          "            tok = (tok + 1) % self.w.cfg.vocab_size\n"),
}


class Refusal(Exception):
    """Version ou registre refusé avant tout import et tout lancement de worker."""


class NodeLost(Exception):
    """Nœud arrêté, muet ou en erreur."""


# -- Versions et registre signé ---------------------------------------------------------------


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest_files(files):
    return hashlib.sha256(canonical({k: hashlib.sha256(v).hexdigest() for k, v in files.items()})).hexdigest()


def git(*args, data=b""):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, input=data).stdout


def build_version(revision, candidate=None):
    """Octets Git bruts, donc la même empreinte quelle que soit la conversion des fins de ligne."""
    listing = git("ls-tree", "-r", revision, "--", "src/p2pinfer", "schemas").decode().splitlines()
    entries = [line.split("\t") for line in listing]  # « mode type objet\tchemin »
    out = git("cat-file", "--batch", data="".join(e[0].split()[2] + "\n" for e in entries).encode())
    files, at = {}, 0
    for _, name in entries:
        end = out.index(b"\n", at)
        size = int(out[at:end].split()[2])
        files[name], at = out[end + 1:end + 1 + size], end + size + 2
    if candidate is not None:
        path, old, new = CANDIDATES[candidate]
        text = files[path].decode()
        if text.count(old) != 1:
            raise ValueError("repère de modification absent ou multiple")
        files[path] = text.replace(old, new).encode()
    return files


def read_version(folder):
    """Relit tout le dossier : un fichier ajouté change l'empreinte autant qu'un fichier modifié."""
    files, total = {}, 0
    for path in sorted(Path(folder).rglob("*")):
        if path.is_symlink():
            raise Refusal("lien symbolique dans la version")
        if path.is_dir():
            continue
        total += path.stat().st_size
        if len(files) >= MAX_FILES or total > MAX_BYTES:
            raise Refusal("version hors limites")
        files[path.relative_to(folder).as_posix()] = path.read_bytes()
    return files


def sign_register(key, sequence, authorized, pilot=()):
    body = {"sequence": sequence, "autorisee": authorized, "pilote": sorted(pilot)}
    return canonical({"registre": body, "signature": key.sign(DOMAIN + canonical(body)).hex()})


def read_register(data, public_key):
    def fingerprint(x):
        return isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef")

    try:
        if len(data) > MAX_REGISTER:
            raise ValueError
        value = json.loads(data)
        body = value["registre"]
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            bytes.fromhex(value["signature"]), DOMAIN + canonical(body))
        if (set(body) != {"sequence", "autorisee", "pilote"} or type(body["sequence"]) is not int
                or body["sequence"] < 1 or not fingerprint(body["autorisee"])
                or not all(map(fingerprint, body["pilote"]))):
            raise ValueError
    except (InvalidSignature, ValueError, KeyError, TypeError, RecursionError):
        raise Refusal("registre invalide ou signature non reconnue") from None
    return body


def check_version(folder, register, public_key, usage, seen):
    """Renvoie l'empreinte autorisée pour cet usage, ou lève ``Refusal``."""
    body = read_register(Path(register).read_bytes(), public_key)
    seen = Path(seen)
    if body["sequence"] < (int(seen.read_text()) if seen.exists() else 0):
        raise Refusal("registre plus ancien que le dernier accepté")
    found = digest_files(read_version(folder))
    allowed = [body["autorisee"]] if usage == "restauration" else [body["autorisee"], *body["pilote"]]
    if found not in allowed:
        raise Refusal("version altérée ou non autorisée pour cet usage")
    seen.write_text(str(body["sequence"]))
    return found


# -- Nœud ---------------------------------------------------------------------------------------


def emit(event, **values):
    print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)


def command():
    line = sys.stdin.readline(256)
    if not line:
        raise NodeLost("contrôleur parti")
    return line.split()


def approve(code):
    """Compare l'empreinte calculée ici à celle de l'autre nœud, reçue par le canal de contrôle."""
    mine = code.replace(" ", "")
    emit("appairage", code=mine)
    return command() == ["code", mine]


def request(index):
    from p2pinfer.sampling import SamplingParams
    rng = random.Random(index)
    prompt = [rng.randrange(256) for _ in range(LENGTHS[index % len(LENGTHS)])]
    return prompt, SamplingParams(temperature=0.0), hashlib.sha256(b"t093%d" % index).digest()[:16]


def digest_tokens(tokens):
    return hashlib.sha256(canonical(tokens)).hexdigest()


def serve(worker, answer=None):
    """Boucle de commandes. La fin de l'entrée standard arrête aussi le nœud."""
    while True:
        words = command()
        if words == ["arret"]:
            return
        if words == ["etat"]:
            state = worker.kv_state()
            emit("etat", sessions=state["sessions"], octets=state["kv_reserved_bytes"])
        elif answer is not None and len(words) == 3 and words[0] == "requete":
            emit("reponse", **answer(int(words[1]), int(words[2])))
        else:
            raise ValueError("commande inconnue")


def finish(worker):
    if worker.proc.poll() is None:
        stats = worker.local_stop()
        emit("arrete", complet=stats["complete"], octets=stats["kv_reserved_bytes"])
    else:
        worker.stop()


def last_stage(args):
    from p2pinfer.errors import P2PError
    from p2pinfer.host_quota import QuotaSpec
    from p2pinfer.lan import serve_agent
    from p2pinfer.worker import launch_worker
    from scripts.test_lan_cpu import CUT, MODEL, accept, pair

    def relay(sock, route):
        try:
            serve_agent(sock, route, worker.port, timeout=60)
        except P2PError:
            pass  # constaté côté client par le code d'erreur de la requête

    worker = launch_worker(7, CUT, MODEL.n_layers, quota=QuotaSpec(cpu_percent=50, ram_bytes=2 << 30))
    try:
        with socket.create_server((args.hote, args.port), backlog=1) as listener:
            listener.settimeout(20)
            emit("pret", port=listener.getsockname()[1])
            with accept(listener, args.pair) as sock:
                route = pair(sock, True, approve)
            sock = accept(listener, args.pair)
        threading.Thread(target=relay, args=(sock, route), daemon=True).start()
        emit("en_service")
        serve(worker)
    finally:
        finish(worker)


def first_stage(args):
    from p2pinfer.errors import P2PError
    from p2pinfer.lan import forward_agent
    from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
    from p2pinfer.worker import launch_worker
    from scripts.test_lan_cpu import CUT, MODEL, accept, pair

    def answer(index, count):
        prompt, params, sid = request(index)
        try:
            result = pipe.generate(prompt, count, params, session_id=sid)
        except P2PError as exc:
            return {"issue": exc.code.value}
        m = result.metrics
        return {"issue": "ok", "ttft_ms": m.ttft_s * 1000, "itl_ms": [1000 * x for x in m.itl_s],
                "empreinte": digest_tokens(result.tokens)}

    def relay():
        try:
            with accept(listener, "127.0.0.1") as conn:
                forward_agent(conn, route, args.pair, port, timeout=60)
        except (OSError, P2PError):
            pass

    with socket.create_server(("127.0.0.1", 0), backlog=1) as listener:
        listener.settimeout(60)
        worker = launch_worker(7, 0, CUT, next_hop=listener.getsockname())
        try:
            emit("pret")
            name, port = command()
            if name != "joindre":
                raise ValueError("commande inconnue")
            port = int(port)
            with socket.create_connection((args.pair, port), timeout=15) as sock:
                route = pair(sock, False, approve)
            threading.Thread(target=relay, daemon=True).start()
            config = PipelineConfig.for_local_model(MODEL, 7, worker.port, privacy=route.profile, timeout_s=60)
            with PipelineClient(config) as pipe:
                emit("en_service")
                serve(worker, answer)
        finally:
            finish(worker)


def node(args):
    folder = Path(args.version).resolve()
    try:
        found = check_version(folder, args.registre, bytes.fromhex(args.cle), args.usage, args.vu)
    except Refusal as exc:
        emit("refus", code="E_UNTRUSTED", motif=str(exc))
        return 3
    emit("verifiee", empreinte=found)
    if args.role == "controle":
        return 0
    sys.path.insert(0, str(folder / "src"))
    import p2pinfer
    if folder not in Path(p2pinfer.__file__).resolve().parents:
        raise RuntimeError("le code importé ne vient pas de la version vérifiée")
    try:
        (last_stage if args.role == "dernier" else first_stage)(args)
    except NodeLost:
        return 1
    except Exception as exc:  # le type suffit au diagnostic, le message pourrait citer une adresse
        emit("echec", type=type(exc).__name__)
        return 1
    return 0


# -- Machines du lot ----------------------------------------------------------------------------


class Process:
    """Nœud lancé par le contrôleur : lignes JSON en sortie, commandes en entrée."""

    def __init__(self, argv, **options):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", errors="replace", **options)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def expect(self, event, timeout=60):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise NodeLost("nœud muet") from None
        if line is None:
            self.lines.put(None)
            raise NodeLost("nœud arrêté")
        try:
            value = json.loads(line)
        except ValueError:
            raise NodeLost("réponse illisible") from None
        if value.get("event") == "refus":
            raise Refusal(value.get("motif"))
        if value.get("event") != event:
            raise NodeLost(f"{event} attendu, {value.get('event')} reçu ({value.get('type')})")
        return value

    def send(self, *words):
        try:
            self.proc.stdin.write(" ".join(map(str, words)) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            raise NodeLost("nœud arrêté") from None

    def close(self, timeout=30):
        """Fermer l'entrée suffit à arrêter le nœud ; le processus local n'est tué qu'en dernier recours."""
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(10)


class LocalMachine:
    def __init__(self, folder, address="127.0.0.1", python=sys.executable):
        self.folder, self.address, self.python = Path(folder), address, python
        self.folder.mkdir(parents=True)

    def put(self, name, files):
        for path, data in files.items():
            target = self.folder / name / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def start(self, *args):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8"}
        return Process([self.python, "-u", "-m", "bench.t093_pilot", "noeud", *map(str, args)],
                       cwd=self.folder / "outil", env=env)


class SshMachine:
    """Machine distante (cmd.exe). La clé d'hôte doit déjà être épinglée dans ``known_hosts``."""

    def __init__(self, target, key, known_hosts, python, folder):
        self.target, self.address, self.python = target, target.split("@")[1], python
        self.folder = folder
        self.options = ["-i", key, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o",
                        "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known_hosts}",
                        "-o", "ConnectTimeout=8"]
        self.run(f"mkdir {folder}")

    def run(self, line):
        done = subprocess.run(["ssh", *self.options, self.target, line], capture_output=True, timeout=60,
                              stdin=subprocess.DEVNULL)
        if done.returncode:
            raise NodeLost("commande distante refusée")
        return done.stdout.decode(errors="replace")

    def put(self, name, files):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path, data in files.items():
                archive.writestr(path, data)
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "envoi.zip").write_bytes(buffer.getvalue())
            remote = self.folder.replace("\\", "/") + "/envoi.zip"
            subprocess.run(["scp", "-q", *self.options, "envoi.zip", f"{self.target}:{remote}"], cwd=temp,
                           check=True, capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
        self.run(f"cd {self.folder} && {self.python} -m zipfile -e envoi.zip {name} && del envoi.zip")

    def start(self, *args):
        words = " ".join(map(str, args))
        line = (f"cd {self.folder}\\outil && set PYTHONDONTWRITEBYTECODE=1&& set PYTHONIOENCODING=utf-8&& "
                f"{self.python} -u -m bench.t093_pilot noeud {words}")
        return Process(["ssh", *self.options, self.target, line])

    def busy(self, port):
        """Un autre essai Python tourne-t-il sous ce compte, ou le port est-il déjà pris ?"""
        return ("python" in self.run('powershell -NoProfile -Command "Get-Process python* | % ProcessName"')
                or any(f":{port} " in line and "TIME_WAIT" not in line
                       for line in self.run("netstat -an -p TCP").splitlines()))

    def remove(self):
        for attempt in range(25):  # un processus en cours de sortie retient encore son dossier
            try:
                self.run(f"rmdir /s /q {self.folder} && if exist {self.folder} exit 1")
                return
            except NodeLost:
                time.sleep(1)
        print(f"dossier distant à supprimer à la main : {self.folder}", file=sys.stderr)


# -- Décision d'arrêt ---------------------------------------------------------------------------


@dataclass
class Observation:
    """Ce que voit la porte d'arrêt. Aucun nom de version ni de scénario."""

    outcome: str
    identical: bool = False
    ttft_ms: float = 0.0
    itl_ms: list = field(default_factory=list)
    kv_sessions: int = 0
    kv_bytes: int = 0
    stages: int = 2


class Gate:
    """Applique les seuils figés. La première requête est contrôlée mais exclue des latences."""

    def __init__(self, rules, limits):
        from p2pinfer.diagnostics import Metrics, Thresholds
        self.rules, self.count, self.different = rules, 0, 0
        self.metrics = Metrics(Thresholds(
            recent_requests=rules["fenetre_requetes"] + 1, repeated_errors=rules["erreurs_max"] + 1,
            itl_p95_ms=limits["itl_p95_ms"], ttft_p95_ms=limits["ttft_p95_ms"]))

    def observe(self, seen):
        """Renvoie les motifs d'arrêt, vides si le service peut continuer."""
        self.count += 1
        self.metrics.outcome(seen.outcome)
        if seen.outcome == "ok" and self.count > 1:
            self.metrics.observe("ttft_ms", seen.ttft_ms)
            for value in seen.itl_ms:
                self.metrics.observe("itl_ms", value)
        if seen.outcome == "ok" and not seen.identical:
            self.different += 1
        self.export = self.metrics.export({
            "kv_sessions": seen.kv_sessions, "kv_reserved_bytes": seen.kv_bytes,
            "stages_reachable": seen.stages, "stages_expected": 2})
        alerts = set(self.export["alerts"])
        if seen.kv_bytes:
            alerts.add("kv_not_released")
        self.alerts = sorted(alerts)
        if self.count <= self.rules["requetes_avant_latence"]:
            alerts -= {"itl_over_budget", "ttft_over_budget"}
        reasons = alerts & set(self.rules["alertes_d_arret"])
        if self.different > self.rules["sorties_differentes_max"]:
            reasons.add("sorties_differentes")
        return sorted(reasons)

    def summary(self):
        def short(name):
            s = self.export["series"].get(name)
            return s and {"n": s["count"], "p50": round(s["p50"], 2), "p95": round(s["p95"], 2)}

        ok, gauges = self.export["outcomes"].get("ok", 0), self.export["gauges"]
        return {"requetes": self.count, "conformes": ok - self.different, "differentes": self.different,
                "erreurs": self.count - ok, "ttft_ms": short("ttft_ms"), "itl_ms": short("itl_ms"),
                "kv_sessions": gauges["kv_sessions"], "kv_octets": gauges["kv_reserved_bytes"],
                "alertes": self.alerts}


def freeze(rules, worst):
    """Règle committée avant la mesure de référence (``regles`` du fichier d'objectifs)."""
    itl = worst["itl_p95_ms"] * rules["facteur"]
    ttft = max(worst["ttft_p95_ms"] * rules["facteur"], worst["ttft_p95_ms"] + rules["marge_ttft_ms"])
    return {"itl_p95_ms": round(min(itl, rules["plafond_itl_p95_ms"]), 1),
            "ttft_p95_ms": round(min(ttft, rules["plafond_ttft_p95_ms"]), 1)}


# -- Lot ------------------------------------------------------------------------------------------


class Lot:
    """Deux nœuds d'une même version, du lancement vérifié à l'arrêt contrôlé."""

    def __init__(self, rehearsal, name, usage):
        self.r, started = rehearsal, time.perf_counter()
        self.first = rehearsal.start(rehearsal.principal, "premier", name, usage)
        self.last = None
        try:
            self.last = rehearsal.start(rehearsal.second, "dernier", name, usage)
            found = [p.expect("verifiee")["empreinte"] for p in (self.first, self.last)]
            if found != [rehearsal.versions[name]] * 2:
                raise Refusal("empreintes différentes entre les deux machines")
            self.verified = len(found)
            port = self.last.expect("pret")["port"]
            self.first.expect("pret")
            self.first.send("joindre", port)
            codes = [p.expect("appairage")["code"] for p in (self.first, self.last)]
            self.first.send("code", codes[1])
            self.last.send("code", codes[0])
            self.paired = codes[0] == codes[1]
            for p in (self.first, self.last):
                p.expect("en_service")
        except BaseException:
            self.close()
            raise
        self.start_s = time.perf_counter() - started

    def facts(self):
        return {"appairage_compare": self.paired, "empreintes_verifiees": self.verified,
                "demarrage_s": round(self.start_s, 2)}

    def kv(self):
        """État au repos, une seconde au plus pour la libération, comme l'alerte de T-086."""
        deadline = time.monotonic() + 1
        while True:
            sessions = octets = 0
            for p in (self.first, self.last):
                p.send("etat")
                state = p.expect("etat")
                sessions, octets = sessions + state["sessions"], octets + state["octets"]
            if not sessions + octets or time.monotonic() > deadline:
                return sessions, octets
            time.sleep(0.02)

    def ask(self, index):
        try:
            self.first.send("requete", index, self.r.rules["tokens_par_requete"])
            value = self.first.expect("reponse", 90)
            sessions, octets = self.kv()
        except NodeLost:
            return Observation("E_PEER_LOST", stages=0)
        if value["issue"] != "ok":
            return Observation(value["issue"], kv_sessions=sessions, kv_bytes=octets)
        return Observation("ok", value["empreinte"] == self.r.witness(index), value["ttft_ms"],
                           value["itl_ms"], sessions, octets)

    def stop(self):
        """Arrêt local des deux workers. ``True`` si chacun confirme un arrêt complet et zéro KV."""
        done = []
        for p in (self.first, self.last):
            try:
                p.send("arret")
            except NodeLost:
                pass
        for p in (self.first, self.last):
            try:
                value = p.expect("arrete")
                done.append(value["complet"] and value["octets"] == 0)
            except NodeLost:
                done.append(False)
        self.close()
        return done == [True, True]

    def close(self):
        for p in (self.first, self.last):
            if p is not None:
                p.close()


class Rehearsal:
    def __init__(self, rules, revision, principal, second, port=0):
        self.rules, self.revision, self.port = rules, revision, port
        self.principal, self.second = principal, second
        self.key = Ed25519PrivateKey.generate()  # jamais écrite ; seule la clé publique est transmise
        self.versions, self.files, self._witness, self.sequence = {}, {}, {}, 0
        self.put("outil", {name: (ROOT / name).read_bytes()
                           for name in ("bench/t093_pilot.py", "scripts/test_lan_cpu.py")})

    def put(self, name, files):
        for machine in (self.principal, self.second):
            machine.put(name, files)

    def add(self, name, files):
        self.files[name], self.versions[name] = files, digest_files(files)
        self.put(name, files)

    def publish(self, authorized, pilot=()):
        self.sequence += 1
        data = sign_register(self.key, self.sequence, self.versions[authorized],
                             [self.versions[p] for p in pilot])
        self.put("registre", {f"{self.sequence}.json": data})

    def start(self, machine, role, name, usage, register=None):
        peer = self.second if machine is self.principal else self.principal
        public = self.key.public_key().public_bytes_raw().hex()
        return machine.start(role, "--version", f"../{name}", "--registre",
                             f"../registre/{register or self.sequence}.json", "--vu", "../sequence",
                             "--cle", public, "--usage", usage, "--hote", machine.address,
                             "--pair", peer.address, "--port", self.port)

    def witness(self, index):
        if index not in self._witness:
            from p2pinfer.pipeline_client import reference_generate
            from scripts.test_lan_cpu import MODEL
            prompt, params, sid = request(index)
            self._witness[index] = digest_tokens(
                reference_generate(MODEL, 7, prompt, self.rules["tokens_par_requete"], params, sid))
        return self._witness[index]

    def window(self, lot, gate, start=0, observe=None):
        """Requêtes successives jusqu'à la fin de la fenêtre ou au premier motif d'arrêt."""
        for index in range(start, self.rules["fenetre_requetes"] + 1):
            reasons = gate.observe(lot.ask(index))
            if observe:
                observe(gate)
            if reasons:
                return reasons
        return []

    def refused(self, name, register=None):
        """Motif de refus d'une restauration sur chaque machine, ``None`` si elle est acceptée."""
        processes = [self.start(m, "controle", name, "restauration", register)
                     for m in (self.principal, self.second)]
        reasons = []
        for p in processes:
            try:
                p.expect("verifiee")
                reasons.append(None)
            except Refusal as exc:
                reasons.append(str(exc))
            finally:
                p.close()
        return reasons


def measure_reference(r):
    """Plusieurs déploiements complets. Garde le pire p95 que la porte aurait vu."""
    rules, worst, windows = r.rules, {"itl_p95_ms": 0.0, "ttft_p95_ms": 0.0}, []
    r.add("autorisee", build_version(r.revision))
    r.publish("autorisee")
    ceilings = {"itl_p95_ms": rules["plafond_itl_p95_ms"], "ttft_p95_ms": rules["plafond_ttft_p95_ms"]}

    def observe(gate):
        if gate.count > rules["requetes_avant_latence"]:
            for name in ("itl", "ttft"):
                worst[f"{name}_p95_ms"] = max(worst[f"{name}_p95_ms"], gate.export["series"][f"{name}_ms"]["p95"])

    for _ in range(rules["deploiements_reference"]):
        lot, gate = Lot(r, "autorisee", "restauration"), Gate(rules, ceilings)
        try:
            reasons = r.window(lot, gate, observe=observe)
        finally:
            stopped = lot.stop()
        windows.append(gate.summary())
        if reasons or not stopped:
            raise SystemExit(f"Référence inutilisable, aucun seuil figé : {reasons or 'arrêt incomplet'}")
    return {"revision": r.revision, "empreinte": r.versions["autorisee"], "fenetres": windows,
            "pire_p95_vu": {k: round(v, 2) for k, v in worst.items()}}


def ratio(after, before):
    return {name: {q: round(after[name][q] / before[name][q], 2) for q in ("p50", "p95")}
            for name in ("ttft_ms", "itl_ms")}


def rehearse(r, limits, candidates=("controle", "latence", "fonction")):
    """Version autorisée, candidates, arrêts décidés par la porte, restaurations, puis refus."""
    r.add("autorisee", build_version(r.revision))
    r.publish("autorisee")
    for index in range(r.rules["fenetre_requetes"] + 1):
        r.witness(index)
    steps = []
    report = {"versions": r.versions, "etapes": steps}
    lot, gate = Lot(r, "autorisee", "restauration"), Gate(r.rules, limits)
    try:
        failed = r.window(lot, gate)
        before = gate.summary()
        steps.append({"etape": "reference", "version": "autorisee", "arret": failed, **lot.facts(),
                      "indicateurs": before})
        for name in candidates:
            if failed:
                break
            r.add(name, build_version(r.revision, name))
            r.publish("autorisee", [name])
            drained = lot.stop()
            lot, gate = Lot(r, name, "pilote"), Gate(r.rules, limits)
            reasons = r.window(lot, gate)
            decided = time.perf_counter()
            step = {"etape": "candidate", "version": name, "arret": reasons, **lot.facts(),
                    "version_precedente_arretee": drained, "indicateurs": gate.summary()}
            steps.append(step)
            if not reasons:
                continue
            step["arret_complet"] = lot.stop()
            stopped = time.perf_counter()
            lot, gate = Lot(r, "autorisee", "restauration"), Gate(r.rules, limits)
            failed = gate.observe(lot.ask(0))
            resumed, control = time.perf_counter(), not failed
            failed = failed or r.window(lot, gate, 1)
            after = gate.summary()
            steps.append({
                "etape": "restauration", "version": "autorisee", "apres": name, "arret": failed,
                "controle_conforme": control, **lot.facts(),
                "decision_a_arret_s": round(stopped - decided, 2), "arret_a_reprise_s": round(resumed - stopped, 2),
                "interruption_s": round(resumed - decided, 2), "indicateurs": after,
                "rapport_apres_avant": ratio(after, before) if not failed else None})
        if not failed:
            report["refus"] = refusals(r, candidates[-1])
            # Les refus ne doivent pas perturber le lot en service.
            seen = lot.ask(0)
            report["service_apres_refus"] = {"conforme": seen.identical, "kv_sessions": seen.kv_sessions,
                                             "kv_octets": seen.kv_bytes}
    finally:
        report["arret_final_complet"] = lot.stop()
    report["controles"] = checks(report, candidates)
    report["repetition_reussie"] = all(report["controles"].values())
    return report


def refusals(r, candidate):
    altered = dict(r.files["autorisee"])
    altered["src/p2pinfer/engine.py"] += b"#"
    r.put("alteree", altered)
    r.put("ajout", {**r.files["autorisee"], "src/p2pinfer/ajout.py": b""})
    stranger = Ed25519PrivateKey.generate()
    r.put("registre", {"faux.json": sign_register(stranger, r.sequence + 1, r.versions[candidate])})
    return {
        "candidate": r.refused(candidate),
        "fichier_modifie": r.refused("alteree"),
        "fichier_ajoute": r.refused("ajout"),
        "registre_d_une_autre_cle": r.refused(candidate, "faux"),
        "registre_ancien_rejoue": r.refused("autorisee", "1"),
        # Témoin : la même vérification accepte la version autorisée.
        "temoin_autorisee": r.refused("autorisee"),
    }


def checks(report, candidates):
    steps = report["etapes"]
    tried = {s["version"]: s for s in steps if s["etape"] == "candidate"}
    restored = {s["apres"]: s for s in steps if s["etape"] == "restauration"}
    faulty = [c for c in candidates if c != "controle"]
    refused = dict(report.get("refus", {}))
    witness = refused.pop("temoin_autorisee", None)
    return {
        "reference_sous_les_seuils": not steps[0]["arret"],
        "controle_sans_arret": "controle" in tried and not tried["controle"]["arret"],
        "regressions_arretees_par_les_seuils": all(c in tried and bool(tried[c]["arret"]) for c in faulty),
        "arrets_complets_kv_zero": report["arret_final_complet"]
        and all(s["version_precedente_arretee"] and s.get("arret_complet", True) for s in tried.values()),
        "restaurations_conformes": all(c in restored and not restored[c]["arret"] for c in faulty),
        "empreintes_comparees": all(s["appairage_compare"] and s["empreintes_verifiees"] == 2 for s in steps),
        "refus_sur_les_deux_machines": bool(refused) and all(all(v) for v in refused.values()),
        "temoin_accepte": witness == [None, None],
        "service_intact_apres_refus": report.get("service_apres_refus") == {
            "conforme": True, "kv_sessions": 0, "kv_octets": 0},
    }


# -- Commandes -----------------------------------------------------------------------------------


def committed(path):
    """Commit qui contient l'état actuel du fichier. Refuse un fichier modifié ou non suivi."""
    name = path.relative_to(ROOT).as_posix()
    if git("status", "--porcelain", "--", name).strip():
        raise SystemExit(f"{name} doit être committé avant la mesure")
    return git("log", "-1", "--format=%H", "--", name).decode().strip()


def controller(args):
    import torch
    from scripts.test_lan_cpu import address, local_ip
    frozen, tool = committed(OBJECTIVES), committed(Path(__file__).resolve())
    objectives = json.loads(OBJECTIVES.read_text(encoding="utf-8"))
    rules, limits, reference = (objectives[k] for k in ("regles", "seuils", "reference"))
    if args.commande == "reference" and limits:
        raise SystemExit("seuils déjà figés")
    if args.commande == "repetition":
        if not limits:
            raise SystemExit("mesurer d'abord la référence")
        if digest_files(build_version(reference["revision"])) != reference["empreinte"]:
            raise SystemExit("la version autorisée n'est pas celle de la référence")
    target, name = address(args.distant.split("@")[1]), "essai-" + secrets.token_hex(4)
    second = SshMachine(args.distant, args.ssh_cle, args.ssh_hotes, args.python_distant,
                        f"{args.dossier_distant}\\{name}")
    try:
        if second.busy(args.port):
            raise SystemExit("un autre essai Python tourne sur le second PC, attendre sa fin")
        with tempfile.TemporaryDirectory(prefix="t093-", ignore_cleanup_errors=True) as temp:
            started = time.perf_counter()
            first = LocalMachine(Path(temp) / name, local_ip(target))
            r = Rehearsal(rules, reference["revision"] if reference else tool, first, second, args.port)
            if args.commande == "reference":
                objectives["reference"] = measure_reference(r)
                objectives["seuils"] = freeze(rules, objectives["reference"]["pire_p95_vu"])
                out, path = objectives, OBJECTIVES
            else:
                out, path = {
                    "task": "T-093",
                    "scope": "répétition de procédure, deux PC Windows, modèle CPU de développement ; "
                             "ni mise en service réelle, ni recette MVP",
                    "date": time.strftime("%Y-%m-%d"), "torch": torch.__version__,
                    "revision_code": r.revision, "commit_banc": tool, "commit_seuils": frozen,
                    "seuils": limits, **rehearse(r, limits),
                    "duree_s": round(time.perf_counter() - started, 1)}, args.rapport
    finally:
        second.remove()
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(out.get("controles") or out["seuils"], indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    roles = parser.add_subparsers(dest="commande", required=True)
    n = roles.add_parser("noeud", help="lancé par le contrôleur sur chaque machine")
    n.add_argument("role", choices=["premier", "dernier", "controle"])
    for name in ("version", "registre", "vu", "cle", "hote", "pair"):
        n.add_argument(f"--{name}", required=True)
    n.add_argument("--usage", choices=USAGES, required=True)
    n.add_argument("--port", type=int, required=True)
    for role in ("reference", "repetition"):
        c = roles.add_parser(role)
        c.add_argument("distant", help="utilisateur@adresse du second PC")
        c.add_argument("--ssh-cle", required=True)
        c.add_argument("--ssh-hotes", required=True, help="known_hosts où la clé du second PC est épinglée")
        c.add_argument("--python-distant", required=True)
        c.add_argument("--dossier-distant", required=True, help="dossier parent réservé à ce banc")
        c.add_argument("--port", type=int, default=49381,
                       help="port du second PC, celui que son propriétaire a ouvert pour le projet")
        if role == "repetition":
            c.add_argument("--rapport", type=Path, required=True)
    args = parser.parse_args()
    if args.commande == "noeud":
        sys.exit(node(args))
    controller(args)


if __name__ == "__main__":
    main()
