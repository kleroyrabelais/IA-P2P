"""T-094. Répétition sur deux PC : retrait de version et de nœud, révocation, purge, résidus.

Trois nœuds : ``c`` et ``x`` portent chacun un premier étage sur le principal, ``r`` le dernier étage
sur le second PC. ``x`` est retiré puis révoqué, ``c`` et ``r`` doivent continuer à servir.
Les résidus contrôlés et les critères sont figés dans ``bench/t094_criteres.json``.
Déploiement, registre signé et canal de contrôle viennent de T-093. ``src/`` n'est jamais modifié.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import queue
import random
import re
import secrets
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from bench import t093_pilot as pilote
from bench.t093_pilot import ROOT, NodeLost, Refusal

CRITERES = ROOT / "bench" / "t094_criteres.json"
NOEUDS = ("c", "x", "r")
CIBLES = re.compile(r"version-retiree|tmp|registre/\d+\.json|listes/\d+\.bin|identites/[cxr]"
                    r"|certificats/[cxr]\.cert|plancher-[cxr]")
ATTRIBUABLE = re.compile(r"p2pinfer|t09[34]|torch|noiseprotocol", re.I)
_sortie = threading.Lock()


def emit(event, **values):
    with _sortie:  # les sessions répondent depuis leur propre fil
        pilote.emit(event, **values)


# -- Relevé et purge des résidus, sans importer p2pinfer ------------------------------------------


def creation(pid):
    """Date de création d'un processus vivant, sinon ``None``. Un PID réutilisé a une autre date."""
    if sys.platform != "win32":
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            return None
        return None if fields[0] == "Z" else int(fields[19])
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.OpenProcess(0x1000, False, pid))
    if not handle:
        return None
    try:
        code, times = ctypes.c_ulong(), [ctypes.c_ulonglong() for _ in range(4)]
        kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.GetProcessTimes(handle, *map(ctypes.byref, times))
        return times[0].value if code.value == 259 else None  # 259 : encore actif
    finally:
        kernel.CloseHandle(handle)


def ecoute(port):
    """PID à l'écoute sur ce port. Sous Windows, le Python d'un venv lance un second processus."""
    if sys.platform != "win32":
        return set()
    lines = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True,
                           errors="replace").stdout.splitlines()
    rows = [line.split() for line in lines]
    return {int(r[-1]) for r in rows if len(r) >= 5 and r[1].endswith(f":{port}") and r[2].endswith(":0")}


def port_pris(host, port):
    try:
        socket.create_server((host, port)).close()
        return False
    except OSError:
        return True


def classer(path, registre, liste):
    """Classe d'un fichier du dossier du banc, d'après ``t094_criteres.json``."""
    head, _, rest = path.partition("/")
    name = rest.split("/")[0].split(".")[0]
    if head in ("tmp", "envoi.zip") or "__pycache__" in path.split("/"):
        return "temporaires"
    if head in ("version-retiree", "version-gardee", "outil", "reseau", "autorite", "journaux"):
        return head.replace("-", "_")
    if head == "identites" and name in NOEUDS:
        return "identite_retiree" if name == "x" else "identites_restantes"
    if head == "certificats" and name in NOEUDS:
        return "certificats_retires" if name == "x" else "certificats_restants"
    if head == "registre" and rest.endswith(".json"):
        return "registre_courant" if name == str(registre) else "registres_anciens"
    if head == "listes" and rest.endswith(".bin"):
        return "liste_courante" if name == str(liste) else "listes_anciennes"
    if path == "plancher-x":
        return "identite_retiree"
    if path == "sequence" or path.startswith("plancher-"):
        return "etat_anti_rejeu"
    return "outil" if path == "marque" else "inattendu"


def exterieur():
    """Noms au premier niveau des dossiers où un programme laisse d'habitude des traces."""
    folders = {tempfile.gettempdir(), str(Path.home()), str(Path.home() / ".cache"),
               *(os.environ[k] for k in ("LOCALAPPDATA", "APPDATA") if k in os.environ)}
    return sorted(f"{i}/{name}" for i, folder in enumerate(sorted(folders))
                  if os.path.isdir(folder) for name in os.listdir(folder))


def prompt(index):
    """Mêmes ids que ``pilote.request``, sans charger torch."""
    rng = random.Random(index)
    return [rng.randrange(256) for _ in range(pilote.LENGTHS[index % len(pilote.LENGTHS)])]


def marqueurs(adresses):
    """Débuts de prompts du banc et adresses, cherchés dans les journaux. Jamais publiés."""
    found = [a.encode() for a in adresses if a]
    for index in range(len(pilote.LENGTHS)):
        ids = list(map(str, prompt(index)[:6]))
        found += [", ".join(ids).encode(), ",".join(ids).encode()]
    return found


def cles(folder, names=NOEUDS):
    """Chaque clé privée présente, brute et en hexadécimal."""
    raw = [p.read_bytes() for n in names for p in [folder / "identites" / n / "cle"] if p.is_file()]
    halves = [k[i:i + 32] for k in raw for i in (0, 32)]
    return halves + [h.hex().encode() for h in halves]


def copies(folder, needles):
    """Fichiers hors de ``identites`` qui contiennent une de ces clés."""
    count = 0
    for path in folder.rglob("*"):
        if path.is_file() and path.relative_to(folder).parts[0] != "identites":
            data = path.read_bytes()
            count += any(n in data for n in needles)
    return count


def relever(folder, ask):
    """Compte ce qui reste. ``ask`` : processus, ports, empreinte retirée, documents courants."""
    folder, files, size = Path(folder), Counter(), 0
    paths = [p for p in folder.rglob("*") if p.is_file() or p.is_symlink()]
    for path in paths:
        files[classer(path.relative_to(folder).as_posix(), ask["registre"], ask["liste"])] += 1
        size += path.lstat().st_size
    keys = cles(folder)
    logs = [p.read_bytes() for p in paths if p.parent.name == "journaux"]
    return {
        "fichiers": dict(sorted(files.items())), "octets": size,
        "processus": {g: sum(creation(pid) == born for pid, born in found)
                      for g, found in ask["processus"].items()},
        "ports": {g: sum(port_pris(h, p) for h, p in found) for g, found in ask["ports"].items()},
        "registres_citant_la_version_retiree": sum(
            ask["empreinte"].encode() in p.read_bytes() for p in paths if p.parent.name == "registre"),
        "journaux_octets": sum(map(len, logs)),
        "journaux_marqueurs": sum(d.count(n) for d in logs for n in [*marqueurs(ask["adresses"]), *keys]),
        "copies_de_cles": copies(folder, keys)}


def purger(folder, targets, mark):
    """Supprime des chemins nommés un à un, vérifiés sous le dossier marqué par ce passage.

    Suppression ordinaire : le contenu peut subsister sur le disque."""
    root = Path(folder).resolve()
    if (root / "marque").read_text() != mark:
        raise ValueError("dossier d'un autre passage")
    chosen = []
    for target in targets:
        path = root / target
        if not CIBLES.fullmatch(target) or path.resolve() != path or root not in path.parents:
            raise ValueError("cible de purge refusée")
        inside = sorted(path.rglob("*"), reverse=True) if path.is_dir() else []
        if any(p.resolve() != p for p in inside):
            raise ValueError("lien dans une cible de purge")
        chosen += [*inside, path]
    removed = 0
    for path in chosen:
        if path.is_dir():
            path.rmdir()
        elif path.exists():
            path.unlink()
            removed += 1
    return removed


def outil(role, folder):
    """Rôles brefs, une question JSON en entrée."""
    ask = json.loads(sys.stdin.readline(1 << 20))
    if role == "releve":
        out = relever(folder, ask)
        if ask["exterieur"]:
            out["noms"] = exterieur()
        emit("releve", **out)
    elif role == "purge":
        gone = [t.split("/")[1] for t in ask["cibles"] if t.startswith("identites/")]
        found = copies(folder, cles(folder, gone))
        emit("purge", supprimes=purger(folder, ask["cibles"], ask["marque"]), copies_de_cles=found)
    elif role == "cles":
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        public = {}
        for name in ask["noms"]:
            pair = Ed25519PrivateKey.generate(), X25519PrivateKey.generate()
            target = folder / "identites" / name
            target.mkdir(parents=True)
            (target / "cle").write_bytes(b"".join(k.private_bytes_raw() for k in pair))
            public[name] = [k.public_key().public_bytes_raw().hex() for k in pair]
        emit("cles", publiques=public)
    elif role == "temoin":
        # Résidus laissés exprès : un fichier par classe, un processus et un port.
        for name in ("version-retiree/residu.py", "identites/x/cle", "tmp/residu"):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(os.urandom(64))
        with socket.create_server((ask["hote"], ask["port"])) as held:
            emit("temoin", processus=[[os.getpid(), creation(os.getpid())]],
                 ports=[[ask["hote"], held.getsockname()[1]]])
            sys.stdin.readline()


# -- Nœud ---------------------------------------------------------------------------------------


class Noeud:
    """Partie commune : identité lue sur disque, liste courante, worker et réponses d'état."""

    def __init__(self, args, folder, worker):
        from p2pinfer.worker import LOOPBACK
        self.folder, self.worker, self.name = folder, worker, args.nom
        self.draining = False
        self.floor_path = folder / f"plancher-{self.name}"
        self.floor = int(self.floor_path.read_text()) if self.floor_path.exists() else 0
        self.listing = self.read("listes", f"{args.liste}.bin")
        self.installed = time.perf_counter()
        peers = ("c", "x") if self.name == "r" else ("r",)
        self.routes = {n: self.route(n, self.floor) for n in peers}
        pids = {os.getpid(), worker.proc.pid, *ecoute(worker.port)}
        self.traces = {"processus": [[p, creation(p)] for p in sorted(pids)], "ports": [[LOOPBACK, worker.port]]}

    def read(self, *parts):
        return self.folder.joinpath(*parts).read_bytes()

    def route(self, peer, floor, listing=None):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        from p2pinfer.lan import Route
        from p2pinfer.protocol import PrivacyProfile
        key, other = self.read("identites", self.name, "cle"), self.read("certificats", f"{peer}.cert")
        return Route(self.read("reseau", "reseau.bin"), self.read("reseau", "autorite.bin"),
                     self.read("certificats", f"{self.name}.cert"), other,
                     Ed25519PrivateKey.from_private_bytes(key[:32]), X25519PrivateKey.from_private_bytes(key[32:]),
                     (lambda: self.listing) if listing is None else (lambda: listing),
                     PrivacyProfile.TRUSTED, frozenset([other[32:64]]), floor)

    def verdict(self, route):
        from p2pinfer.errors import P2PError
        try:
            route.check(self.name != "r")
            return "ok"
        except P2PError as exc:
            return exc.code.value

    def install(self, generation):
        """Donne la liste aux routes en service. Le plancher conservé suit la dernière acceptée."""
        self.listing = self.read("listes", f"{generation}.bin")
        self.installed = time.perf_counter()
        found = {name: self.verdict(route) for name, route in self.routes.items()}
        if "ok" in found.values():
            self.floor = generation
            self.floor_path.write_text(str(generation))
        emit("liste", pairs=found)

    def common(self, words):
        if words[0] == "etat":
            state = self.worker.kv_state()
            emit("etat", sessions=state["sessions"], octets=state["kv_reserved_bytes"], pret=not self.draining)
        elif words[0] == "liste":
            self.install(int(words[1]))
        elif words[0] == "neuve":  # route recréée, comme après un redémarrage
            floor = self.floor if words[3] == "plancher" else 0
            route = self.route(words[1], floor, self.read("listes", f"{words[2]}.bin"))
            emit("neuve", verdict=self.verdict(route))
        else:
            raise ValueError("commande inconnue")

    def loop(self, handle):
        while True:
            words = pilote.command()
            if words == ["arret"]:
                return
            if not handle(words):
                self.common(words)


def dernier(args, folder):
    from p2pinfer.errors import P2PError
    from p2pinfer.host_quota import QuotaSpec
    from p2pinfer.lan import AgentServer, serve_agent
    from p2pinfer.worker import launch_worker
    from scripts.test_lan_cpu import CUT, MODEL

    expected, accepted, active, ended = queue.Queue(), Counter(), Counter(), {}

    def relay(sock):
        name = expected.get(timeout=5)  # le pair attendu vient du contrôleur, jamais du réseau
        accepted[name] += 1
        active[name] += 1
        code = "OK"
        try:
            serve_agent(sock, node.routes[name], worker.port, timeout=60)
        except P2PError as exc:
            code = exc.code.value
            raise
        finally:
            active[name] -= 1
            ended.setdefault(name, []).append((time.perf_counter(), code))

    def handle(words):
        if words[0] == "attendre":
            while not expected.empty():
                expected.get_nowait()
            expected.put(words[1])
            emit("attendu")
        elif words[0] == "liens":
            emit("liens", acceptes=dict(accepted), ouverts=dict(active),
                 refus={n: sum(c == "E_UNTRUSTED" for _, c in list(e)) for n, e in dict(ended).items()})
        elif words[0] == "coupure":  # première fin de lien de ce pair après l'installation de la liste
            deadline = time.monotonic() + 5
            while True:
                after = [(1000 * (t - node.installed), c) for t, c in list(ended.get(words[1], []))
                         if t >= node.installed]
                if after or time.monotonic() > deadline:
                    break
                time.sleep(0.005)
            emit("coupure", delai_ms=round(after[0][0], 2) if after else None, code=after[0][1] if after else None)
        else:
            return False
        return True

    worker = launch_worker(7, CUT, MODEL.n_layers, quota=QuotaSpec(cpu_percent=50, ram_bytes=2 << 30))
    server = None
    try:
        node = Noeud(args, folder, worker)
        listener = socket.create_server((args.hote, args.port), backlog=4)
        server = AgentServer(listener, relay, max_links=8, allowed=[args.pair])
        node.traces["ports"].append([args.hote, server.address[1]])
        emit("pret", port=server.address[1], **node.traces)
        node.loop(handle)
    finally:
        pilote.finish(worker)
        if server is not None:
            server.close()


def premier(args, folder):
    from p2pinfer.errors import ErrorCode, P2PError
    from p2pinfer.lan import AgentServer, connect_agent, forward_agent
    from p2pinfer.pipeline_client import PipelineClient, PipelineConfig
    from p2pinfer.protocol import PrivacyProfile
    from p2pinfer.worker import launch_worker
    from scripts.test_lan_cpu import CUT, MODEL

    pipes, running, target = [], {}, {}

    def relay(sock):
        forward_agent(sock, node.routes["r"], args.pair, target["port"], timeout=60)

    def answer(index, count, pipe):
        ids, params, sid = pilote.request(index)
        tokens = []

        def seen(i, token):
            tokens.append(token)
            running["index"] = len(tokens)
            if i == 4 and count > 100:
                emit("en_cours")

        try:
            result = pipe.generate(ids, count, params, session_id=sid, on_token=seen)
            issue = "annulee" if result.cancelled else "ok"
        except P2PError as exc:
            issue = exc.code.value
        running.clear()
        emit("reponse", issue=issue, tokens=len(tokens), empreinte=pilote.digest_tokens(tokens))

    def handle(words):
        if words[0] == "ouvrir":
            target["port"] = int(words[1])
            pipe = PipelineClient(PipelineConfig.for_local_model(
                MODEL, 7, worker.port, privacy=PrivacyProfile.TRUSTED, timeout_s=60))
            pipe.connect()  # rend la main quand toute la chaîne a négocié
            pipes.append(pipe)
            emit("ouvert")
        elif words[0] == "connexion":  # négociation seule, avec la preuve des deux identités
            try:
                connect_agent(node.routes["r"], args.pair, int(words[1]), 10, PrivacyProfile.TRUSTED).close()
                emit("connexion", issue="ok")
            except P2PError as exc:
                emit("connexion", issue=exc.code.value)
        elif words[0] == "requete":
            if node.draining:  # admission fermée par le banc : le worker n'a pas de drainage progressif
                emit("reponse", issue=ErrorCode.E_NO_CAPACITY.value, tokens=0)
                return True
            pipe = pipes[int(words[3])]
            running.update(index=0, pipe=pipe)
            threading.Thread(target=answer, args=(int(words[1]), int(words[2]), pipe), daemon=True).start()
        elif words[0] == "drainage":
            node.draining = True
            pipe = running.get("pipe")
            emit("drainage", index=running.get("index"))
            if pipe is not None:
                timer = threading.Timer(float(words[1]), pipe.request_cancel)
                timer.daemon = True
                timer.start()
        else:
            return False
        return True

    with socket.create_server(("127.0.0.1", 0)) as listener:
        server = AgentServer(listener, relay)
        worker = launch_worker(7, 0, CUT, next_hop=server.address)
        try:
            node = Noeud(args, folder, worker)
            node.traces["ports"].append(list(server.address))
            emit("pret", **node.traces)
            node.loop(handle)
        finally:
            pilote.finish(worker)
            for pipe in pipes:
                pipe.close()
            server.close()


def noeud(args):
    folder = Path.cwd().parent
    if args.role in ("releve", "purge", "cles", "temoin"):
        outil(args.role, folder)
        return 0
    version = folder / args.version
    try:
        found = pilote.check_version(version, folder / "registre" / f"{args.registre}.json",
                                     bytes.fromhex(args.cle), args.usage, folder / args.vu)
    except Refusal as exc:
        emit("refus", code="E_UNTRUSTED", motif=str(exc))
        return 3
    emit("verifiee", empreinte=found)
    if args.role == "controle":
        return 0
    for name in ("tmp", "journaux"):
        (folder / name).mkdir(exist_ok=True)
    os.environ["TEMP"] = os.environ["TMP"] = os.environ["TMPDIR"] = str(folder / "tmp")
    log = os.open(folder / "journaux" / f"{args.nom}.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(log, 2)
    sys.path.insert(0, str(version / "src"))
    import p2pinfer
    if version.resolve() not in Path(p2pinfer.__file__).resolve().parents:
        raise RuntimeError("le code importé ne vient pas de la version vérifiée")
    try:
        (dernier if args.nom == "r" else premier)(args, folder)
    except NodeLost:
        return 1
    except Exception as exc:  # le type suffit, le message pourrait citer une adresse
        emit("echec", type=type(exc).__name__)
        return 1
    return 0


# -- Machines ------------------------------------------------------------------------------------


class Locale(pilote.LocalMachine):
    def start(self, *args):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8"}
        return pilote.Process([self.python, "-u", "-m", "bench.t094_retrait", "noeud", *map(str, args)],
                              cwd=self.folder / "outil", env=env)


class Distante(pilote.SshMachine):
    def start(self, *args):
        line = (f"cd {self.folder}\\outil && set PYTHONDONTWRITEBYTECODE=1&& set PYTHONIOENCODING=utf-8&& "
                f"{self.python} -u -m bench.t094_retrait noeud {' '.join(map(str, args))}")
        return pilote.Process(["ssh", *self.options, self.target, line])

    def present(self):
        return "oui" in self.run(f"if exist {self.folder} (echo oui) else (echo non)")


# -- Contrôleur ------------------------------------------------------------------------------------


def capacites(etats):
    """Ce que le dépôt sait faire d'une capacité : santé déclarée, choix de route et plan.

    Aucune annonce n'existe sur le réseau : l'état ``pret`` vient du canal de contrôle du banc.
    """
    from p2pinfer.errors import P2PError
    from p2pinfer.health import HealthDetector
    from p2pinfer.launch_plan import build_plan, parse_hosts
    from p2pinfer.route_choice import RouteEstimate, choose_route
    from p2pinfer.worker import local_manifest
    from scripts.test_lan_cpu import MODEL

    ready = []
    for name, pret in etats.items():
        health = HealthDetector()
        if pret is not None:  # None : nœud arrêté, aucun battement
            health.heartbeat(0, ready=pret)
        if health.snapshot().available:
            ready.append(name)

    def plan(names):
        hosts = parse_hosts({"hosts": [{"id": n, "vram_total_bytes": 8 << 30, "quota_bytes": 1_000_000}
                                        for n in [*names, "r"]]})
        out = build_plan(local_manifest(MODEL, 7), hosts, context=32)
        return [s["host_id"] for s in out["slices"]] if out["feasible"] else []

    # ``x`` a la meilleure estimation : seul son retrait peut faire choisir ``c``.
    routes = [RouteEstimate(n, "prive", "dev", {"x": 10_000, "c": 12_000}[n], 0, 0, 0, 0) for n in ready]
    try:
        route = choose_route(routes, trust_scope="prive", compatibility_id="dev", expected_steps=100).chosen_id
    except P2PError as exc:
        route = exc.code.value
    return {"disponibles": ready, "route": route, "plan": plan(sorted(ready, reverse=True)[:1]),
            "plan_si_budgets_non_mis_a_jour": plan(["x"])}


class Repetition(pilote.Rehearsal):
    def __init__(self, criteria, revision, principal, second, port=0):
        super().__init__(criteria["regles"], revision, principal, second, port)
        self.criteria, self.mark = criteria, secrets.token_hex(16)
        self.machines = {"principal": principal, "second": second}
        self.put("outil", {name: (ROOT / name).read_bytes()
                           for name in ("bench/t094_retrait.py", "bench/t094_criteres.json")})
        self.put(".", {"marque": self.mark.encode()})
        self.nodes, self.traces, self.liste = {}, {}, 0

    # -- outils

    def ask(self, machine, role, event, **question):
        process = machine.start(role)
        try:
            process.send(json.dumps(question))
            return process.expect(event)
        finally:
            process.close()

    def audit(self, groups=NOEUDS, outside=False):
        out = {}
        for label, machine in self.machines.items():
            mine = {n: t for n, t in self.traces.items() if n in groups and t["machine"] == label}
            out[label] = self.ask(
                machine, "releve", "releve", registre=self.sequence, liste=self.liste,
                processus={n: t["processus"] for n, t in mine.items()},
                ports={n: t["ports"] for n, t in mine.items()},
                empreinte=self.versions.get("version-retiree", "-"), exterieur=outside,
                adresses=[m.address for m in self.machines.values() if m.address != "127.0.0.1"])
            del out[label]["event"]
        return out

    def purge(self, *targets):
        removed, found = {}, 0
        for label, machine in self.machines.items():
            out = self.ask(machine, "purge", "purge", cibles=targets, marque=self.mark)
            removed[label], found = out["supprimes"], found + out["copies_de_cles"]
        return removed, found

    def lancer(self, name, version, role="noeud", usage="restauration", register=None, vu="sequence",
               machine=None):
        host = machine or (self.second if name == "r" else self.principal)
        peer = self.second if host is self.principal else self.principal
        return host.start(role, "--nom", name, "--version", version, "--registre", register or self.sequence,
                          "--vu", vu, "--cle", self.key.public_key().public_bytes_raw().hex(), "--usage", usage,
                          "--hote", host.address, "--pair", peer.address, "--port", self.port,
                          "--liste", self.liste)

    def refus(self, version, usage="restauration", register=None, vu="sequence"):
        """Motif par machine, ``None`` si la version est acceptée."""
        found = []
        for p in [self.lancer("c", version, "controle", usage, register, vu, m) for m in self.machines.values()]:
            try:
                p.expect("verifiee")
                found.append(None)
            except Refusal as exc:
                found.append(str(exc))
            finally:
                p.close()
        return found

    def demarrer(self, version, *names):
        for name in names:  # un par un jusqu'à la vérification : l'état anti-rejeu est partagé
            self.nodes[name] = self.lancer(name, version)
            if self.nodes[name].expect("verifiee")["empreinte"] != self.versions[version]:
                raise Refusal("empreinte inattendue")
        for name in names:
            ready = self.nodes[name].expect("pret")
            trace = self.traces.setdefault(name, {"machine": "second" if name == "r" else "principal",
                                                  "processus": []})
            trace["processus"] += ready["processus"]  # les précédents restent contrôlés
            trace["ports"] = ready["ports"]  # un ancien port éphémère peut être repris par un autre programme
            if name == "r":
                self.service = ready["port"]

    def call(self, name, event, *words):
        self.nodes[name].send(*words)
        out = self.nodes[name].expect(event)
        del out["event"]
        return out

    def ouvrir(self, name):
        self.call("r", "attendu", "attendre", name)
        self.call(name, "ouvert", "ouvrir", self.service)

    def connexion(self, name):
        self.call("r", "attendu", "attendre", name)
        return self.call(name, "connexion", "connexion", self.service)["issue"]

    def conforme(self, out, index, count):
        """Sortie identique au témoin, ou préfixe exact si la session a été écourtée."""
        from p2pinfer.pipeline_client import reference_generate
        from scripts.test_lan_cpu import MODEL
        if (index, count) not in self._witness:
            ids, params, sid = pilote.request(index)
            self._witness[index, count] = reference_generate(MODEL, 7, ids, count, params, sid)
        tokens = self._witness[index, count][:out["tokens"]]
        return out["tokens"] > 0 and out["empreinte"] == pilote.digest_tokens(tokens)

    def service_ok(self, name, link=0):
        rules, good = self.rules, 0
        for index in range(rules["requetes_de_controle"]):
            out = self.call(name, "reponse", "requete", index, rules["tokens_par_requete"], link)
            good += (out["issue"] == "ok" and out["tokens"] == rules["tokens_par_requete"]
                     and self.conforme(out, index, rules["tokens_par_requete"]))
        return good == rules["requetes_de_controle"]

    def kv(self, *names):
        """Sessions et octets réservés, après une seconde au plus pour la libération."""
        deadline = time.monotonic() + self.rules["liberation_kv_s"]
        while True:
            states = [self.call(n, "etat", "etat") for n in names]
            total = [sum(s[k] for s in states) for k in ("sessions", "octets")]
            if total == [0, 0] or time.monotonic() > deadline:
                return total
            time.sleep(0.02)

    def drainer(self, name, delay, between=None):
        """Session longue, ordre de drainage pendant le calcul, demande refusée, fin de la session."""
        count = self.rules["tokens_session_longue"]
        self.call(name, "en_cours", "requete", 0, count, 0)
        at = self.call(name, "drainage", "drainage", delay)["index"]
        refused = self.call(name, "reponse", "requete", 1, 24, 0)["issue"]
        during = between and between()
        out = self.nodes[name].expect("reponse")
        return {"index_au_drainage": at, "nouvelle_demande": refused, "issue": out["issue"],
                "tokens": out["tokens"], "conforme_au_temoin": self.conforme(out, 0, count),
                "kv_apres": self.kv(name, "r"), **({"autre_noeud_conforme": during} if between else {})}

    def arreter(self, *names):
        done = {}
        for name in names:
            self.nodes[name].send("arret")
            out = self.nodes[name].expect("arrete")
            done[name] = {"complet": out["complet"], "kv_octets": out["octets"]}
            self.nodes.pop(name).close()
        return done

    def fermer(self):
        for node in self.nodes.values():
            node.close()

    # -- autorité

    def adherer(self):
        """Commandes d'adhésion de T-322, utilisées telles quelles. Clé d'autorité jamais écrite."""
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from p2pinfer.lan import CONTRIBUTOR
        from p2pinfer.membership import Authority
        folder = self.principal.folder / "autorite"
        folder.mkdir()
        self.authority = Authority(folder / "etat.db", Ed25519PrivateKey.generate())
        self.authority.initialize()
        public = {**self.ask(self.principal, "cles", "cles", noms=["c", "x"])["publiques"],
                  **self.ask(self.second, "cles", "cles", noms=["r"])["publiques"]}
        self.public = {n: [bytes.fromhex(k) for k in keys] for n, keys in public.items()}
        self.put("certificats", {f"{n}.cert": self.authority.redeem(self.authority.invite(*keys, CONTRIBUTOR))
                                 for n, keys in self.public.items()})
        self.put("reseau", {"reseau.bin": self.authority.snapshot()[0], "autorite.bin": self.authority.public})
        self.diffuser()

    def diffuser(self):
        """Dépose la liste courante. Chaque nœud l'applique seulement sur ordre."""
        _, self.liste, listing = self.authority.snapshot()
        self.put("listes", {f"{self.liste}.bin": listing})

    def ligne_revoquee(self):
        with closing(sqlite3.connect(self.authority.path)) as db:
            return db.execute("SELECT count(*) FROM members WHERE revoked=1 AND peer=?",
                              (self.public["x"][0],)).fetchone()[0]


def vides(audit, classes):
    return all(not found["fichiers"].get(c) for found in audit.values() for c in classes)


def inertes(audit, name=None):
    return all(not count for found in audit.values() for kind in ("processus", "ports")
               for n, count in found[kind].items() if name in (None, n))


def retrait_de_version(r, report):
    old, new = "version-retiree", "version-gardee"
    files = pilote.build_version(r.revision)
    r.add(new, files)
    r.add(old, pilote.build_version(r.revision, "controle"))  # un commentaire : même calcul, autre empreinte
    r.publish(old)
    r.demarrer(old, "r", "c", "x")
    for name in ("c", "x"):
        r.ouvrir(name)
    out = report["version"] = {"service_avant": [r.service_ok("c"), r.service_ok("x")]}
    report["releves"]["en_service"] = r.audit()
    r.publish(new)
    # Le registre n'est lu qu'au démarrage : une version déjà lancée continue.
    out["sert_encore_apres_retrait_du_registre"] = r.service_ok("x")
    out["drainage"] = r.drainer("c", 30)
    out["arret"] = r.arreter("c", "x", "r")
    out["refus"] = {"demarrage": r.refus(old, "pilote"), "restauration": r.refus(old)}
    # Risque mesuré : l'état anti-rejeu de T-093 n'avance qu'à la première version acceptée.
    out["ancien_registre_avant_acceptation_du_nouveau"] = r.refus(old, register=1)
    out["refus"]["temoin_version_gardee"] = r.refus(new)
    out["refus"]["ancien_registre"] = r.refus(old, register=1)
    # Risque mesuré : sans l'état anti-rejeu, l'ancien registre redevient acceptable.
    out["ancien_registre_sans_etat_anti_rejeu"] = r.refus(old, register=1, vu="tmp/vierge")
    out["fichiers_purges"], _ = r.purge(old, "registre/1.json", "tmp")
    r.put(old, r.files[old])
    out["refus"]["nouveau_depot"] = r.refus(old)
    r.purge(old)
    out["refus"]["apres_purge"] = r.refus(old)
    report["releves"]["apres_version"] = r.audit()


def retrait_de_noeud(r, report):
    r.demarrer("version-gardee", "r", "c", "x")
    for name in ("c", "x"):
        r.ouvrir(name)
    out = report["noeud"] = {"service_avant": [r.service_ok("c"), r.service_ok("x")]}

    def states(*names):
        return {n: r.call(n, "etat", "etat")["pret"] if n in names else None for n in ("c", "x")}

    out["capacites_avant"] = capacites(states("c", "x"))
    out["drainage"] = r.drainer("x", r.rules["delai_de_drainage_s"], lambda: r.service_ok("c"))
    out["capacites_pendant"] = capacites(states("c", "x"))
    out["arret"] = r.arreter("x")
    out["capacites_apres"] = capacites(states("c"))
    out["kv_restant"] = r.kv("c", "r")


def revocation(r, report):
    rules, old = r.rules, r.liste
    count, out = rules["tokens_session_longue"], report.setdefault("revocation", {})
    started = time.perf_counter()
    r.authority.revoke(r.public["x"][0])
    r.demarrer("version-gardee", "x")  # son propriétaire le relance, avec l'ancienne liste
    r.ouvrir("x")  # lien 0, actif
    r.ouvrir("x")  # lien 1, laissé sans trafic
    out["avant_diffusion"] = {"reconnexion": r.connexion("x"), "service": r.service_ok("x")}
    r.diffuser()
    new = r.liste
    r.call("x", "en_cours", "requete", 0, count, 0)
    out["liste_installee"] = r.call("r", "liste", "liste", new)["pairs"]
    out["revocation_a_installation_s"] = round(time.perf_counter() - started, 2)
    cut = r.nodes["x"].expect("reponse")
    out["lien_actif"] = {**r.call("r", "coupure", "coupure", "x"), "issue_cote_retire": cut["issue"],
                         "tokens_recus": cut["tokens"], "tokens_demandes": count}
    time.sleep(rules["attente_lien_inactif_s"])
    idle = r.call("r", "liens", "liens")["ouverts"].get("x", 0)
    late = r.call("x", "reponse", "requete", 1, rules["tokens_par_requete"], 1)
    out["lien_inactif"] = {"encore_ouvert": idle, "attente_s": rules["attente_lien_inactif_s"],
                           "issue": late["issue"], "tokens": late["tokens"]}
    out["kv_apres_coupure"] = r.kv("x", "r")

    def refusals():
        return r.call("r", "liens", "liens")["refus"].get("x", 0)

    before = refusals()
    issue, deadline = r.connexion("x"), time.monotonic() + 5
    while (seen := refusals()) == before and time.monotonic() < deadline:
        time.sleep(0.05)
    out["reconnexion"] = {"issue_cote_retire": issue, "refus_E_UNTRUSTED_cote_second_pc": seen - before}
    r.call("c", "liste", "liste", new)
    out["service_apres"] = r.service_ok("c")
    out["liste_rejouee"] = {"pairs": r.call("r", "liste", "liste", old)["pairs"],
                            "reconnexion_du_retire": r.connexion("x"),
                            "reconnexion_du_noeud_autorise": r.connexion("c"),
                            # Effet de bord : une liste refusée coupe aussi les pairs autorisés.
                            "service_du_noeud_autorise": r.service_ok("c")}
    out["liste_retablie"] = {"pairs": r.call("r", "liste", "liste", new)["pairs"],
                             "reconnexion_du_noeud_autorise": r.connexion("c")}
    r.ouvrir("c")
    out["liste_retablie"]["service_sur_un_lien_rouvert"] = r.service_ok("c", 1)
    out["route_neuve"] = {
        "ancienne_liste_avec_plancher": r.call("r", "neuve", "neuve", "x", old, "plancher")["verdict"],
        "ancienne_liste_sans_plancher": r.call("r", "neuve", "neuve", "x", old, "aucun")["verdict"],
        "liste_courante_sans_plancher": r.call("r", "neuve", "neuve", "x", new, "aucun")["verdict"]}
    from p2pinfer.errors import P2PError
    from p2pinfer.lan import CONTRIBUTOR
    try:
        r.authority.invite(*r.public["x"], CONTRIBUTOR)
        out["nouvelle_invitation"] = "acceptée"
    except P2PError as exc:
        out["nouvelle_invitation"] = exc.code.value
    out["arret"] = r.arreter("x")
    out["kv_restant"] = r.kv("c", "r")
    report["releves"]["avant_purge_noeud"] = r.audit()
    out["fichiers_purges"], out["copies_de_cles"] = r.purge(
        "identites/x", "plancher-x", "certificats/x.cert", *(f"listes/{n}.bin" for n in range(1, new)))
    report["releves"]["apres_noeud"] = r.audit()
    out["ligne_revoquee_conservee"] = r.ligne_revoquee()
    out["service_apres_purge"] = r.service_ok("c", 1)


def fin(r, report):
    out = report["fin"] = {}
    r.authority.revoke(r.public["r"][0])
    r.diffuser()
    before = Counter(r.call("r", "liens", "liens")["acceptes"])
    out["liste_installee_sur_le_principal"] = r.call("c", "liste", "liste", r.liste)["pairs"]
    out["connexion_vers_le_second_pc"] = r.connexion("c")
    out["connexions_recues_par_le_second_pc"] = sum(
        (Counter(r.call("r", "liens", "liens")["acceptes"]) - before).values())
    out["arret"] = r.arreter("c", "r")
    r.purge("identites/c", "identites/r", "certificats/c.cert", "certificats/r.cert", "tmp",
            *(f"listes/{n}.bin" for n in range(1, r.liste)))
    report["releves"]["fin"] = r.audit()
    # Témoin : le même relevé doit voir des résidus laissés exprès.
    left, names = [], [f"temoin_{label}" for label in r.machines]
    try:
        for name, (label, machine) in zip(names, r.machines.items()):
            left.append(machine.start("temoin"))
            left[-1].send(json.dumps({"hote": machine.address, "port": r.port if label == "second" else 0}))
            found = left[-1].expect("temoin")
            r.traces[name] = {"machine": label, "processus": found["processus"], "ports": found["ports"]}
        report["releves"]["temoin"] = r.audit(names)
    finally:
        for process in left:
            process.close()
    r.purge("version-retiree", "identites/x", "tmp")
    report["releves"]["apres_temoin"] = r.audit((*NOEUDS, *names))


def verifier(report, criteria):
    """Un booléen par critère figé."""
    version, node, revoked, end, seen = (report[k] for k in ("version", "noeud", "revocation", "fin", "releves"))
    zero, long = criteria["a_zero"], criteria["regles"]["tokens_session_longue"]
    denied, stop = "E_UNTRUSTED", {"complet": True, "kv_octets": 0}
    refused = {k: v for k, v in version["refus"].items() if k != "temoin_version_gardee"}
    ending, cancelled, before = version["drainage"], node["drainage"], node["capacites_avant"]
    cut, idle, replay = revoked["lien_actif"], revoked["lien_inactif"], revoked["liste_rejouee"]
    planted = {"version_retiree": 1, "identite_retiree": 1, "temporaires": 1}
    return {
        "version_session_en_cours_terminee": ending["issue"] == "ok" and ending["tokens"] == long
        and ending["conforme_au_temoin"] and 0 < (ending["index_au_drainage"] or 0) < long,
        "version_nouvelles_sessions_refusees": ending["nouvelle_demande"] == "E_NO_CAPACITY",
        "version_arret_complet_kv_zero": ending["kv_apres"] == [0, 0]
        and list(version["arret"].values()) == [stop] * 3,
        "version_refusee_partout": all(all(v) for v in refused.values())
        and version["refus"]["temoin_version_gardee"] == [None, None],
        "version_ancien_registre_refuse": all(version["refus"]["ancien_registre"]),
        "version_residus_purges": vides(seen["apres_version"], zero["version"]) and inertes(seen["apres_version"])
        and not any(f["registres_citant_la_version_retiree"] for f in seen["apres_version"].values()),
        "noeud_session_annulee_proprement": cancelled["issue"] == "annulee" and 0 < cancelled["tokens"] < long
        and cancelled["conforme_au_temoin"] and cancelled["kv_apres"] == [0, 0],
        "noeud_nouvelles_sessions_refusees": cancelled["nouvelle_demande"] == "E_NO_CAPACITY",
        "noeud_absent_des_plans": before["route"] == "x" and before["plan"] == ["x", "r"]
        and all(node[k]["route"] == "c" and node[k]["plan"] == ["c", "r"]
                for k in ("capacites_pendant", "capacites_apres")),
        "noeud_arret_complet_kv_zero": node["arret"] == revoked["arret"] == {"x": stop}
        and node["kv_restant"] == revoked["kv_restant"] == [0, 0],
        "revocation_temoin_accepte_avant": revoked["avant_diffusion"] == {"reconnexion": "ok", "service": True},
        "revocation_lien_actif_coupe": cut["code"] == denied and cut["issue_cote_retire"] != "ok"
        and cut["tokens_recus"] < long and cut["delai_ms"] <= criteria["regles"]["coupure_lien_actif_max_ms"],
        "revocation_lien_inactif_inutilisable": idle["issue"] != "ok" and idle["tokens"] == 0,
        "revocation_reconnexion_refusee": revoked["reconnexion"]["issue_cote_retire"] != "ok"
        and revoked["reconnexion"]["refus_E_UNTRUSTED_cote_second_pc"] == 1
        and revoked["liste_installee"] == {"c": "ok", "x": denied},
        "revocation_liste_rejouee_refusee": replay["pairs"]["x"] == denied
        and replay["reconnexion_du_retire"] != "ok"
        and revoked["route_neuve"]["ancienne_liste_avec_plancher"] == denied,
        "revocation_identite_non_readmise": revoked["nouvelle_invitation"] == denied
        and revoked["ligne_revoquee_conservee"] == 1,
        "revocation_du_second_pc": end["connexion_vers_le_second_pc"] == denied
        and end["connexions_recues_par_le_second_pc"] == 0,
        "noeud_residus_purges": vides(seen["apres_noeud"], zero["noeud"]) and inertes(seen["apres_noeud"], "x")
        and revoked["copies_de_cles"] == 0,
        "service_intact": all([*version["service_avant"], *node["service_avant"], cancelled["autre_noeud_conforme"],
                               revoked["service_apres"], revoked["service_apres_purge"],
                               revoked["liste_retablie"]["service_sur_un_lien_rouvert"]]),
        "journaux_sans_contenu": not any(f["journaux_marqueurs"] for a in seen.values() for f in a.values()),
        "fin_residus_purges": list(end["arret"].values()) == [stop] * 2 and vides(seen["fin"], zero["fin"])
        and inertes(seen["fin"]),
        "temoin_detecte": all(
            {k: f["fichiers"].get(k) for k in planted} == planted
            and [*f["processus"].values(), *f["ports"].values()] == [1, 1] for f in seen["temoin"].values())
        and vides(seen["apres_temoin"], zero["fin"]) and inertes(seen["apres_temoin"]),
    }


def repeter(r):
    """Répétition complète, sans le démontage des dossiers."""
    report, started = {"releves": {}, "durees_s": {}}, time.perf_counter()
    try:
        before = report["releves"]["avant"] = r.audit(outside=True)
        r.names = {label: set(found.pop("noms")) for label, found in before.items()}
        r.adherer()
        for step in (retrait_de_version, retrait_de_noeud, revocation, fin):
            step(r, report)
            report["durees_s"][step.__name__] = round(time.perf_counter() - started, 1)
            started = time.perf_counter()
    finally:
        r.fermer()
    report["controles"] = verifier(report, r.criteria)
    return report


def nouveaux(before, after):
    """Nouveaux noms extérieurs, seulement comptés."""
    added = set(after) - before
    ours = {n for n in added if ATTRIBUABLE.search(n)}
    return {"attribuables": len(ours), "autres": len(added - ours)}


NOMS = "import json;from bench.t094_retrait import exterieur;print(json.dumps(exterieur()))"


def controleur(args):
    import torch
    from scripts.test_lan_cpu import address, local_ip
    frozen, tool = pilote.committed(CRITERES), pilote.committed(Path(__file__).resolve())
    criteria = json.loads(CRITERES.read_text(encoding="utf-8"))
    target, name = address(args.distant.split("@")[1]), "essai-" + secrets.token_hex(4)
    second = Distante(args.distant, args.ssh_cle, args.ssh_hotes, args.python_distant,
                      f"{args.dossier_distant}\\{name}")
    started, outside = time.perf_counter(), {}
    try:
        if second.busy(args.port):
            raise SystemExit("un autre essai Python tourne sur le second PC, attendre sa fin")
        with tempfile.TemporaryDirectory(prefix="t094-", ignore_cleanup_errors=True) as temp:
            r = Repetition(criteria, tool, Locale(Path(temp) / name, local_ip(target)), second, args.port)
            report = repeter(r)
            names = second.run(f'cd {second.folder}\\outil && set PYTHONDONTWRITEBYTECODE=1&& '
                               f'{second.python} -c "{NOMS}"')
            outside["second"] = nouveaux(r.names["second"], json.loads(names))
        outside["principal"] = nouveaux(r.names["principal"], exterieur())
    finally:
        second.remove()
    gone = {"principal": not Path(temp).exists(), "second": not second.present()}
    report["demontage"] = {"dossier_absent": gone, "nouveaux_noms_exterieurs": outside}
    report["controles"]["demontage_complet"] = all(gone.values()) and not any(
        v["attribuables"] for v in outside.values())
    out = {"task": "T-094",
           "scope": "répétition de procédure, deux PC Windows du propriétaire, modèle CPU de développement ; "
                    "ni retrait réel, ni recette MVP, ni matrice de T-051",
           "date": time.strftime("%Y-%m-%d"), "torch": torch.__version__,
           "commit_banc": tool, "commit_criteres": frozen, "versions": r.versions, **report,
           "duree_s": round(time.perf_counter() - started, 1),
           "repetition_reussie": all(report["controles"].values())}
    args.rapport.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(out["controles"], indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    roles = parser.add_subparsers(dest="commande", required=True)
    n = roles.add_parser("noeud", help="lancé par le contrôleur sur chaque machine")
    n.add_argument("role", choices=["noeud", "controle", "releve", "purge", "cles", "temoin"])
    for name in ("nom", "version", "registre", "vu", "cle", "hote", "pair", "liste"):
        n.add_argument(f"--{name}")
    n.add_argument("--usage", choices=pilote.USAGES)
    n.add_argument("--port", type=int)
    c = roles.add_parser("repetition")
    c.add_argument("distant", help="utilisateur@adresse du second PC")
    c.add_argument("--ssh-cle", required=True)
    c.add_argument("--ssh-hotes", required=True, help="known_hosts où la clé du second PC est épinglée")
    c.add_argument("--python-distant", required=True)
    c.add_argument("--dossier-distant", required=True, help="dossier parent réservé à ce banc")
    c.add_argument("--port", type=int, default=49381)
    c.add_argument("--rapport", type=Path, required=True)
    args = parser.parse_args()
    if args.commande == "noeud":
        sys.exit(noeud(args))
    controleur(args)


if __name__ == "__main__":
    main()
