"""API de chat locale (§14.2) : modèle de développement ou M1 signé, sur un ou deux étages.

Démarrage : py -m p2pinfer.local_api. Voir client/api-locale.md.
"""

import argparse
import codecs
import hmac
import json
import os
import secrets
import select
import socket
import sys
import time
import uuid
from contextlib import ExitStack, closing
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from .diagnostics import Metrics
from .engine import Phase, TorchReferenceEngine
from .errors import ErrorCode, P2PError
from .lan import AgentServer, Route, forward_agent
from .model import ModelConfig, PartitionSpec, init_state_dict
from .sampling import SamplingParams, sample_option_a, validate_params
from .pipeline_client import PipelineClient, PipelineConfig
from .worker import LOOPBACK, launch_worker

MODEL_ID = "p2pinfer-dev/tiny-llama-byte-v1"
MAX_BODY = 64 * 1024
SAMPLING = {"temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty",
            "frequency_penalty", "repetition_penalty", "logit_bias", "n", "logprobs", "top_logprobs"}
# Refus dus à la chaîne et non à la requête : le client peut réessayer la même demande plus tard.
CHAIN_ERRORS = {ErrorCode.E_PEER_LOST, ErrorCode.E_NO_CAPACITY, ErrorCode.E_BACKPRESSURE,
                ErrorCode.E_UNTRUSTED, ErrorCode.E_MANIFEST_MISMATCH, ErrorCode.E_NUMERIC_CLASS,
                ErrorCode.E_VERSION}


class DevChat:
    """Modèle de développement : un octet UTF-8 par token, aucun token d'arrêt."""

    model_id, owner, stop = MODEL_ID, "p2pinfer-dev", frozenset()

    def __init__(self):
        self.config = ModelConfig()
        self.max_context = self.config.max_context

    def encode(self, messages):
        text = "".join(m["role"] + ": " + m["content"] + "\n" for m in messages)
        return list((text + "assistant: ").encode())

    def piece(self, token):
        return bytes([token])


@dataclass(frozen=True)
class M1Source:
    """Fichiers du M1 signé. Les clés de confiance sont choisies par l'utilisateur."""

    partitions: Path
    trusted_keys: Path
    tokenizer: Path
    manifest: Path | None = None
    context: int = 4096


@dataclass(frozen=True)
class RemoteStage:
    """Dernier étage servi par l'agent d'un pair, joint par une route authentifiée (ADR-0017)."""

    route: Route
    host: str
    port: int


def fields(obj, supported):
    if not isinstance(obj, dict):
        raise ValueError("objet JSON attendu")
    extra = obj.keys() - supported
    if extra:
        raise P2PError(ErrorCode.E_UNSUPPORTED, f"champ non pris en charge : {min(extra)[:80]}")


def parse_request(body, chat):
    fields(body, SAMPLING | {"model", "messages", "stream", "max_tokens", "max_completion_tokens"})
    if body.get("model") != chat.model_id:
        raise P2PError(ErrorCode.E_UNSUPPORTED, "modèle inconnu")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages doit être une liste non vide")
    for msg in messages:
        fields(msg, {"role", "content"})
        if msg.get("role") not in ("system", "user", "assistant") or not isinstance(msg.get("content"), str):
            raise P2PError(ErrorCode.E_UNSUPPORTED, "message texte system, user ou assistant attendu")
        msg["content"].encode()  # une demi-paire UTF-16 isolée n'est pas du texte : ValueError
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("deux limites de génération fournies")
    count = body.get("max_completion_tokens", body.get("max_tokens", 16))
    if type(count) is not int or count < 1:
        raise ValueError("limite de génération invalide")
    prompt = chat.encode(messages)
    if len(prompt) + count - 1 > chat.max_context:
        raise P2PError(ErrorCode.E_LIMIT, "contexte dépassé")
    stream = body.get("stream", False)
    if type(stream) is not bool:
        raise ValueError("stream doit être booléen")
    values = {k: body[k] for k in SAMPLING & body.keys()}
    if "logit_bias" in values:
        bias = values["logit_bias"]
        if not isinstance(bias, dict):
            raise ValueError("logit_bias doit être un objet")
        vocab = chat.config.vocab_size
        for key in bias:
            if (not key.isascii() or not key.isdecimal() or len(key) > len(str(vocab))
                    or str(int(key)) != key or int(key) >= vocab):
                raise ValueError("identifiant hors vocabulaire dans logit_bias")
        values["logit_bias"] = {int(k): v for k, v in bias.items()}
    values.setdefault("seed", secrets.randbits(64))
    params = SamplingParams(**values)
    validate_params(params, "A")
    return prompt, count, params, stream


def engine_tokens(engine, sid, prompt, count, params):
    # Le flux PRF est stable pour une même graine dans cette API mono-session.
    history = list(prompt)
    engine.kv_reserve(sid, len(prompt) + count - 1)
    try:
        for index in range(count):
            tokens = [history[-1]] if index else prompt
            position = len(history) - len(tokens)
            result = engine.forward(sid, {"token_ids": torch.tensor(tokens)}, position,
                                    Phase.DECODE if index else Phase.PREFILL)
            token = sample_option_a(result["logits"][-1], params, bytes(16), index, history)
            history.append(token)
            yield token
    finally:
        engine.kv_release(sid)


def pieces(tokens, chat, count):
    """Texte et motif de fin de chaque token. Un token d'arrêt termine sans être affiché."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    for index, token in enumerate(tokens, 1):
        if token in chat.stop:
            yield decoder.decode(b"", final=True), "stop"
            return
        last = index == count
        yield decoder.decode(chat.piece(token), final=last), "length" if last else None


def discard(connection, limit=1 << 20, seconds=1.0):
    """Termine l'envoi puis écarte un corps non lu, en taille et en durée bornées.

    Fermer un socket qui a encore des octets à lire envoie une réinitialisation TCP : le client
    peut alors perdre la réponse déjà envoyée, par exemple un 401.
    """
    deadline = time.monotonic() + seconds
    try:
        connection.shutdown(socket.SHUT_WR)
        while limit > 0 and (left := deadline - time.monotonic()) > 0:
            connection.settimeout(left)
            data = connection.recv(min(limit, 65536))
            if not data:
                return
            limit -= len(data)
    except OSError:
        pass  # client parti ou trop lent : la fermeture suit


class Handler(BaseHTTPRequestHandler):
    timeout = 15
    unread = False  # corps annoncé mais pas encore lu

    def finish(self):
        super().finish()
        if self.unread:
            discard(self.connection)

    def log_message(self, *args):
        pass  # Une URL, un paramètre ou une erreur HTTP peut contenir du texte privé.

    def send_json(self, status, value):
        raw = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def authorized(self):
        actual = self.headers.get("Authorization", "").encode("latin-1")
        if hmac.compare_digest(actual, self.server.authorization):
            return True
        self.error(401, "E_UNTRUSTED", "Clé locale requise")
        return False

    def error(self, status, code, message):
        self.server.metrics.outcome("unauthorized" if status == 401 else code)
        self.send_json(status, {"error": {"code": code, "message": message,
                                         "type": "server_error" if status >= 500 else "invalid_request_error"}})

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == "/p2pinfer/diagnostics":
            self.send_json(200, self.server.diagnostics())
            return
        if self.path != "/v1/models":
            self.error(404, "E_UNSUPPORTED", "Route inconnue")
            return
        self.send_json(200, {"object": "list", "data": [{"id": self.server.chat.model_id, "object": "model",
                                                         "created": 0, "owned_by": self.server.chat.owner}]})

    def event(self, obj):
        self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
        self.wfile.flush()

    def check_consumer(self):
        """Détecte la fermeture par le lecteur, même quand rien ne lui est encore écrit."""
        for _ in range(16):  # octets en trop après le corps : écartés, la fermeture est derrière
            if not select.select([self.connection], [], [], 0)[0]:
                return
            if not self.connection.recv(4096):
                raise ConnectionAbortedError("lecteur parti")

    def do_POST(self):
        self.unread = True
        if not self.authorized():
            return
        if self.path != "/v1/chat/completions":
            self.error(404, "E_UNSUPPORTED", "Route inconnue")
            return
        if self.headers.get_content_type() != "application/json":
            self.error(415, "E_UNSUPPORTED", "application/json requis")
            return
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") or len(lengths) != 1
                or not lengths[0].isascii() or not lengths[0].isdecimal() or len(lengths[0]) > 9):
            self.error(400, "E_MALFORMED", "Content-Length invalide")
            return
        size = int(lengths[0])
        if size > MAX_BODY:
            self.error(413, "E_LIMIT", "Corps trop grand")
            return
        streaming = False
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("corps incomplet")
            self.unread = False
            body = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
            prompt, count, params, stream = parse_request(body, self.server.chat)
            sid = uuid.uuid4().hex
            base = {"id": "chatcmpl-" + sid, "model": self.server.chat.model_id, "created": int(time.time())}
            with closing(self.server.tokens(sid, prompt, count, params)) as tokens:
                output = pieces(self.server.metrics.timed(tokens), self.server.chat, count)
                if stream:
                    first, finish = next(output)  # admission et premier calcul avant de valider HTTP 200
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    streaming = True

                    def chunk(delta, reason=None):
                        self.event({**base, "object": "chat.completion.chunk", "choices": [
                            {"index": 0, "delta": delta, "finish_reason": reason}]})

                    chunk({"role": "assistant", "content": first})
                    produced = 1
                    for piece, finish in output:
                        self.check_consumer()
                        chunk({"content": piece})
                        produced += 1
                    chunk({}, finish)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    content = []
                    for piece, finish in output:
                        self.check_consumer()
                        content.append(piece)
                    produced = len(content)
                    self.send_json(200, {**base, "object": "chat.completion", "choices": [{
                        "index": 0, "message": {"role": "assistant", "content": "".join(content)},
                        "finish_reason": finish}], "usage": {"prompt_tokens": len(prompt),
                        "completion_tokens": len(content), "total_tokens": len(prompt) + len(content)}})
            self.server.metrics.outcome("ok")
            self.server.metrics.observe("prompt_tokens", len(prompt))
            self.server.metrics.observe("completion_tokens", produced)
        except (ConnectionError, TimeoutError):
            self.server.metrics.outcome("client_gone")
        except P2PError as exc:
            if streaming:
                self.server.metrics.outcome(exc.code.value)
                self.event({"error": {"code": exc.code.value, "message": "Génération interrompue"}})
            else:
                status = 503 if exc.code in CHAIN_ERRORS else 400
                if exc.code == ErrorCode.E_INTERNAL:
                    status = 500
                self.error(status, exc.code.value, str(exc))
        except (ValueError, RecursionError, OverflowError):
            self.error(400, "E_MALFORMED", "Corps JSON ou paramètre invalide")


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("champ JSON dupliqué")
        result[key] = value
    return result


class ChatServer(HTTPServer):
    def server_close(self):
        try:
            self.resources.close()
        finally:
            super().server_close()

    def handle_error(self, request, client_address):
        """Le défaut de la bibliothèque écrit l'adresse, la trace et le message, donc parfois du contenu."""
        exc = sys.exc_info()[1]
        if not isinstance(exc, (ConnectionError, TimeoutError)):
            self.metrics.outcome("E_INTERNAL")
            print(f"Erreur interne de l'API locale : {type(exc).__name__}", file=sys.stderr)

    def diagnostics(self):
        """Export du §15.4. Le serveur traite une requête à la fois : aucun KV n'est attendu ici."""
        gauges = {"start_ms": self.start_ms}
        deadline = time.monotonic() + 1.0
        while True:
            states = []
            if self.pipeline is None:  # moteur dans ce processus, sans étage
                states.append(self.engine.telemetry_report())
            for worker in self.workers:
                try:
                    states.append(worker.kv_state())
                except P2PError:
                    pass  # étage arrêté : compté par l'écart entre étages attendus et joignables
            if not any(s["sessions"] for s in states) or time.monotonic() > deadline:
                break
            time.sleep(0.02)  # la libération suit l'annulation de quelques millisecondes
        if self.workers:
            gauges.update(stages_expected=len(self.workers), stages_reachable=len(states))
        if states:
            gauges.update(kv_sessions=sum(s["sessions"] for s in states),
                          kv_reserved_bytes=sum(s["kv_reserved_bytes"] for s in states))
        return self.metrics.export(gauges)

    def tokens(self, sid, prompt, count, params):
        if self.pipeline is None:
            yield from engine_tokens(self.engine, sid, prompt, count, params)
            return
        if self.remote is not None:
            try:
                self.remote.route.check(True)  # pair révoqué : refus explicite avant tout calcul
            except P2PError:
                self.metrics.connection("direct", "local_refused")  # connect_agent ne sera pas appelé
                raise
        # Le serveur traite une requête à la fois sur un lien neuf. La graine
        # détermine le flux PRF, y compris pour deux appels JSON et SSE identiques.
        sampling_sid = b"localapi" + params.seed.to_bytes(8, "little")
        with PipelineClient(self.pipeline) as client:
            with closing(client.iter_tokens(prompt, count, params, session_id=sampling_sid)) as tokens:
                yield from tokens

    def __init__(self, address):
        self.resources = ExitStack()
        self.pipeline = self.remote = None
        self.metrics = Metrics()
        self.start_ms = 0.0
        self.workers = []  # étages locaux, du premier au dernier
        super().__init__(address, Handler)


def load_m1(source):
    """Vérifie manifeste, partitions annoncées et tokenizer avant de lancer un worker."""
    from .manifest import MAX_MANIFEST_BYTES, load_manifest
    from .qwen_chat import QwenChat
    from .qwen_m1 import numerical_class
    from .qwen_signed import validate
    from .worker import _load_trusted_keys
    path = Path(source.manifest or Path(source.partitions) / "manifest.json")
    with path.open("rb") as stream:
        manifest = load_manifest(stream.read(MAX_MANIFEST_BYTES + 1))
    fingerprint, _ = validate(manifest, _load_trusted_keys(Path(source.trusted_keys)), 0, 28)
    chat = QwenChat(source.tokenizer, manifest, source.context)
    # Deux baux : la requête suivante peut arriver pendant l'effacement du KV précédent.
    extra = ("--qwen-partitions", str(Path(source.partitions).resolve()), "--manifest", str(path.resolve()),
             "--trusted-keys", str(Path(source.trusted_keys).resolve()),
             "--plan-context", str(chat.max_context), "--plan-concurrency", "2")
    return chat, fingerprint, numerical_class(), extra


def start_pipeline(server, m1, cut, remote):
    """Lance les étages locaux. Avec ``remote``, le dernier étage appartient au pair."""
    chat, stack = server.chat, server.resources
    layers = chat.config.n_layers
    if type(cut) is not int or not 0 < cut < layers:
        raise ValueError("la coupure doit laisser au moins une couche à chaque étage")
    launch = {"n_layers": layers} if m1 is None else {"extra_args": m1[3], "timeout_s": 600}

    def stage(start, end, next_hop=None):
        worker = launch_worker(42 if m1 is None else 0, start, end, next_hop=next_hop, **launch)
        stack.callback(worker.stop)
        server.workers.insert(0, worker)
        return worker

    timeout = 30.0 if m1 is None else 120.0
    link = {"timeout_s": timeout}
    if remote is None:
        tail = stage(cut, layers)
        hop = (tail.host, tail.port)
    else:
        remote.route.check(True)
        agent = AgentServer(socket.create_server((LOOPBACK, 0)),
                            lambda sock: forward_agent(sock, remote.route, remote.host, remote.port, timeout,
                                                       server.metrics.connection))
        stack.callback(agent.close)
        server.remote, server.agent, hop = remote, agent, agent.address
        link["privacy"] = remote.route.profile
    first = stage(0, cut, hop)
    if m1 is None:
        server.pipeline = PipelineConfig.for_local_model(chat.config, 42, first.port, **link)
    else:
        server.pipeline = PipelineConfig(chat.config, m1[1], m1[2], first.port, **link)


def create_server(key, port=8000, *, pipeline=False, m1=None, cut=None, remote=None):
    """``m1`` : ``M1Source`` ; ``remote`` : ``RemoteStage``. Les deux imposent le pipeline."""
    if not key or not key.isascii() or any(not 33 <= ord(c) <= 126 for c in key):
        raise ValueError("P2PINFER_API_KEY doit contenir une clé ASCII non vide, sans espaces")
    started = time.perf_counter()
    loaded = None if m1 is None else load_m1(m1)
    server = ChatServer((LOOPBACK, port))
    try:
        server.authorization = ("Bearer " + key).encode("ascii")
        server.chat = DevChat() if loaded is None else loaded[0]
        cfg = server.chat.config
        if pipeline or loaded is not None or remote is not None:
            start_pipeline(server, loaded, cfg.n_layers // 2 if cut is None else cut, remote)
        else:
            server.engine = TorchReferenceEngine()
            server.engine.load_partition(cfg, PartitionSpec(0, cfg.n_layers, True, True), init_state_dict(cfg, 42))
        server.start_ms = 1000 * (time.perf_counter() - started)
    except BaseException:
        server.server_close()
        raise
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--pipeline", action="store_true", help="répartir le modèle sur deux workers loopback")
    parser.add_argument("--m1-partitions", type=Path, help="partitions Qwen signées, deux workers CUDA loopback")
    parser.add_argument("--trusted-keys", type=Path, help="JSON {key_id: clé publique Ed25519 hex}, requis avec M1")
    parser.add_argument("--tokenizer", type=Path, help="dossier du tokenizer M1, requis avec M1")
    parser.add_argument("--cut", type=int, help="première couche du second étage")
    args = parser.parse_args()
    m1 = None
    if args.m1_partitions is not None:
        if args.trusted_keys is None or args.tokenizer is None:
            parser.error("--m1-partitions exige --trusted-keys et --tokenizer")
        m1 = M1Source(args.m1_partitions, args.trusted_keys, args.tokenizer)
    elif args.trusted_keys is not None or args.tokenizer is not None:
        parser.error("--trusted-keys et --tokenizer exigent --m1-partitions")
    if args.cut is not None and m1 is None and not args.pipeline:
        parser.error("--cut exige --pipeline ou --m1-partitions")
    torch.set_num_threads(1)
    try:
        with create_server(os.environ.get("P2PINFER_API_KEY"), args.port, pipeline=args.pipeline,
                           m1=m1, cut=args.cut) as server:
            server.serve_forever()
    except (ValueError, OSError, P2PError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
