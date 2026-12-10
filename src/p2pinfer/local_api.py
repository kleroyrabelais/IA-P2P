"""API de chat locale de développement (§14.2). Démarrage : py -m p2pinfer.local_api."""

import argparse
import codecs
import hmac
import json
import os
import secrets
import time
import uuid
from contextlib import ExitStack, closing
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from .engine import Phase, TorchReferenceEngine
from .errors import ErrorCode, P2PError
from .model import ModelConfig, PartitionSpec, init_state_dict
from .sampling import SamplingParams, sample_option_a, validate_params
from .pipeline_client import PipelineClient, PipelineConfig
from .worker import launch_worker

MODEL_ID = "p2pinfer-dev/tiny-llama-byte-v1"
MAX_BODY = 64 * 1024
SAMPLING = {"temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty",
            "frequency_penalty", "repetition_penalty", "logit_bias", "n", "logprobs", "top_logprobs"}


def fields(obj, supported):
    if not isinstance(obj, dict):
        raise ValueError("objet JSON attendu")
    extra = obj.keys() - supported
    if extra:
        raise P2PError(ErrorCode.E_UNSUPPORTED, f"champ non pris en charge : {min(extra)[:80]}")


def parse_request(body, cfg):
    fields(body, SAMPLING | {"model", "messages", "stream", "max_tokens", "max_completion_tokens"})
    if body.get("model") != MODEL_ID:
        raise P2PError(ErrorCode.E_UNSUPPORTED, "modèle inconnu")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages doit être une liste non vide")
    prompt = bytearray()
    for msg in messages:
        fields(msg, {"role", "content"})
        if msg.get("role") not in ("system", "user", "assistant") or not isinstance(msg.get("content"), str):
            raise P2PError(ErrorCode.E_UNSUPPORTED, "message texte system, user ou assistant attendu")
        prompt.extend((msg["role"] + ": " + msg["content"] + "\n").encode())
    prompt.extend(b"assistant: ")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("deux limites de génération fournies")
    count = body.get("max_completion_tokens", body.get("max_tokens", 16))
    if type(count) is not int or count < 1:
        raise ValueError("limite de génération invalide")
    if len(prompt) + count - 1 > cfg.max_context:
        raise P2PError(ErrorCode.E_LIMIT, "contexte dépassé")
    stream = body.get("stream", False)
    if type(stream) is not bool:
        raise ValueError("stream doit être booléen")
    values = {k: body[k] for k in SAMPLING & body.keys()}
    if "logit_bias" in values:
        bias = values["logit_bias"]
        if not isinstance(bias, dict):
            raise ValueError("logit_bias doit être un objet")
        for key in bias:
            if not key.isascii() or not key.isdecimal() or len(key) > 3 or str(int(key)) != key or int(key) >= cfg.vocab_size:
                raise ValueError("identifiant hors vocabulaire dans logit_bias")
        values["logit_bias"] = {int(k): v for k, v in bias.items()}
    values.setdefault("seed", secrets.randbits(64))
    params = SamplingParams(**values)
    validate_params(params, "A")
    return list(prompt), count, params, stream


def generate(engine, sid, prompt, count, params):
    # Le flux PRF est stable pour une même graine dans cette API mono-session.
    history = list(prompt)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    engine.kv_reserve(sid, len(prompt) + count - 1)
    try:
        for index in range(count):
            tokens = [history[-1]] if index else prompt
            position = len(history) - len(tokens)
            result = engine.forward(sid, {"token_ids": torch.tensor(tokens)}, position,
                                    Phase.DECODE if index else Phase.PREFILL)
            token = sample_option_a(result["logits"][-1], params, bytes(16), index, history)
            history.append(token)
            yield decoder.decode(bytes([token]), final=index == count - 1)
    finally:
        engine.kv_release(sid)


class Handler(BaseHTTPRequestHandler):
    timeout = 15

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
        self.send_json(status, {"error": {"code": code, "message": message,
                                         "type": "server_error" if status >= 500 else "invalid_request_error"}})

    def do_GET(self):
        if not self.authorized():
            return
        if self.path != "/v1/models":
            self.error(404, "E_UNSUPPORTED", "Route inconnue")
            return
        self.send_json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model",
                                                         "created": 0, "owned_by": "p2pinfer-dev"}]})

    def event(self, obj):
        self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
        self.wfile.flush()

    def do_POST(self):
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
            body = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
            prompt, count, params, stream = parse_request(body, self.server.config)
            sid = uuid.uuid4().hex
            base = {"id": "chatcmpl-" + sid, "model": MODEL_ID, "created": int(time.time())}
            with closing(self.server.generate(sid, prompt, count, params)) as pieces:
                if stream:
                    first = next(pieces)  # admission et premier calcul avant de valider HTTP 200
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    streaming = True

                    def chunk(delta, reason=None):
                        self.event({**base, "object": "chat.completion.chunk", "choices": [
                            {"index": 0, "delta": delta, "finish_reason": reason}]})

                    chunk({"role": "assistant", "content": first})
                    for piece in pieces:
                        chunk({"content": piece})
                    chunk({}, "length")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    content = "".join(pieces)
                    self.send_json(200, {**base, "object": "chat.completion", "choices": [{
                        "index": 0, "message": {"role": "assistant", "content": content},
                        "finish_reason": "length"}], "usage": {"prompt_tokens": len(prompt),
                        "completion_tokens": count, "total_tokens": len(prompt) + count}})
        except (ConnectionError, TimeoutError):
            return
        except P2PError as exc:
            if streaming:
                self.event({"error": {"code": exc.code.value, "message": "Génération interrompue"}})
            else:
                status = 503 if exc.code in (ErrorCode.E_PEER_LOST, ErrorCode.E_NO_CAPACITY) else 400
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

    def generate(self, sid, prompt, count, params):
        if self.pipeline is None:
            yield from generate(self.engine, sid, prompt, count, params)
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        # Le serveur traite une requête à la fois sur un lien neuf. La graine
        # détermine le flux PRF, y compris pour deux appels JSON et SSE identiques.
        sampling_sid = b"localapi" + params.seed.to_bytes(8, "little")
        with PipelineClient(self.pipeline) as client:
            with closing(client.iter_tokens(prompt, count, params, session_id=sampling_sid)) as tokens:
                for index, token in enumerate(tokens):
                    yield decoder.decode(bytes([token]), final=index == count - 1)

    def __init__(self, address):
        self.resources = ExitStack()
        self.pipeline = None
        super().__init__(address, Handler)


def create_server(key, port=8000, *, pipeline=False):
    if not key or not key.isascii() or any(not 33 <= ord(c) <= 126 for c in key):
        raise ValueError("P2PINFER_API_KEY doit contenir une clé ASCII non vide, sans espaces")
    cfg = ModelConfig()
    server = ChatServer(("127.0.0.1", port))
    try:
        server.authorization = ("Bearer " + key).encode("ascii")
        server.config = cfg
        if pipeline:
            cut = cfg.n_layers // 2
            tail = launch_worker(42, cut, cfg.n_layers, n_layers=cfg.n_layers)
            server.resources.callback(tail.stop)
            first = launch_worker(42, 0, cut, n_layers=cfg.n_layers, next_hop=(tail.host, tail.port))
            server.resources.callback(first.stop)
            server.pipeline = PipelineConfig.for_local_model(cfg, 42, first.port)
        else:
            server.engine = TorchReferenceEngine()
            server.engine.load_partition(cfg, PartitionSpec(0, cfg.n_layers, True, True), init_state_dict(cfg, 42))
    except BaseException:
        server.server_close()
        raise
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--pipeline", action="store_true", help="répartir le modèle sur deux workers loopback")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        with create_server(os.environ.get("P2PINFER_API_KEY"), args.port, pipeline=args.pipeline) as server:
            server.serve_forever()
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
