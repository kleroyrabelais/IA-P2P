"""Profil de conversation du M1 pour l'API locale (T-044, CDC §6.3 et §14.2).

Le tokenizer est comparé à l'empreinte du manifeste signé avant tout décodage, et les octets
décodés sont ceux hachés. Le gabarit ChatML est écrit ici : le gabarit Jinja du dépôt n'est
jamais exécuté, seule son empreinte est comparée à celle du gabarit transcrit.
"""
import hashlib
import json
from pathlib import Path

from .errors import ErrorCode, ManifestError, P2PError
from .qwen_m1 import QwenM1Config

FILES = ("tokenizer.json", "tokenizer_config.json")
MAX_FILE = 16 << 20
TEMPLATE_SHA = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def _byte_alphabet():
    """Table ByteLevel : caractère du vocabulaire vers octet."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in plain}
    table.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in plain)})
    return table


def read_verified(folder, expected):
    digest, files = hashlib.sha256(), []
    for name in FILES:
        try:
            with (Path(folder) / name).open("rb") as stream:
                data = stream.read(MAX_FILE + 1)
        except OSError:
            raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, f"{name} illisible") from None
        if len(data) > MAX_FILE:
            raise ManifestError(ErrorCode.E_LIMIT, f"{name} trop volumineux")
        digest.update(name.encode() + data)
        files.append(data)
    if "sha256:" + digest.hexdigest() != expected:
        raise ManifestError(ErrorCode.E_MANIFEST_MISMATCH, "tokenizer distinct du manifeste signé")
    return files


class QwenChat:
    owner = "p2pinfer-local"

    def __init__(self, folder, manifest, max_context=None):
        """``manifest`` doit avoir été vérifié (``qwen_signed.validate``) par l'appelant."""
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise P2PError(ErrorCode.E_UNSUPPORTED, "installer l'extra e2 pour M1") from None
        self.config = QwenM1Config().validate()
        self.model_id = manifest["model_id"]
        self.max_context = self.config.max_context if max_context is None else max_context
        if type(self.max_context) is not int or not 1 <= self.max_context <= self.config.max_context:
            raise P2PError(ErrorCode.E_LIMIT, "contexte M1 hors bornes")
        tokenizer, settings = read_verified(folder, manifest["tokenizer"]["files_sha256"])
        template = json.loads(settings).get("chat_template")
        if not isinstance(template, str) or hashlib.sha256(template.encode()).hexdigest() != TEMPLATE_SHA:
            raise P2PError(ErrorCode.E_UNSUPPORTED, "gabarit de conversation différent du gabarit transcrit")
        self._tokenizer = Tokenizer.from_str(tokenizer.decode("utf-8"))
        # Un marqueur écrit dans un message reste du texte : il ne peut pas ouvrir un faux rôle.
        self._tokenizer.encode_special_tokens = True
        ids = [self._tokenizer.token_to_id(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")]
        if None in ids:
            raise P2PError(ErrorCode.E_UNSUPPORTED, "marqueurs ChatML absents du tokenizer")
        self._start, self._end, _ = ids
        self.stop = frozenset(ids[1:])
        self._added = self._tokenizer.get_added_tokens_decoder()
        self._bytes = _byte_alphabet()

    def _ids(self, text):
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def encode(self, messages):
        if messages[0]["role"] != "system":
            messages = [{"role": "system", "content": DEFAULT_SYSTEM}, *messages]
        newline, prompt = self._ids("\n"), []
        for msg in messages:
            prompt += [self._start, *self._ids(msg["role"] + "\n" + msg["content"]), self._end, *newline]
        return prompt + [self._start, *self._ids("assistant\n")]

    def piece(self, token):
        """Octets d'un token. Marqueur spécial : vide. Identifiant sans texte : octet invalide, rendu U+FFFD."""
        added = self._added.get(token)
        if added is not None:
            return b"" if added.special else added.content.encode()
        text = self._tokenizer.id_to_token(token)
        return b"\xff" if text is None else bytes(self._bytes[c] for c in text)
