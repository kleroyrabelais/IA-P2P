"""E2, Qwen2.5-7B-Instruct local en BF16 (CDC §9.7 et §17.2).

Installer le dépôt avec l'extra e2 et PyTorch CUDA, puis lancer
`py bench/e2_cuda_qwen.py DOSSIER --cut 14`. Le dossier contient les quatre
shards HF et la configuration identifiée dans le résultat publié.
Chaque processus charge uniquement les paramètres de sa plage. Les deux
étages échangent des trames du dépôt sur un pipe local. Le prompt et les huit
entrées Decode sont synthétiques, fixés par la graine 42 (teacher forcing).
Le test compare chaque octet des logits après la tête, à toutes les positions.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers.models.qwen2.modeling_qwen2 import Qwen2Config, Qwen2ForCausalLM, Qwen2RotaryEmbedding

from p2pinfer.protocol import (DType, Frame, MessageType, Phase, decode_frame, encode_frame,
                               tensor_from_array, tensor_to_torch)

CONFIG_SHA = "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c"
STEPS = (16,) + (1,) * 8


def load_stage(folder, start, end):
    with (folder / "config.json").open("rb") as f:
        raw = f.read(65537)
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
        raise ValueError("configuration hors profil E2 Qwen2.5-7B-Instruct")
    cfg = Qwen2Config(**{**json.loads(raw), "num_hidden_layers": end - start})
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
    if start:
        model.model.embed_tokens = torch.nn.Identity()
    if end < 28:
        model.model.norm = torch.nn.Identity()
        model.lm_head = torch.nn.Identity()
    model.model.rotary_emb = Qwen2RotaryEmbedding(cfg, device="cuda")
    with ExitStack() as stack:
        sources = {}
        for file in shards(folder):
            shard = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
            for name in shard.keys():
                if name in sources:
                    raise ValueError("poids dupliqué")
                sources[name] = shard
        state = {}
        for local, param in model.named_parameters():
            parts = local.split(".")
            if parts[:2] == ["model", "layers"]:
                parts[2] = str(start + int(parts[2]))
            name = ".".join(parts)
            source = sources[name]
            view = source.get_slice(name)
            if view.get_shape() != list(param.shape) or view.get_dtype() != "BF16":
                raise ValueError("poids incompatible : " + name)
            state[local] = source.get_tensor(name).to("cuda")
        model.load_state_dict(state, assign=True)
    return model.eval()


def shards(folder):
    return [folder / f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]


@torch.inference_mode()
def stage(folder, start, end, link, temp):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_stage(folder, start, end)
    pos, cache = 0, None
    ids = torch.randint(0, 152064, (1, sum(STEPS)), generator=torch.Generator().manual_seed(42))
    for step, length in enumerate(STEPS):
        phase = Phase.DECODE if step else Phase.PREFILL
        if start:
            frame = decode_frame(link.recv_bytes(2**20), allowed_dtypes={DType.BF16})
            if (frame.message_type != MessageType.ACTIVATION or frame.index != pos
                    or frame.sequence_id != step or frame.phase != phase or len(frame.tensors) != 1
                    or frame.tensors[0].name_id != 1 or frame.tensors[0].dims != (1, length, 3584)):
                raise ValueError("frontière invalide")
            inputs = {"inputs_embeds": tensor_to_torch(frame.tensors[0]).cuda()}
        else:
            inputs = {"input_ids": ids[:, pos:pos + length].cuda()}
        output = model.model(**inputs, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        if end < 28:
            tensor = tensor_from_array(1, output.last_hidden_state)
            link.send_bytes(encode_frame(Frame(MessageType.ACTIVATION, sequence_id=step,
                                               index=pos, phase=phase, tensors=(tensor,))))
        else:
            logits = model.lm_head(output.last_hidden_state)
            if not torch.isfinite(logits).all():
                raise ValueError("logits non finis")
            bits = logits.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            ref = temp / f"{step}.bf16"
            if start == 0:
                ref.write_bytes(bits)
            elif bits != ref.read_bytes():
                raise ValueError(f"écart binaire au pas {step}")
        pos += length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cut", type=int, default=14, choices=range(1, 28))
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("CUDA BF16 requis")
    hashes = {}
    for file in shards(args.folder):
        with file.open("rb") as f:
            hashes[file.name] = hashlib.file_digest(f, "sha256").hexdigest()
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        for ranges in [[(0, 28)], [(0, args.cut), (args.cut, 28)]]:
            reader, writer = ctx.Pipe(duplex=False)
            workers = []
            try:
                for start, end in ranges:
                    link = reader if start else writer
                    worker = ctx.Process(target=stage, args=(args.folder, start, end, link, temp))
                    worker.start()
                    workers.append(worker)
                reader.close()
                writer.close()
                deadline = time.monotonic() + 600
                while any(p.is_alive() for p in workers):
                    if any(p.exitcode not in (0, None) for p in workers) or time.monotonic() >= deadline:
                        raise RuntimeError("étage CUDA arrêté ou délai dépassé")
                    time.sleep(0.1)
                if any(p.exitcode != 0 for p in workers):
                    raise RuntimeError("échec de la comparaison E2")
            finally:
                reader.close()
                writer.close()
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                    worker.join()
    print(json.dumps({"model": "Qwen2.5-7B-Instruct", "config_sha256": CONFIG_SHA, "shards_sha256": hashes,
                      "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                      "cuda": torch.version.cuda, "transformers": transformers.__version__, "dtype": "BF16",
                      "cut": args.cut, "prefill_tokens": STEPS[0], "decode_steps": len(STEPS)-1,
                      "logits_compared": sum(STEPS)*152064, "bit_exact": True}, indent=2))


if __name__ == "__main__":
    main()
