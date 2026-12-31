#!/usr/bin/env python3
"""h3-text-encoder.py COMFY_ORG_FILE NEW_FILE: MiniMax-H3's text model with the weights of an uncensored Qwen3-VL-32B-Instruct.

MiniMax-H3 reads prompts with the first 50 layers of an unmodified Qwen3-VL-32B-Instruct.  The uncensored one (Apache-2.0) differs from that in nine matrices only,
the attention outputs of layers 31 to 39.  They are fetched by themselves, 0.8 GB instead of 66, checked, and put as they are (bf16) in the place of the quantized
ones in Comfy-Org's file; everything else is copied unchanged.
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import urllib.request

SOURCE = "https://huggingface.co/llmfan46/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic/resolve/c44b949b30d111666a5ed9851c5cd633ed39b070/"
SHAPE = [5120, 8192]
SHA256 = {
    31: "867cb8cef082b1d974060531810e81db1e76bc20eabe1d61c88491a9465fc2e9",
    32: "c463356ace9f3e6f6a771aa8d1a52913bcbf9fcae9ec513876645f4f4e497ef6",
    33: "c4888cf4fcaaa187e847d5af5cac3dac25bec1e29fe9f25def2a0cf785a77939",
    34: "68a48bbf3fdbdb3b4fa90118d82ade3dfbd2edfbc3a60f1fa6cf5609952e891e",
    35: "0cf6ce7c033542593a35788499d8b10816814cdafd314814e2f31ee3075e1bbe",
    36: "88c68bf624be65008df4727c02370f410a3a66b1ecffa68b894eabaafcfdf88f",
    37: "e7e2a054c8ca62abd53c9172129f97ad720cb267b8b50bf4ab1a91b44f7caa44",
    38: "3c9b8832e3ed351846fe12dc62a60414fdb60232419f857adabf12ce20a0bc49",
    39: "1d35e8cd575741eea6c4a75497fba679026eb56d7a286167c7252316b2e38362",
}


def fetch(name, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
    with urllib.request.urlopen(urllib.request.Request(SOURCE + name, headers=headers), timeout=300) as answer:
        return answer.read()


def uncensored():
    """Layer -> the bytes of its matrix."""
    files, headers, found = json.loads(fetch("model.safetensors.index.json"))["weight_map"], {}, {}
    for layer, digest in SHA256.items():
        name = f"model.language_model.layers.{layer}.self_attn.o_proj.weight"
        file = files[name]
        if file not in headers:
            size = struct.unpack("<Q", fetch(file, 0, 8))[0]
            headers[file] = 8 + size, json.loads(fetch(file, 8, 8 + size))
        base, header = headers[file]
        data = fetch(file, *(base + at for at in header[name]["data_offsets"]))
        if hashlib.sha256(data).hexdigest() != digest:
            sys.exit(f"{name} is not what was expected")
        found[layer] = data
        print(f"layer {layer}: fetched", flush=True)
    return found


def main(old, new):
    if os.path.exists(new):
        sys.exit(f"{new} is already there")
    replaced = {f"model.layers.{layer}.self_attn.o_proj.": data for layer, data in uncensored().items()}
    with open(old, "rb") as source:
        size = struct.unpack("<Q", source.read(8))[0]
        entries = json.loads(source.read(size))
        entries.pop("__metadata__", None)
        parts, header, at = [], {"__metadata__": {"source": f"Comfy-Org/MiniMax-H3 {os.path.basename(old)}, o_proj of layers 31 to 39 from {SOURCE}"}}, 0
        for name, entry in sorted(entries.items(), key=lambda item: item[1]["data_offsets"]):
            start, end = entry["data_offsets"]
            data = None
            if prefix := next((prefix for prefix in replaced if name.startswith(prefix)), None):
                if name != prefix + "weight":
                    continue  # the scales and settings of the quantized matrix
                data = replaced.pop(prefix)
                entry = {"dtype": "BF16", "shape": SHAPE}
            length = end - start if data is None else len(data)
            header[name] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [at, at + length]}
            parts.append((8 + size + start, length, data))
            at += length
        if replaced:
            sys.exit(f"{old} has no {', '.join(replaced)}")
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)
        with open(new + ".part", "xb") as target:
            target.write(struct.pack("<Q", len(text)) + text)
            for start, length, data in parts:
                if data is not None:
                    target.write(data)
                    continue
                source.seek(start)
                while length:
                    piece = source.read(min(length, 2**24))
                    if not piece:
                        sys.exit(f"{old} ends too early")
                    target.write(piece)
                    length -= len(piece)
            target.flush()
            os.fsync(target.fileno())
    shutil.copymode(old, new + ".part")
    os.rename(new + ".part", new)
    print(f"{new}: {os.path.getsize(new)} bytes")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
