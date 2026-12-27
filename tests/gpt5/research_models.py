"""Shared local models for new GPT5 studies. Frozen two-model phases keep their original inputs."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "qwen": ROOT / "models/hf/Qwen3-14B",
    "glm": ROOT / "models/hf/glm4-9b-chat-hf",
    "llama": ROOT / "models/hf/Llama-3.1-8B",
}
TYPES = {"qwen": "qwen3", "glm": "glm", "llama": "llama"}


def describe(key):
    """Read architecture from the checkpoint. Never map an unknown key to Qwen."""
    folder = MODELS[key]
    cfg = json.loads((folder / "config.json").read_text("utf8"))
    if cfg["model_type"] != TYPES[key] or cfg.get("quantization_config"):
        raise ValueError(f"Wrong model or quantization: {folder}")
    index = json.loads((folder / "model.safetensors.index.json").read_text("utf8"))
    shards = sorted(set(index["weight_map"].values()))
    for name in [*shards, "tokenizer.json", "tokenizer_config.json"]:
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    return dict(key=key, path=str(folder), architecture=cfg["architectures"][0],
                blocks=cfg["num_hidden_layers"], width=cfg["hidden_size"],
                heads=cfg["num_attention_heads"], kv_heads=cfg["num_key_value_heads"],
                dtype=cfg.get("dtype", cfg.get("torch_dtype")), shards=len(shards))


def run_serial(worker, *args):
    """New workers take qwen/glm/llama as argv[1] and resolve the path via MODELS."""
    roster = [describe(key) for key in MODELS]
    for entry in roster:
        print(json.dumps(entry), flush=True)
        subprocess.run([sys.executable, str(worker), entry["key"], *args], check=True, cwd=ROOT)


if __name__ == "__main__":
    print(json.dumps([describe(k) for k in MODELS], indent=2))
