"""Offline structural check only. Does not run a forward pass or allocate model weights."""
import json
import os
from pathlib import Path
import sys
from research_models import ROOT, MODELS, describe

sys.path.insert(0, str(ROOT))
from deploy.storage_policy import check_write

out = check_write(ROOT / "tests/gpt5/result/p4695", 5 << 20)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(out / "hf")
os.environ["TORCH_HOME"] = str(out / "torch")
import torch
from safetensors import safe_open
import transformers
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

def audit():
    roster = [describe(k) for k in MODELS]
    p = MODELS["llama"]
    files = json.loads((out / "meta.json").read_text("utf8"))["files"]
    hashes = json.loads((out / "sha256.json").read_text("utf8"))
    assert set(files) == set(hashes)
    for name, spec in files.items():
        assert (p / name).stat().st_size == spec["size"]
        if "lfs" in spec:
            assert hashes[name] == spec["lfs"]["sha256"]
    cfg = AutoConfig.from_pretrained(p, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    assert (len(tok), tok.bos_token_id, tok.eos_token_id) == (cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id)
    sample = "The color of a banana is"
    ids = tok.encode(sample, add_special_tokens=False)
    assert tok.decode(ids) == sample
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    expected = {k:tuple(v.shape) for k,v in model.state_dict().items()}
    index = json.loads((p / "model.safetensors.index.json").read_text("utf8"))
    loc = index["weight_map"]
    assert set(loc) == set(expected)
    for file in sorted(set(loc.values())):
        with safe_open(p / file, framework="pt", device="cpu") as f:
            assert set(f.keys()) == {key for key,part in loc.items() if part == file}
            for key in f.keys():
                tensor = f.get_slice(key)
                assert tuple(tensor.get_shape()) == expected[key] and tensor.get_dtype() == "BF16", key
    params = sum(x.numel() for x in model.parameters())
    assert params * 2 == index["metadata"]["total_size"]
    report = dict(roster=roster, tensors=len(expected), parameters=params,
                  total_bytes=sum(v["size"] for v in files.values()), vocab=len(tok),
                  tokenization=dict(text=sample, ids=ids), torch=torch.__version__,
                  transformers=transformers.__version__, forward_pass=False)
    print(json.dumps(report, indent=2))
    (out / "audit.json").write_text(json.dumps(report, indent=2), "utf8")

if __name__ == "__main__":
    audit()
