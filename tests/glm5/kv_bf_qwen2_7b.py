"""BF16 layer-streaming Qwen2-7B reference engine (D8 third-model entry).
Derived from kv_bf_qwen14.Engine; differences: Qwen2 classes (no
q_norm/k_norm), 28 layers, 28/4 GQA, inter 18944, UNTIED head (config
tie_word_embeddings=false), HEAD_DIM = hidden//heads = 128.
Same interface subset: t, tok, decoder, block(i), rope, qkv, attention,
mlp_hidden, logits, layers, heads, groups, width, inter, close().
"""

from contextlib import contextmanager
import gc
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / 'models/hf/qwen2-7b'
RESIDENT = int(6.0 * 2**30)


def f32(x):
    return x.detach().cpu().float().numpy().copy()


class Engine:
    """Load each streamed shard tensor once per block, using the original files."""

    def __init__(self):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.qwen2.modeling_qwen2 import (Qwen2ForCausalLM,
                                                              Qwen2RotaryEmbedding,
                                                              apply_rotary_pos_emb)

        self.t = torch
        self.rotate = apply_rotary_pos_emb
        self.sdpa = sdpa_attention_forward
        self.folder = FOLDER
        cfg = AutoConfig.from_pretrained(self.folder, local_files_only=True)
        assert type(cfg).__name__ == 'Qwen2Config' and not cfg.tie_word_embeddings
        with torch.device('meta'):
            self.model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation='sdpa').eval()
        assert type(self.model).__name__ == 'Qwen2ForCausalLM'
        self.tok = AutoTokenizer.from_pretrained(self.folder, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.generation_config = GenerationConfig.from_pretrained(self.folder, local_files_only=True)
        self.index = json_index(self.folder)
        self.open_tensor_file = safe_open
        self.decoder = self.model.model
        self.rope = Qwen2RotaryEmbedding(config=cfg, device='cpu').cuda()
        self.decoder.rotary_emb = self.rope
        self.layers = list(self.decoder.layers)
        self.heads = cfg.num_attention_heads
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.width = cfg.hidden_size
        self.inter = cfg.intermediate_size
        self.head_dim = self.width // self.heads
        self.bytes = 0
        for name in ('model.embed_tokens', 'model.norm', 'lm_head'):
            mod = self.model.get_submodule(name)
            src = self.weight(name + '.weight')
            mod.load_state_dict({'weight': src}, assign=True, strict=True)
            self.bytes += src.numel() * 2
        assert self.model.lm_head.weight.data_ptr() != self.decoder.embed_tokens.weight.data_ptr(), 'expected untied head'
        self.keep = set()
        for i in range(len(self.layers)):
            cost = sum(p.numel() * 2 for p in self.layers[i].parameters())
            if self.bytes + cost > RESIDENT:
                break
            self.load(i)
            self.keep.add(i)
            self.bytes += cost

    def weight(self, n):
        with self.open_tensor_file(self.folder / self.index[n], framework='pt', device='cpu') as tensors:
            x = tensors.get_tensor(n)
            assert x.dtype == self.t.bfloat16
            return x.to('cuda')

    def load(self, i):
        block = self.layers[i]
        by_file = {}
        for name in block.state_dict():
            fullname = f'model.layers.{i}.' + name
            by_file.setdefault(self.index[fullname], []).append((name, fullname))
        state = {}
        for filename, names in by_file.items():
            with self.open_tensor_file(self.folder / filename, framework='pt', device='cpu') as data:
                for name, full in names:
                    x = data.get_tensor(full)
                    assert x.dtype == self.t.bfloat16
                    state[name] = x.to('cuda')
        block.load_state_dict(state, assign=True, strict=True)

    @contextmanager
    def block(self, i):
        if i not in self.keep:
            self.load(i)
        try:
            yield self.layers[i]
        finally:
            if i not in self.keep:
                self.layers[i].to_empty(device='meta')

    def close(self):
        del self.layers, self.decoder, self.model, self.rope
        gc.collect()
        self.t.cuda.empty_cache()

    def qkv(self, l, x, angles):
        t = self.t
        v = l.input_layernorm(x)
        hd = self.head_dim
        s = (*v.shape[:-1], -1, hd)
        m = l.self_attn
        # Qwen2 has no per-head QK-Norm
        q = m.q_proj(v).view(s).transpose(1, 2)
        k = m.k_proj(v).view(s).transpose(1, 2)
        val = m.v_proj(v).view(s).transpose(1, 2)
        q, k = self.rotate(q, k, *angles)
        return q, k, val

    def logits(self, h):
        return self.model.lm_head(self.decoder.norm(h))

    def attention(self, l, q, k, v, mask):
        out = self.sdpa(l.self_attn, q, k, v, mask,
                        scaling=self.head_dim ** -.5, dropout=0.)[0]
        return out.reshape(out.shape[0], out.shape[1], -1)

    def mlp_hidden(self, l, h):
        return self.t.nn.functional.silu(l.mlp.gate_proj(h)) * l.mlp.up_proj(h)


def json_index(folder):
    import json
    return json.loads((folder / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']
