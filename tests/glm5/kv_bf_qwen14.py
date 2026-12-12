"""BF16 layer-streaming Qwen3-14B reference engine for the W-line cross-model port (W4).

Mirrors the kv_bf_qwen4.Engine interface subset used by the unaided-wgt scripts:
t, tok, decoder.embed_tokens, block(i), rope(x,position), qkv(l,x,ang),
attention(l,q,k,v,mask), logits(h), close().
Architecture (transformers "qwen3"): pre-norm RMSNorm blocks, separate q/k/v projections
without bias, GQA 40/8 (sdpa_attention_forward repeats kv via module groups), full rotary
(head_dim 128), merged gate_up MLP, UNTIED lm_head (embed 151936x5120, lm_head loaded
independently). q_dim = 40*128 = 5120 = hidden (unlike Qwen3-4B where 4096 != 2560).
"""

from contextlib import contextmanager
import gc
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / 'models/hf/Qwen3-14B'
RESIDENT = int(6.0 * 2**30)
HEAD_DIM = 128


def f32(x):
    return x.detach().cpu().float().numpy().copy()


class Engine:
    """Load each streamed shard tensor once per block, using the original files."""

    def __init__(self):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM, Qwen3RotaryEmbedding, apply_rotary_pos_emb

        self.t = torch
        self.rotate = apply_rotary_pos_emb
        self.sdpa = sdpa_attention_forward
        self.folder = FOLDER
        cfg = AutoConfig.from_pretrained(self.folder, local_files_only=True)
        assert type(cfg).__name__ == 'Qwen3Config' and cfg.head_dim == 128 and not cfg.tie_word_embeddings
        with torch.device('meta'):
            self.model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation='sdpa').eval()
        assert type(self.model).__name__ == 'Qwen3ForCausalLM'
        self.tok = AutoTokenizer.from_pretrained(self.folder, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.generation_config = GenerationConfig.from_pretrained(self.folder, local_files_only=True)
        self.index = json_index(self.folder)
        self.open_tensor_file = safe_open
        self.decoder = self.model.model
        self.rope = Qwen3RotaryEmbedding(config=cfg, device='cpu').cuda()
        self.decoder.rotary_emb = self.rope
        self.layers = list(self.decoder.layers)
        self.heads = cfg.num_attention_heads
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.width = cfg.hidden_size
        self.inter = cfg.intermediate_size
        self.bytes = 0
        for name in ('model.embed_tokens', 'model.norm', 'lm_head'):
            mod = self.model.get_submodule(name)
            src = self.weight(name + '.weight')
            mod.load_state_dict({'weight': src}, assign=True, strict=True)
            self.bytes += src.numel() * 2
        # UNTIED head: verify lm_head and embed_tokens are distinct storages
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
        s = (*v.shape[:-1], -1, HEAD_DIM)
        m = l.self_attn
        # Qwen3 applies per-head QK-Norm before rotary (Qwen3Attention.forward)
        q = m.q_norm(m.q_proj(v).view(s)).transpose(1, 2)
        k = m.k_norm(m.k_proj(v).view(s)).transpose(1, 2)
        val = m.v_proj(v).view(s).transpose(1, 2)
        q, k = self.rotate(q, k, *angles)
        return q, k, val

    def logits(self, h):
        return self.model.lm_head(self.decoder.norm(h))

    def attention(self, l, q, k, v, mask):
        out = self.sdpa(l.self_attn, q, k, v, mask, scaling=HEAD_DIM**-.5, dropout=0.)[0]
        # transformers>=5 sdpa returns (n,seq,heads,hd) contiguous; merge to (n,seq,q_dim=5120)
        # q_dim == hidden 5120 for Qwen3-14B, but callers keep the generic merge
        return out.reshape(out.shape[0], out.shape[1], -1)

    def mlp_hidden(self, l, h):
        # transformers 5.x Qwen3MLP keeps separate gate/up projections (no merged gate_up_proj)
        return self.t.nn.functional.silu(l.mlp.gate_proj(h)) * l.mlp.up_proj(h)


def json_index(folder):
    import json
    return json.loads((folder / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']
