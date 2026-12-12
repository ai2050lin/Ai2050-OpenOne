"""BF16 layer-streaming GLM4-9B (glm-4-9b-chat-hf) reference engine for the colour E3 port.

Mirrors the kv_bf_q14.Engine interface subset used by the unaided-colour C-line scripts:
t, tok, decoder.embed_tokens, block(i), rope(x,position), qkv(l,x,ang),
attention(l,q,k,v,mask), logits(h), close().
Architecture (transformers "glm"): pre-norm blocks, separate q/k/v projections with bias,
GQA 32/2, partial rotary (0.5 of head_dim 128), merged gate_up MLP.
"""

from contextlib import contextmanager
import gc
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / 'models/hf/glm4-9b-chat-hf'
RESIDENT = int(5.5 * 2**30)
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
        from transformers.models.glm.modeling_glm import GlmForCausalLM, GlmRotaryEmbedding, apply_rotary_pos_emb

        self.t = torch
        self.rotate = apply_rotary_pos_emb
        self.sdpa = sdpa_attention_forward
        self.folder = FOLDER
        cfg = AutoConfig.from_pretrained(self.folder, local_files_only=True)
        assert type(cfg).__name__ == 'GlmConfig' and cfg.partial_rotary_factor == 0.5
        with torch.device('meta'):
            self.model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation='sdpa').eval()
        assert type(self.model).__name__ == 'GlmForCausalLM'
        self.tok = AutoTokenizer.from_pretrained(self.folder, local_files_only=True, trust_remote_code=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.generation_config = GenerationConfig.from_pretrained(self.folder, local_files_only=True)
        self.index = json_index(self.folder)
        self.open_tensor_file = safe_open
        self.decoder = self.model.model
        self.rope = GlmRotaryEmbedding(config=cfg, device='cpu').cuda()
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
        q = m.q_proj(v).view(s).transpose(1, 2)
        k = m.k_proj(v).view(s).transpose(1, 2)
        val = m.v_proj(v).view(s).transpose(1, 2)
        q, k = self.rotate(q, k, *angles)
        return q, k, val

    def logits(self, h):
        return self.model.lm_head(self.decoder.norm(h))

    def attention(self, l, q, k, v, mask):
        return self.sdpa(l.self_attn, q, k, v, mask, scaling=HEAD_DIM**-.5, dropout=0.)[0]

    def mlp_hidden(self, l, h):
        u = l.mlp.gate_up_proj(h)
        g, u = u.chunk(2, dim=-1)
        return l.mlp.activation_fn(g) * u


def json_index(folder):
    import json
    return json.loads((folder / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']
