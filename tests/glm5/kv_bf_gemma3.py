"""BF16 layer-streaming Gemma3-4B reference engine (D9 fourth-model entry).
Derived from kv_bf_qwen2_7b.Engine; Gemma3 differences:
- sandwich layer: post_attention_layernorm applies to ATTN OUTPUT before
  residual add; MLP input = pre_feedforward_layernorm; MLP output is
  post_feedforward_layernorm'd before residual add (D9 drivers in the
  p3970 script implement this flow; shared Qwen-flow drivers do not apply).
- MLP activation gelu_pytorch_tanh; q/k per-head RMSNorm BEFORE rope;
  GQA 8/4; head_dim=256 so q/k dim = 8*256 = 2048 != width 2560.
- tied lm_head (re-tied after assign-load); single rotary_emb returning
  per-layer_type angles (full_attention theta=1e6 linear x8,
  sliding_attention theta=1e4); sliding/full layer types (layers
  5,11,17,23,29 full); seq width < 1024 so sliding window is inactive.
Interface subset: t, tok, decoder, block(i), rope, qkv, attention,
mlp_hidden, logits, layers, heads, groups, width, inter, head_dim,
layer_types, close().
"""

from contextlib import contextmanager
import gc
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / 'models/hf/gemma-3-4b-it'
CKPT_PREFIX = 'language_model.model.'
RESIDENT = int(6.0 * 2**30)


def f32(x):
    return x.detach().cpu().float().numpy().copy()


class Engine:
    """Load each streamed shard tensor once per block, using the original files."""

    def __init__(self):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.gemma3.modeling_gemma3 import (
            Gemma3ForConditionalGeneration, apply_rotary_pos_emb)

        self.t = torch
        self.rotate = apply_rotary_pos_emb
        self.sdpa = sdpa_attention_forward
        self.folder = FOLDER
        cfg = AutoConfig.from_pretrained(self.folder, local_files_only=True)
        assert type(cfg).__name__ == 'Gemma3Config'
        tcfg = cfg.text_config
        assert type(tcfg).__name__ == 'Gemma3TextConfig'
        assert tcfg.tie_word_embeddings and tcfg.head_dim == 256
        assert tcfg.num_attention_heads * tcfg.head_dim == 2048
        assert tcfg.num_hidden_layers == 34
        with torch.device('meta'):
            self.model = Gemma3ForConditionalGeneration._from_config(
                cfg, dtype=torch.bfloat16, attn_implementation='sdpa').eval()
        assert type(self.model).__name__ == 'Gemma3ForConditionalGeneration'
        self.tok = AutoTokenizer.from_pretrained(self.folder,
                                                 local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.generation_config = GenerationConfig.from_pretrained(
            self.folder, local_files_only=True)
        self.index = json_index(self.folder)
        self.open_tensor_file = safe_open
        self.decoder = self.model.model.language_model
        # rebuild meta buffers: rope module re-instantiated (CPU->cuda),
        # embed_scale scalar re-materialized (meta tensors carry no data)
        from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
        self.decoder.rotary_emb = Gemma3RotaryEmbedding(tcfg).cuda()
        _emb = self.decoder.embed_tokens
        _emb._buffers['embed_scale'] = torch.tensor(
            float(_emb.scalar_embed_scale), device='cuda')
        self.layers = list(self.decoder.layers)
        self.layer_types = list(tcfg.layer_types)
        self.heads = tcfg.num_attention_heads
        self.groups = self.heads // tcfg.num_key_value_heads
        self.width = tcfg.hidden_size
        self.inter = tcfg.intermediate_size
        self.head_dim = tcfg.head_dim
        self.bytes = 0
        for name in ('embed_tokens', 'norm'):
            mod = self.decoder.get_submodule(name)
            src = self.weight(CKPT_PREFIX + name + '.weight')
            mod.load_state_dict({'weight': src}, assign=True, strict=True)
            self.bytes += src.numel() * 2
        # re-tie lm_head: assign-load replaced the tied parameter object
        self.model.lm_head.weight = self.decoder.embed_tokens.weight
        assert (self.model.lm_head.weight.data_ptr()
                == self.decoder.embed_tokens.weight.data_ptr()), 'tie broken'
        self.keep = set()
        for i in range(len(self.layers)):
            cost = sum(p.numel() * 2 for p in self.layers[i].parameters())
            if self.bytes + cost > RESIDENT:
                break
            self.load(i)
            self.keep.add(i)
            self.bytes += cost

    def weight(self, n):
        with self.open_tensor_file(self.folder / self.index[n], framework='pt',
                                   device='cpu') as tensors:
            x = tensors.get_tensor(n)
            assert x.dtype == self.t.bfloat16
            return x.to('cuda')

    def load(self, i):
        block = self.layers[i]
        full_prefix = f'{CKPT_PREFIX}layers.{i}.'
        by_file = {}
        for name in block.state_dict():
            fullname = full_prefix + name
            by_file.setdefault(self.index[fullname], []).append(
                (name, fullname))
        state = {}
        for filename, names in by_file.items():
            with self.open_tensor_file(self.folder / filename,
                                       framework='pt', device='cpu') as data:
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
        del self.layers, self.decoder, self.model
        gc.collect()
        self.t.cuda.empty_cache()

    def rope(self, x, pos):
        """Angles per layer_type: dict {layer_type: (cos, sin)}."""
        rm = self.decoder.rotary_emb
        return {lt: rm(x, pos, layer_type=lt)
                for lt in set(self.layer_types)}

    def qkv(self, l, x, ang):
        """ang: dict from rope(). Uses this layer's type; q/k norm BEFORE
        rope, per-head RMSNorm over head_dim."""
        t = self.t
        v = l.input_layernorm(x)
        m = l.self_attn
        hd = self.head_dim
        s = (*v.shape[:-1], -1, hd)
        q = m.q_proj(v).view(s).transpose(1, 2)
        k = m.k_proj(v).view(s).transpose(1, 2)
        val = m.v_proj(v).view(s).transpose(1, 2)
        q = m.q_norm(q)
        k = m.k_norm(k)
        cos, sin = ang[m.layer_type]
        q, k = self.rotate(q, k, cos, sin)
        return q, k, val

    def logits(self, h):
        return self.model.lm_head(self.decoder.norm(h))

    def attention(self, l, q, k, v, mask):
        out = self.sdpa(l.self_attn, q, k, v, mask,
                        scaling=l.self_attn.scaling, dropout=0.)[0]
        return out.reshape(out.shape[0], out.shape[1], -1)

    def mlp_hidden(self, l, h):
        g = l.mlp.gate_proj(h)
        act = self.t.nn.functional.gelu(g, approximate='tanh')
        return act * l.mlp.up_proj(h)


def json_index(folder):
    import json
    return json.loads((folder / 'model.safetensors.index.json')
                      .read_text(encoding='utf-8'))['weight_map']
