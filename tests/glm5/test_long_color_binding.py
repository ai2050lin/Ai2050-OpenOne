"""Material and array engineering checks. No research forward pass or weights."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

import long_color_binding as study
from long_color_binding_material import SPLITS, validate_pair


class LongColorChecks(unittest.TestCase):
    def test_real_tokenizer_and_families(self):
        rows, details = study.material()
        self.assertEqual(len(rows), 2*sum(SPLITS.values()))
        self.assertEqual(len({r['case_id'] for r in rows}), len(rows))
        label_groups = []
        for split, count in SPLITS.items():
            group = [r for r in rows if r['split'] == split]
            self.assertEqual({r['frame'] for r in group}, {details[split]['frame']})
            self.assertEqual(len(group), 2 * count)
            self.assertGreaterEqual(details[split]['min_tokens'], 480)
            self.assertGreaterEqual(details[split]['min_source_distance'], 140)
            label_groups.append({label for r in group for label in r['labels']})
            for pair in study.batched(group, 2):
                validate_pair(pair)
        self.assertEqual(len(set.union(*label_groups)), sum(map(len,label_groups)))
        self.assertNotEqual(details['discovery']['frame'],details['heldout_frame']['frame'])

    def test_behavior_gate_requires_two_correct_answers(self):
        cases = []
        for idx, (length,early) in enumerate([('standard',False),('standard',True),('extended',False),('extended',True)]):
            cases.extend(dict(family_id=idx,length=length,early=early,signed_margin=1,correct_first_token=True) for _ in range(2))
        self.assertTrue(study.gate(cases)['passed'])
        cases[0]['signed_margin'] = -.1
        checked = study.gate(cases)
        self.assertFalse(checked['passed'])
        self.assertEqual(checked['cells'][2]['direction'],1)
        self.assertEqual(checked['cells'][2]['paired'],0)

    def test_native_array_axes_and_value_reconstruction(self):
        torch.manual_seed(23)
        t=torch
        model = SimpleNamespace(t=t,groups=2,width=256,heads=2)
        layer = nn.Module()
        layer.self_attn = SimpleNamespace(o_proj=nn.Linear(256,256,bias=False))
        layer.post_attention_layernorm = nn.Identity()
        layer.mlp = SimpleNamespace(gate_proj=nn.Linear(256,32,bias=False), up_proj=nn.Linear(256,32,bias=False),
                                    down_proj=nn.Linear(32,256,bias=False),act_fn=nn.SiLU())
        for a in (layer.self_attn.o_proj,layer.mlp.gate_proj,layer.mlp.up_proj,layer.mlp.down_proj):
            a.to(dtype=t.bfloat16)
        rand = lambda *s:t.randn(s).to(t.bfloat16)
        n,seq = 2,6
        x,q,k,v = rand(n,seq,256),rand(n,2,seq,128),rand(n,1,seq,128),rand(n,1,seq,128)
        mask = t.ones((n,1,seq,seq),dtype=t.bool).tril()
        z = t.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),attn_mask=mask).transpose(1,2)
        regions = t.zeros((n,2,seq),dtype=t.bool)
        regions[:,0,1:3] = True
        regions[:,1,3:5] = True
        p={'positions':t.tensor([[1,3,5],[2,4,5]]),'regions':regions,'contrast':t.ones(256)}
        with t.inference_mode():
            values,next_x = study.observation(model,layer,x,z,q,k,v,p,mask)
            a,g,u,product = study.mlp_state(layer,x,z,model.width)
            reference = a+layer.mlp.down_proj(product)
        self.assertTrue(t.equal(next_x,reference))
        self.assertEqual(values['head_k'].shape,(2,2,1,128))
        self.assertEqual(values['head_region_z'].shape,(2,2,2,128))
        self.assertTrue(np.array_equal(study.decode(values['activation']),product[:,5].float().numpy()))
        self.assertLess(float(values['head_error'].max()), .015)

    def test_projected_dose_match_and_prediction_controls(self):
        base=torch.ones((5,4),dtype=torch.bfloat16)
        w=torch.eye(4)
        _,_,target,control=study.matched_replacement(base,base*.25,w,base,base*2,w)
        self.assertTrue(torch.equal(target,control))
        rng=np.random.default_rng(57)
        n=64
        x=rng.normal(size=(n,100)); text=rng.normal(size=(n,3)); y=x[:,2]+rng.normal(0,.03,n)
        fit=study.fit_models(x,y,text)
        self.assertIn(2,fit['coordinate_ids'])
        self.assertEqual(len(fit['same_budget_random']),study.FEATURES)
        self.assertTrue(set(fit['same_budget_random']).isdisjoint(fit['coordinate_ids']))


if __name__=='__main__':
    unittest.main(verbosity=2)
