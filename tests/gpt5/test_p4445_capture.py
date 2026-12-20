"""P4445 CPU fixtures. No model, observed activations, GPU, network or real test."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from math import sqrt
import p4445_prepare as prep
import p4445_capture as cap
import p4445_inverse as inv
from test_p4444_gate import bf, f32, gate
from p4444_column import bf16_numbers
from p4429_prepare import HERE, read, file_sha, digest, save, check_write
import torch
import numpy as np

def norm(a,b,gain=1):
    inv_rms=f32(1/sqrt(f32(f32((a*a+b*b)/2)+f32(1e-6))))
    return tuple(bf(bf(f32(z*inv_rms))*bf(gain)) for z in (a,b))

def toy(r,u):
    # r is the second entry of the incoming residual. The first is always 1.
    x=norm(1,r,1/sqrt(2))
    g=gate(8*x[0])
    z=bf(g*bf(f32(x[0]/8+x[1]*u)))
    h=(1,bf(f32(z+r)))
    a,b=norm(*h)
    return dict(x=x,gate=g,z=z,h=h,margin=bf(f32(b-a/128))-a)

class Arithmetic(unittest.TestCase):
    def test_identical_record_opposite_effects(self):
        for sign in [-1,1]:
            r=sign/1024
            pre,post=toy(r,0),toy(r,2)
            self.assertEqual(pre,dict(x=(1,r),gate=8,z=1,h=(1,1),margin=-1/128))
            self.assertEqual(pre['h'][1]-pre['z'],0)
            self.assertEqual(post['z'],1+sign/64)
            self.assertEqual(post['h'],(1,1+sign/64))
            self.assertEqual(post['margin'],(-1+2*sign)/128)
            print('toy only',sign,pre,post,flush=True)

    def test_preimage_with_full_local_constraints(self):
        w=cap.to_bits([1])
        l,h=inv.preimage(w,w)
        a=inv.grid()[l[0]:h[0]]
        self.assertEqual((len(a),a[0],a[-1]),(30337,-1/512,1/256))
        # Here D maps z exactly to (0,z), so h0=1 fixes r0=1.
        before=[toy(float(r),0) for r in a]
        self.assertTrue(all((t['gate'],t['z'],t['h'],t['x'][0])==(8,1,(1,1),1) for t in before))
        self.assertEqual(len({t['x'] for t in before}),25167)
        print('full toy preimage size',len(a),'range',float(a[0]),float(a[-1]),flush=True)
        # Independent CPU execution using tensors including every possible r.
        def normalize(v,gain):
            u=v.float()
            q=(u*torch.rsqrt(u.square().mean(1,keepdim=True)+1e-6)).bfloat16()
            return q*torch.tensor(gain,dtype=torch.bfloat16)
        v=torch.from_numpy(np.stack([np.ones_like(a),a],1)).bfloat16()
        x=normalize(v,1/sqrt(2))
        np.testing.assert_array_equal(x.float().numpy(),[t['x'] for t in before])
        z=torch.nn.functional.silu(8*x[:,0])*(x[:,0]/8+2*x[:,1])
        y=normalize(v+torch.stack([torch.zeros_like(z),z],1),1.)
        margins=(y[:,1]-y[:,0]/128).float()-y[:,0].float()
        np.testing.assert_array_equal(margins.numpy(),[toy(float(r),2)['margin'] for r in a])
        print('distinct normalized',len({t['x'] for t in before}),'green/tied/blue',
              int((margins<0).sum()),int((margins==0).sum()),int((margins>0).sum()),flush=True)

    def test_grid(self):
        np.testing.assert_array_equal(inv.grid(),np.array([float(x) for x in bf16_numbers()],dtype=np.float32))

    def test_inverse_vs_full_cpu_enumeration(self):
        g=torch.from_numpy(inv.grid()).bfloat16()
        vals=[0.,2.**-133,-2.**-126,1/256,0.25,-0.5,1.,-2.,128.,float(g[-1]),float(g[0])]
        w,h=np.meshgrid(vals,vals)
        lo,hi=inv.preimage(cap.to_bits(w),cap.to_bits(h))
        self.assertTrue((hi==lo).any() and (hi-lo==1).any() and (hi-lo>1).any())
        for j,val in enumerate(vals):
            y=(g+torch.tensor(val,dtype=torch.bfloat16)).float().numpy()
            self.assertTrue(np.all(y[:-1]<=y[1:]))
            np.testing.assert_array_equal(lo[:,j],np.searchsorted(y,vals,side='left'))
            np.testing.assert_array_equal(hi[:,j],np.searchsorted(y,vals,side='right'))

    def test_inverse_reject(self):
        v=cap.to_bits([1])
        for bad in (np.array([1.]),cap.to_bits([[1]]),np.array([0xff80],dtype=np.uint16)):
            with self.assertRaises(ValueError): inv.preimage(v,bad)

class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.post_attention_layernorm=torch.nn.Identity()
        self.mlp=torch.nn.Module()
        self.mlp.act_fn=torch.nn.SiLU()
        self.mlp.up_proj=torch.nn.Identity()
        self.mlp.down_proj=torch.nn.Identity()
    def forward(self,r):
        x=self.post_attention_layernorm(r)
        return r+self.mlp.down_proj(self.mlp.act_fn(x)*self.mlp.up_proj(x))

def collect(mask=True):
    arms=['sham','alt','repeat'] if mask else ['natural']
    obj=cap.Capture(list('abcd'),arms,2,[4,0] if mask else None,5,5)
    layer=Block()
    with obj.hooks(layer):
        for j in [0,2]:
            r=torch.zeros((2,3,5),dtype=torch.bfloat16)
            r[:,-1]=1+torch.arange(j,j+2)[:,None]+torch.arange(5)
            if mask: r=torch.cat([r,r+1,r],dim=0)
            observed=layer(r)
            if not torch.equal(observed,Block()(r)):
                raise ValueError('changed forward')
    return obj,layer

class Recording(unittest.TestCase):
    def test_batch_and_unit_order(self):
        obj,layer=collect()
        data=obj.finish()
        v=cap.as_float(data['up'])
        self.assertEqual(v.shape,(3,4,2))
        np.testing.assert_equal(v[0],[[5,1],[6,2],[7,3],[8,4]])
        np.testing.assert_equal(v[1],v[0]+1)
        self.assertFalse(any(m._forward_hooks for m in layer.modules()))

    def test_passive_natural(self):
        data=collect(False)[0].finish()
        self.assertEqual(data['up'].shape,(1,4,5))
        np.testing.assert_equal(cap.as_float(data['input'])[0,:,0],[1,2,3,4])

    def test_fail_closed(self):
        for k in ['product','output','input','write','gate']:
            d=collect()[0].finish()
            if k in ('product','output'): d[k][1,0,0]^=1
            if k=='input': d[k][0,0,0]^=1
            if k=='write': d[k]=d[k][:,:,:4]
            if k=='gate': d[k][1,0,0]=0x7f80
            with self.assertRaises(ValueError):cap.verify(d)

    def test_failure_cleanup(self):
        obj,layer=collect()
        for shape,dtype in [((6,1,5),torch.float32),((3,1,5),torch.bfloat16)]:
            with self.assertRaises(ValueError),obj.hooks(layer):
                layer(torch.zeros(shape,dtype=dtype))
            self.assertFalse(any(m._forward_hooks for m in layer.modules()))

    def test_forward_count(self):
        obj,layer=collect()
        obj.parts['up'].pop()
        with self.assertRaises(ValueError):obj.finish()
        obj,layer=collect()
        with obj.hooks(layer):layer(torch.zeros((6,1,5),dtype=torch.bfloat16))
        with self.assertRaises(ValueError):obj.finish()

    def test_write_and_crosscheck(self):
        check_write(HERE.parent/'gpt5_temp',1024**2)
        with TemporaryDirectory(dir=HERE.parent/'gpt5_temp') as name:
            w=Path(name)
            obj,_=collect(False)
            d=obj.finish()
            for b in (34,39):
                ix=cap.write_block(w,b,obj,save,file_sha)
                self.assertEqual(read(w/f'gate_b{b}.json')['case_ids'],list('abcd'))
                self.assertEqual(file_sha(w/ix['path']),ix['sha256'])
            for a,b in [(False,False),(True,False),(False,True)]:
                np.savez(w/'crossed_native.npz',b34=d['product'][0,::-1 if a else 1])
                np.savez(w/'crossed_states_40.npz',states=d['output'][:,::-1 if b else 1,None,:])
                if a or b:
                    with self.assertRaises(ValueError):cap.crosscheck(w)
                else:cap.crosscheck(w)

class Protocol(unittest.TestCase):
    def test_frozen_inputs(self):
        for name in prep.SPEC:
            p=prep.build(name)
            self.assertEqual(p,read(prep.OUT/(name+'.plan.json')))
            old=read(prep.OLD/(name+'.plan.json'))
            for k in ['dataset','criteria','family_ids','questions_file_sha256','hypothesis']:
                self.assertEqual(p[k],old[k])
            self.assertEqual(p['analysis']['selection'],old['analysis']['selection'])
            self.assertEqual(p['analysis']['scoring_sha256'],old['analysis']['scoring_sha256'])
            self.assertEqual(p['acquisition']['capture']['p4445']['raw_bytes'],
                             31361232 if name=='phrase' else 76162992)
            self.assertEqual(p['entrypoint_sha256'],file_sha(prep.SCRIPT))

    def test_reject_misregistration(self):
        p=prep.build('route')
        w=prep.OUT.resolve()
        check=dict(plan_sha256=digest(p),preflight_id='sandbox-only')
        review=dict(archive_state='pending',server_run_id='routine-'+w.name+'-fixture',scratch=str(w),
                    sha256=dict(script=file_sha(prep.SCRIPT),questions=p['questions_file_sha256']))
        def validate(name='route'):
            return cap.validate_entry(p,check,review,'path',prep.SCRIPT,prep.OLD/(name+'.questions.json'),w)
        self.assertEqual(validate(),cap.SOURCES['path'][:2])
        with self.assertRaises(ValueError):validate('phrase')
        review['archive_state']='unregistered'
        with self.assertRaises(ValueError):validate()
        review['archive_state']='pending'
        check['preflight_id']=''
        with self.assertRaises(ValueError):validate()

    def test_refuse_incomplete_readback(self):
        # Deliberately invalid, in-memory input only.
        sample=dict(run_id=cap.PARENT,manifest_sha256=cap.PARENT_MANIFEST,plan_sha256='fixture',
                    artifacts=[],receipt_sha256='invalid',missing_core_roles=['log'],readback_verified=False)
        with self.assertRaises(ValueError):
            cap.verified_parent(sample,dict(run=cap.PARENT,plan='fixture',artifacts=[]))

    def test_misaligned_questions(self):
        q=read(prep.OLD/'phrase.questions.json')
        q['cases'][0]['pos'][-1]-=1
        with self.assertRaises(ValueError):cap.identity('crossed',q['design'],q['cases'])

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
