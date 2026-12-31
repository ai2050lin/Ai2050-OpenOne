"""CPU-only readback. Reconstruct signed writer directions from BF16 bytes and audit all 48 branches."""
from p4779_stats import *
import p4779_stats as d
import struct
def bf16(name):
    root=MODELS['llama'];idx=read(root/'model.safetensors.index.json')['weight_map']
    p=root/idx[name]
    with p.open('rb')as f:
        size=struct.unpack('<Q',f.read(8))[0];entry=json.loads(f.read(size))[name]
    assert entry['dtype']=='BF16'
    return np.memmap(p,mode='r',offset=8+size+entry['data_offsets'][0],dtype='<u2',shape=tuple(entry['shape']))
def val(x):return np.left_shift(x.astype('<u4'),16).view('<f4').astype(float)
def audit_basis():
    u=val(bf16('model.layers.18.mlp.up_proj.weight')[10857])
    r=val(bf16('model.layers.18.post_attention_layernorm.weight'))
    result={}
    for l,h in [(15,8),(15,21),(17,24),(17,27)]:
        w=val(bf16(f'model.layers.{l}.self_attn.o_proj.weight')[:,128*h:128*(h+1)])
        c=(u*r)@w
        result[str(h)]=max(dif(c,p['coef'+str(h)],1e-4)for p in d.files)
    return result
def main():
    d.load();out=read(R/'conclusion.json')
    coeff=audit_basis();v=d.valid
    i=a[v];cuts=[];balance=[];link=[]
    # Exact sign test independent of the convention for allocating the RMS denominator.
    for mask in range(1,8):
        k='off'+str(mask);b=j(k)
        direct=sum(-join('proj'+h) for bit,h in [(1,'8'),(2,'24'),(4,'27')] if mask&bit)
        u0=d.num[:,0];u1=d.num[:,b]
        fl=(u0>0)!=(u1>0)
        raw=(u0>0)!=(u0+direct>0)
        assert np.all(fl==((d.U[:,0]>0)!=(d.U[:,b]>0)))
        for h,sel in [('letter',v&(mode==0)),('role',v&(mode==1)),('all',v)]:
            cuts.append(dict(cut=k,form=h,n=int(sel.sum()),actual=int(fl[sel].sum()),direct=int(raw[sel].sum()),
                      both=int((raw&fl&sel).sum()),extra=int((~raw&fl&sel).sum()),prevented=int((raw&~fl&sel).sum()),
                      opposing=int((direct*(u1-u0-direct)<0)[sel].sum())))
    for h in ['letter','role','all']:
        ix=i if h=='all' else i[mode[i]==int(h=='role')]
        for k in ['off1','off2','off3','off4','off5','off6','off7','back24','back27','backpair']:
            b=j(k)
            link.append(dict(form=h,arm=k,n=len(ix),Uerr=float(abs(d.du[ix,b]).mean()),Zerr=float(abs(d.Z[ix,b]-d.Z[ix,0]).mean()),
                 gateFlip=int(((d.G[ix,b]>0)!=(d.G[ix,0]>0)).sum()),zFlip=int(((d.Z[ix,b]>0)!=(d.Z[ix,0]>0)).sum()),
                 upPositive=int((d.U[ix,b]>0).sum()),upNaturalPositive=int((d.U[ix,0]>0).sum())))
        for factor,x in effects.items():
            v1,v0=ix[x[ix]==1],ix[x[ix]==0]
            assert len(v1)==len(v0)
            ref=out['effects'][h][factor]['gain'][0]
            assert abs(ref-(d.gain[v1].mean()-d.gain[v0].mean()))<1e-7
        for k,b in enumerate(arms):
            z=out['groups'][h]['arms'][b]
            assert z['ok']==int((d.ids[ix,k,0]==tokens[idx[ix]]).sum())
            assert abs(z['margin'][0]-d.m[ix,k].mean())<1e-7
        for k in ['b19','b20','mid','tail','joint']:
            z=out['groups'][h]['windows'][k]
            assert abs(z['T'][0]-z['C'][0]-z['D'][0])<1e-7
    for c in range(4):
        for r in range(2):
            for h in range(2):
                ix=i[(idx[i]==c)&(rank[i]==r)&(mode[i]==h)]
                balance.append(dict(token=words[c],rank=r,mode=h,**counts(ix)))
    table('signs.csv',cuts);table('alignment.csv',link);table('order.csv',balance)
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        total=0
        for t,line in enumerate(f):
            r=json.loads(line)
            assert r['row']==t and r['text']==rows[t]['text'] and r['input_ids']==doc['seq'][t]
            assert np.array_equal(r['top3'],d.ids[t])and np.allclose(r['m'],d.m[t],rtol=0,atol=1e-7)
            assert r['valid']==bool(v[t]) and np.array_equal(r['correct'],d.hit[t])
            total+=1
    assert total==n
    q=dict(rows=total,branches=len(arms),usable=len(i),maxProjectionError=coeff,run=run)
    print(q);write(R/'verify.json',q)
if __name__=='__main__':main()
