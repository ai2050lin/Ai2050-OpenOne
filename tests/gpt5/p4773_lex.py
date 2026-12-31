"""Post-hoc vocabulary extrema and domain controls, no additional model calls."""
from p4772_vocab import mapped,fp
from p4773_stats import *
def main():
    units=L['units'];norm=fp(mapped('model.norm.weight'))
    down=fp(mapped('model.layers.31.mlp.down_proj.weight')[:,units])
    w=mapped('lm_head.weight')
    D=np.concatenate([(fp(w[i:i+2048])*norm)@down for i in range(0,len(w),2048)])
    assert abs(D[tok]-np.load(M/'part448.npz')['direct']).max()<.00001
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    def one(x,v):return [int(x),tk.decode([int(x)],skip_special_tokens=False),float(v[x])]
    r={}
    for uid,u in zip(units,D.T):
        h=np.argsort(-u)
        r[str(uid)]=dict(high=[one(x,u)for x in h[:10]],low=[one(x,u)for x in h[-1:-11:-1]],targets=dict(zip(voc,(1+np.argsort(h)[tok]).tolist())))
    write(release/'vocabulary.json',dict(units=r,order=units,scope='static before denominator and activation'))
    print(r['7212']['high'][:3],r['7212']['low'][:3],r['7212']['targets'])
    fs=[np.load(R/f'single/part{i}.npz') for i in [0,384,768]]
    v=read(R/'single_input.json')['rows']
    w=np.concatenate([f['ids'][:,:,0] for f in fs]);s=np.concatenate([f['option'] for f in fs]);z=np.concatenate([f['z'][:,:,9]for f in fs],1)
    n=read(R/'single/arms.json');out={}
    for k in ['replay','transfer']:
        out[k]={}
        for t in ['nation','countryside','music']:
            i=np.array([j for j,u in enumerate(v)if u['right']==t and u['origin']==k])
            a=out[k][t]=dict(n=len(i),z=float(z[0,i].mean()),jointZ=float(z[1,i].mean()))
            for name in n:
                h=n.index(name);a[name]=dict(changed=int((w[i,h]!=w[i,0]).sum()),returned=int(((w[i,1]!=w[i,0])&(w[i,h]==w[i,0])).sum()),
                    lost=int(((w[i,1]==w[i,0])&(w[i,h]!=w[i,0])).sum()),country=float((s[i,h,0]-s[i,1,0]).mean()),
                    topic=float((s[i,h,voc.index(t)]-s[i,1,voc.index(t)]).mean()))
            print(k,t,[(name,a[name]['changed'],a[name]['returned'],a[name]['lost']) for name in ['joint','off','only7212','predict']])
    write(release/'domains.json',out)
if __name__=='__main__':main()
