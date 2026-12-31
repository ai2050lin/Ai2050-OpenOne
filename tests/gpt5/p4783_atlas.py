"""Preserve native head metrics and interventions. Post-run diagnostic map; no reselection."""
import struct
import p4783_stats as d
from p4783_stats import *
def bf16(name):
    root=MODELS['llama'];paths=read(root/'model.safetensors.index.json')['weight_map']
    p=root/paths[name]
    with p.open('rb')as f:
        size=struct.unpack('<Q',f.read(8))[0];entry=json.loads(f.read(size))[name]
    assert entry['dtype']=='BF16'
    return np.memmap(p,mode='r',offset=8+size+entry['data_offsets'][0],dtype='<u2',shape=tuple(entry['shape']))
def val(x):return np.left_shift(x.astype('<u4'),16).view('<f4').astype(float)

def gram(l,h):
    W=val(bf16(f'model.layers.{l}.self_attn.o_proj.weight')[:,128*h:128*h+128])
    return W.T@W
def scale(y,g):return np.maximum(np.einsum('...i,...i->...',y@g,y),0)**.5
def main0():
    d.load();out=[];effects=[];loss=[]
    h4=d.join('native')[:,:,:128].astype(float);v=d.join('cueV',1).swapaxes(0,1).astype(float)
    wt=d.join('attention',1).swapaxes(0,1)
    norm=d.join('matched',1)[0];delta(scale(h4,gram(14,4)),norm)
    p={}
    for h,l in [(8,15),(24,17),(27,17)]:
        g=gram(l,h);vals={}
        for k in ['native','applied','term','mass']:
            vals[k]=d.join(k+str(h),1).swapaxes(0,1)
        y=vals['applied'];scale0=scale(y-y[:,:1],g)
        q=vals['term'];metric=scale(q-q[:,:1],g)
        p[h]=(vals['mass'],scale0,metric)
    # The two questions differ at the eighth of the nine cue positions.
    for i in a:assert doc['seq'][i][:-4]==doc['seq'][i^1][:-4]
    error=delta(h4[:,:7],h4[a^1,:7],.0001);delta(v[:,0,:7],v[a^1,0,:7],.0001)
    g=gram(14,4)
    shapes={'H4norm':norm,'H4deleteV':np.linalg.norm(v[:,1]-v[:,0],axis=2),'weight':wt[:,0]}
    for kind,idx0 in [('speaker',a^1),('selected',a^(2<<who)),('other',a^(4>>who)),('rule',a^8)]:
        shapes[kind+'H4']=scale(h4-h4[idx0],g);shapes[kind+'V']=np.linalg.norm(v[:,0]-v[idx0,0],axis=2)
    for name,e,c in [('word',1,0),('code',1,1),('bare',0,0)]:
        for rel,r in [('different',~same),('same',same)]:
            i=a[d.valid&(examples==e)&(code==c)&r]
            for t0,term in enumerate(['Which','label','fits','the','remark','by','speaker/the','letter/role','?+newline']):
                out.append(dict(group=name,relation=rel,position=t0,word=term,n=len(i),**{k:y[i,t0].mean()for k,y in shapes.items()}))
            for k,op in enumerate(arms):
                if not e and k>=j('rule24')and op not in ['headerPair','allRule']:continue
                for h,(mass,move,region)in p.items():
                    effects.append(dict(group=name,relation=rel,arm=op,head=h,n=len(i),mass=mass[i,k].mean(),deltaO=move[i,k].mean(),
                        preEditSourceChange=region[i,k].mean(),deltaUp=abs(d.U[i,k]-d.U[i,0]).mean(),
                        deltaProduct=abs(d.Z[i,k]-d.Z[i,0]).mean(),correct=d.hit[i,k].sum()))
            for u in i[d.hit[i,0]&~d.hit[i,j('H4off')]]:
                for arm in ['clean','H4off','H5match','H4restoreV','H4wrong','H4rotate','H4restoreZ','H4onlyV']:
                    k=j(arm)
                    loss.append(dict(group=name,relation=rel,row=u,arm=arm,answer=rows[u]['answer'],correct=d.hit[u,k],top=d.ids[u,k,0],margin=d.main[u,k],up=d.U[u,k]))
    table('cue.csv',out);table('responses.csv',effects)
    if loss:table('H4errors.csv',loss)
    else:(release/'H4errors.csv').write_text('group,relation,row,arm,answer,correct,top,margin,up\n',encoding='utf8')
    print('causal prefix check',error,'loss cases',len(loss)//8)
if __name__=='__main__':main0()
