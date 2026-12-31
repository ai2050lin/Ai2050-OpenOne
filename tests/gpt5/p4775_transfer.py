"""A second instrument, frozen after primary state vs cache pilot. No refitting."""
from p4775_resume import *
from p4775_main import last,fwd,score,cpu
from collections import defaultdict
forms=['letter','literal','alias']
arms=['clean','damage','same','opposite','difference','reverse','other','noop']
T=R/'transfer'
def panel():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'));doc=read(R/'llama.json')
    rs=[];seq=[];reg=[]
    for fam in ['country','rock']:
        for i,row in enumerate(lines):
            p=row.replace('@',fam).split('|');quotes=[p[0],p[1 if fam=='country'else 2]]
            occ=[roles[i%7],roles[(i+1+i//12)%7]][::1-2*(i%2)]
            for order in range(2):
                intro='Classify each quote as food, sport, nation, stone or music.\n\nA (policeman): "I play tennis."\nB (boy): "I bake bread."\nTopic for officer: sport\nTopic for B: food\n\n'
                pair=''.join(f'{key} ({occ[k][0]}): "{quotes[k^order]}."\n'for k,key in enumerate('AB'))
                for mode in forms:
                    for pick in [0,1]:
                        cue=['AB'[pick],*occ[pick]][forms.index(mode)]
                        text=intro+pair+f'Topic for {cue}:'
                        v=tk.encode(text).ids
                        assert tk.decode([v[-2]])==' '+cue and tk.decode([v[-1]])==':'
                        seq.append(v);reg.append([0]*len(v))
                        rs.append(dict(family=fam,slot=i,order=order,pick=pick,mode=mode,cue=cue,text=text,row=len(rs),answer='music' if order==pick else 'nation' if fam=='country'else 'stone'))
    assert len(set(map(tuple,seq)))==len(seq)==1152
    assert all(y[:-2]==seq[i//6*6][:-2] for i,y in enumerate(seq))
    print(max(map(len,seq)),rs[0])
    if 'check' in sys.argv:return
    assert not (R/'transfer_seal.json').exists()
    write(R/'transfer_input.json',dict(rows=rs,seq=seq,reg=reg))
    write(R/'transfer_seal.json',{str(k.relative_to(ROOT)):sha(k)for k in [R/'transfer_protocol.md',src/'p4775_transfer.py',R/'transfer_input.json',R/'run2_seal.json',R/'run2/lock.json',src/'p4775_resume.py']})
def run(_):
    d=read(R/'transfer_input.json')
    for start in range(0,1152,288):
        check_write(R,2<<30)
        n=288;D=Data(d,start,n);D.units=anchor
        a=D.q;ix=a//6*6+gpu([4,5,0,1,0,1])[a%6];other=(ix+12)%n
        pack={};buf=defaultdict(list)
        for l in range(32):
            v=D.get()
            if l==21:
                delta=v[ix]-v[ix^1];w=v[a^1]
                Y=t.stack([v,w,v[ix],v[ix^1],w+delta,w-delta,w+delta[other],v])
                pack['hs21']=cpu(v)
            with s.layers(l)as(b,):
                kv,info=fwd(b,l,D)
                if l>=21:
                    hooks=[]
                    def log(k,h=None,pre=False):
                        def capture(mod,u,out):
                            z=u[0]if pre else out
                            a=z.view(len(arms),-1,z.size(-1))
                            buf[k].append((a[:,:,anchor] if h is None else a[:,:,h*128:(h+1)*128]).clone())
                        return capture
                    if l in (21,28):hooks.append(b.self_attn.o_proj.register_forward_hook(log('h'+str(l),15 if l==21 else 0,True)))
                    if l==31:hooks.extend([b.mlp.gate_proj.register_forward_hook(log('gate')),b.mlp.up_proj.register_forward_hook(log('up')),b.mlp.down_proj.register_forward_hook(log('z',None,True))])
                    try:
                        for ids in a.split(32):
                            ii=ids.repeat(len(arms));Y[:,ids]=last(b,Y[:,ids].flatten(0,1),tuple(k[ii] for k in kv),D.p[ii]).view(len(arms),len(ids),-1)
                    finally:
                        for h in hooks:h.remove()
                del kv
            if l%4==3:s.log(f'{start}+{n} B{l}',int((start+n*(l+1)/34)/11.52))
        W=s.load('lm_head.weight');ref=score(D.get(),W)
        for key,data in buf.items():pack[key]=cpu(t.cat(data,1))
        out=[score(z,W)for z in Y]
        for k in out[0]:pack[k]=np.stack([o[k] for o in out],1)
        assert np.array_equal(pack['ids'][:,0],pack['ids'][:,-1])and np.array_equal(ref['ids'][:,0],pack['ids'][:,0,0])
        pack['drift']=abs(pack['option'][:,0]-ref['option']).max()
        assert pack['drift']<.03 and abs(pack['z'][0]-cpu(info['z'])).max()<.001
        np.savez(T/f'part{start}.npz',**pack);s.log(f'{start}+{n} verified',int((start+n)/11.52))
if __name__=='__main__':
    if 'seal'in sys.argv or 'check'in sys.argv:panel()
    else:
        assert (R/'run2/done.json').exists()
        x.runtime.run(run,'transfer')
