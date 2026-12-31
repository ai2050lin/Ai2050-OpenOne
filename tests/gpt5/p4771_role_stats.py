"""Exploratory term vs topic conditional contrast."""
from p4771_stats import resample,read,write,sha,M,R,release,tok,voc,types,G8,doc,sys,np,json
def main():
    C=R/'role';locked=read(M/'lock.json');j=locked['arms'].index
    assert (C/'done.json').exists()
    data=read(R/'role_input.json');rs=data['rows']
    packs=[np.load(C/f'part{i}.npz')for i in [0,512]]
    assert not any(len(f['changed'])for f in packs)
    def get(k):return np.concatenate([f[k]for f in packs],axis=int(k.startswith('branch')))
    v=get('option');g=get('branchGate');u=get('branchUp')
    z=get('branchZ')[:,:,[packs[0]['units'].tolist().index(h)for h in G8]]
    top=get('ids')[:,:,0]
    ans=np.array([tok[voc.index(x['answer'])]for x in rs])
    ok=top==ans[:,None];i=np.arange(len(rs));p=np.array([types.index(x['domain'])for x in rs]);f=(p==3).astype(int)
    m=v[i,:,f]-v[i,:,p+5];d=m[:,:1]-m;va=v[:,:,1]-v[:,:,4]
    out=dict(run='P4771/role/'+sha(R/'role_seal.json')[:16],arms=locked['arms'],parent=sha(release/'llama.json'))
    for k,key in enumerate(types):
        h=int(k==3);w=j('u'+str(G8[h]));q=i[(p==k)&(i%2==0)]
        def ci(x):
            a=x.reshape(32,-1).mean(1,dtype=float)
            return [float(a.mean()),*np.percentile(resample(32)@a,[2.5,97.5]).tolist()]
        assert len(set(rs[t]['pair']for t in q))==32
        o=out[key]=dict(both=int((ok[q,0]&ok[q+1,0]).sum()))
        for a,ix in enumerate([q,q+1]):
            cells=o[['term','topic'][a]]={}
            for name,ind in [('all',ix),('animal',ix[ix%4>=2]),('paper',ix[ix%4<2])]:
                c=cells[name]=dict(n=len(ind),correct={arm:int(ok[ind,l].sum())for l,arm in enumerate(locked['arms'])},margin=ci(m[ind,0]),d=ci(d[ind,w]),
                vehicleAnimal=ci(va[ind,0]-va[ind,j('u1978')]),flips=int((top[ind,0]!=top[ind,w]).sum()),
                activation={str(uid):{arm:{nm:ci(mat[j(arm),ind,b])for nm,mat in [('gate',g),('up',u),('z',z)]}for arm in locked['arms'][:7]} for b,uid in enumerate(G8)})
            c=cells['all'];print(key,a,c['correct']['clean'],c['correct'][locked['arms'][w]],o['both'],np.round([v[0]for v in c['activation'][str(G8[h])]['clean'].values()],3),np.round(c['d'],3),c['flips'])
        o['termMinusTopic']={name:ci(x[0,q,h]-x[0,q+1,h])for name,x in [('gate',g),('up',u),('z',z)]}
        o['animalMinusPaper1978']={name:ci(x[0,i[(p==k)&(i%4>=2)],1]-x[0,i[(p==k)&(i%4<2)],1])for name,x in [('gate',g),('up',u),('z',z)]}
        print(key,o['termMinusTopic'],o['animalMinusPaper1978']['up'])
    with (R/'role_cases.jsonl').open('w',encoding='utf8') as fp:
        for i,r in enumerate(rs):
            fp.write(json.dumps(dict(run=out['run'],row=i,**r,ids=data['seq'][i],reg=data['reg'][i],file=f'role/part{i//512*512}.npz',index=i%512,winners=top[i].tolist(),correct=ok[i].tolist(),margin=m[i].tolist()),allow_nan=False)+'\n')
    out['evidence']={k:sha(R/k)for k in ['role_protocol.md','role_seal.json','role_cases.jsonl','role/done.json']}
    write(release/'role.json',out)
if __name__=='__main__':main()
