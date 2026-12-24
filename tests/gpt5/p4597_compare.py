from p4597_bridge import *
def compare97():
    rr,c,z,p,en=get97()
    dr=valid97('bridge1');pack=np.load(dr/'bridge.npz')
    need(pack['modes'].tolist()==modes,'modes')
    need(jsonread(dr/'rows.json')==dict(rows=rr,cases=c),'names')
    test=z['y40'];u=center(pack['u']);v=center(pack['v'])
    gold=center(test[:330][:,[0,3]]);bad=center(test[:330][:,[1,2]])
    e=mse(bad-gold)
    fam=np.array([rr[v0['a']]['family']for v0 in c])
    g=Family(fam[:330])
    losses={k:mse(val-gold)for k,val in zip(modes,u)}
    out={}
    for k,val in zip(modes,u):
        match=val.argmax(-1)==gold.argmax(-1)
        out[k]=dict(error=ratio(g,losses[k],e),rescue=ratio(g,e-losses[k],e),top=g.ci(match.mean(1)),
                    both=g.ci(match.all(1)),bothCount=int(match.all(1).sum()))
    comps={}
    for s in ['reverse','local20','direct20','actual']:
        comps[s]=ratio(g,losses[s]-losses['joint20'],e)
    G=Family(fam[420::2])
    target=center(test[420::2,0])
    alias={}
    for j,tag in enumerate(['wrong','true','actual']):
        alias[tag]=dict(mse=G.ci(mse(v[j]-target)),match=G.ci(v[j].argmax(1)==target.argmax(1)))
    alias['gain']=ratio(G,mse(v[0]-target)-mse(v[1]-target),mse(v[0]-target))
    alias['actualGain']=ratio(G,mse(v[0]-target)-mse(v[2]-target),mse(v[0]-target))
    examples=[]
    for i,pair in enumerate(c[:330]):
        left,right=[rr[pair[k]]['gold'] for k in 'ab']
        A=u[:,i]
        examples.append(dict(id=i,top=[[HUES[o]for o in row]for row in A.argmax(-1)],gap=(A[:,:,left]-A[:,:,right]).tolist()))
    # Recombine errors from raw uncentered individual direction scores.
    families=sorted(set(fam[:330]))
    def manual(raw):
        x=raw.astype(float)-test[:330][:,[0,3]].astype(float)
        x-=x.sum(-1,keepdims=True)/11
        return np.mean([np.square(x[fam[:330]==f]).mean() for f in families])
    base=manual(test[:330][:,[1,2]])
    for k,x in zip(modes,pack['u']):
        need(abs(manual(x)/base-out[k]['error'][0])<1e-9,'ratio')
    data=dict(summary=out,vsJoint=comps,alias=alias,checks=pack['dif'].tolist(),examples=examples)
    if (D/'bridge.json').exists():need(jsonread(D/'bridge.json')==data,'recheck')
    else:save(D/'bridge.json',data)
    for k,m in out.items():print(k,np.round(m['rescue'],4),round(m['top'][0],4),m['bothCount'])
    print(comps,alias,examples[4],flush=True)
if __name__=='__main__':compare97()
