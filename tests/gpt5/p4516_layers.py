"""Natural color score profiles. No intervening on the activations."""
from p4516_data import *
def positions16(q,log):
    m=layout16();a=m['a'];z,full,base,alias=ledger16(m)
    lens,shard=native_weights(q)
    for i,d in enumerate([DG,OD,RD,D16]):
        files15(d,[f'hs{l}.npy' for l in range(41)])
        log('hash'+str(i),i+1,45)
    path=L16/'local'/'scores.npy';first=sys.argv[1]=='local'
    shape=(41,len(z),4,11)
    out=np.lib.format.open_memmap(path,mode='w+' if first else 'r',dtype=np.float32,shape=shape)
    need(out.shape==shape and out.dtype==np.float32,'shape')
    pn=[j for j,(name,f) in enumerate(m['keys'])if f==4]
    for l in range(41):
        x=join16(m,l)
        need(np.array_equal(x[pn,1],np.broadcast_to(x[pn[0],1],(len(pn),5120))),'PN pre-name')
        v=x.reshape(-1,5120)
        scores=np.concatenate([lens(f64(v[h:h+768]).astype('f'))for h in range(0,len(v),768)]).reshape(shape[1:])
        if first:out[l]=scores;out.flush()
        need(np.array_equal(out[l],scores) and np.isfinite(scores).all(),'replay scores')
        del v,x
        if l%3==0 or l==40:log('hs'+str(l),5+l,45)
    final=out[-1,:,3];err=float(np.max(abs(z[:,:11]-final)));agree=float((final.argmax(-1)==z[:,:11].argmax(-1)).mean())
    need(err<=.15 and agree>=.995,'final lens '+str((err,agree)))
    group=defaultdict(list)
    for j,v in enumerate(a):group[group16(m,j)].append(j)
    g=[];u=[];w=[]
    for h,x in enumerate(group.values()):
        for i,j in itertools.combinations(x,2):
            if m['y'][i]!=m['y'][j]:g.append(h);u.append(i);w.append(j)
    g=np.asarray(g);u=np.array(u);w=np.array(w);y=m['y']
    weight=1/np.bincount(g)[g]/len(group)
    rows=[];extras=[]
    for k,reg in enumerate(['taxon','common']):
        for f in (1,4):
            ix=full[:,k,f];orig=z[ix,:11]
            for pos,role in enumerate(['name','part','newline','answer']):
                score=out[:,ix,pos,:].astype(float)
                def sigma(v):
                    return (v[:,u,y[u]]-v[:,u,y[w]])-(v[:,w,y[u]]-v[:,w,y[w]])
                delta=sigma(score)
                if role=='part' and f==4:need(not delta.any(),'no future name')
                for l,v in enumerate(delta):
                    rows.append(dict(hs=l,position=role,register=reg,form=f,margin=float(v@weight),
                        rank=float((.5+.5*np.sign(v))@weight),nativeMatch=float((score[l].argmax(1)==orig.argmax(1)).mean())))
    for name in ['Cornus mas','Cornelian cherry','Cornelian Cherry','Cornelian Cherry Dogwood','Cornelian cherry dogwood','European Cornel','Cornus','dogwood','Cornus controversa','Cornus drummondii','Linum','Linum pratense','Linum trigynum','Linum gallicum','French flax']:
        for f in (1,4):
            ix=m['ids'][name,f]
            for l in range(41):
                row=dict(name=name,form=f,hs=l)
                for pos,site in enumerate(['name','part','newline','answer']):
                    v=out[l,ix,pos];row[site+'_Y_W']=float(v[10]-v[9]);row[site+'_B_Y']=float(v[1]-v[10])
                extras.append(row)
    def window(k,lo,hi):
        return [r[k] for r in rows if lo<=r['hs']<=hi and r['position']=='answer']
    return dict(shard=shard,views=list(shape),err=err,agree=agree,rankPairs=len(g),groups=len(group),
       lateRank=float(np.mean(window('rank',33,39))),earlyRank=float(np.mean(window('rank',20,27))),
       data=file_sha(path),order=digest([list(u) for u in m['keys']])),rows,extras
if __name__=='__main__':
    import itertools
    stage16(L16,positions16,dict(protocol='Field frozen layer and forecast windows, all 4 positions. Color lens through real last RMS and 11 groups. For different labels a,b calculate sign of score_a minus score_b on plant A minus on plant B, ties half, equal genus then average. Known reference pair required, observational only. No layer search. NP form1 PN form4. PN before-name exact null. Raw source integrity and last-layer gate required.',
       runtime='CPU 900s 500 MiB new. Store [hs,key,position,hue] ordered by layout16 keys. No claim about causal layer or storage.'),[A16,G16],['p4516_data.py','p4516_field.py'])
