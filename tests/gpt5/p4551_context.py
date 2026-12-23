"""List visibility follow-up. The donor is always isolated. Change the recipient list, never the target."""
from p4551_base import *
from p4551_native import entry,make,begin,pad,native_scores,read8
from p4549_native import diagnostics,finish
TAGS=['F','C','X','Y','S','W']
def context(p):
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def ids(s):return tok.encode(s,add_special_tokens=False).ids
    rows=[]
    for row in p['styles']['name']:
        i,j=row['i'],row['j'];o=j//2%2;u=1-j//4
        names=[v[u]for v in p['items'][i]['names']]
        parts=['Plant list\n',names[o],'\n',names[1-o],'\nTarget plant\n',names[j%2],'\nTypical flower color: "']
        x,b,y,e,z,w,f=np.cumsum([len(ids(t))for t in parts]).tolist()
        a=ids(''.join(parts));pos=[x,b,y,e,z,w-1,w,f-1]
        require(sum([ids(t)for t in parts],[])==a and f<=50 and a[z:]==row['ids'][row['pos'][4]:],'context')
        if p['items'][i]['matched']:require(pos==row['pos'],'length')
        rows.append(dict(i=i,j=j,ids=a,pos=pos))
    return dict(alone=p['styles']['alone'],repeat=rows)
def patch12(t,ii,u,v,source,state):
    h=state['C']
    c=t.arange(h.shape[1],device='cuda')[None,:]
    loc=(c-u[:,4:5]).clamp(min=0)
    end=u[:,5:6]-u[:,4:5]
    m=((c>=u[:,4:5])&(loc<=end))[...,None]
    metrics=[]
    for switch in [4,0]:
        sub=ii^switch
        j=v[sub]
        # Nearest endpoint-aligned donor piece; half-way cases round up.
        ix=j[:,4:5]+t.floor((j[:,5:6]-j[:,4:5]).double()*loc/end+.5).long()
        vec=source[sub[:,None],ix.clamp_max(source.shape[1]-1)]*m
        size=vec.square().sum((1,2),keepdim=True)
        goal=(size+size[ii^1])*0.5
        a=(goal/size.clamp_min(1e-25)).sqrt()
        for b in [0,1]:
            tag=TAGS[len(metrics)+2];j0=ii^b
            add=vec[j0]*a[j0]
            state[tag]=(h.float()+add).bfloat16()
            change=state[tag].float()-h.float()
            metrics.append(t.stack([size[j0,0,0],a[j0,0,0],change.square().sum((1,2))],1))
    return t.stack(metrics,1)
def collect(p,d,docs):
    t,old,log=entry(d);heads=p['design']['heads']
    grab={l:([i for i,(b,h,s)in enumerate(heads)if b==l],[h for b,h,s in heads if b==l])for l,h,s in heads}
    save(d/'repeat.json',docs['repeat'])
    base=np.load(D/'native/local/field.npz')
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        bundles={};trace={};collected=[]
        for name,rows in docs.items():
            hs,pos,mask,rot=prep(t,old,net,rows)
            chunks=[]
            for j,(h,k)in enumerate(zip(hs,pos.split(8))):
                end=max(len(r['ids'])for r in rows[j*8:j*8+8])
                chunks.append((k,make(t,mask,k)[0]['inCue'],dict.fromkeys(TAGS[:2],h[:,:end].contiguous()),begin(t,None,k)))
            bundles[name]=chunks;trace[name]=[];del hs
        raw=t.full((len(pos),len(TAGS),16,2),t.nan,device='cuda')
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,(v,_,s,_)in enumerate(bundles['alone']):
                    if l==12:
                        donor=s['F'].float()-s['C'].float()
                        for name,group in bundles.items():
                            k,_,state,_=group[j]
                            trace[name].append(patch12(t,ii,k,v,donor,state))
                        sel=(ii&2)==0
                        mask0=t.arange(donor.shape[1],device='cuda')[None,:]
                        take=(mask0>=v[:,4:5])&(mask0<=v[:,5:6])&sel[:,None]
                        collected.append(t.stack([s[z][take]for z in ['F','C']],1))
                    for name,group in bundles.items():
                        k,block,state,idx=group[j]
                        for a,(key,x0) in enumerate(state.items()):
                            x=pad(t,x0);m=block if key=='C'and l<12 else mask
                            if name=='repeat'and l in grab:
                                out,g,_,_=diagnostics(t,net,layer,x,m,rot,idx)
                                i0,h0=grab[l]
                                raw[j*8:j*8+8,a,i0]=g[:,h0,0,:]
                                y=finish(t,layer,x,out)
                                if j==0 and a==0:require(t.equal(y,old.apply(layer,x,m,rot)),'replay')
                            else:y=old.apply(layer,x,m,rot)
                            state[key]=y[:,:x0.shape[1]].contiguous()
                if l==12:require(np.array_equal(old.bits(t.cat(collected)),base['single']),'same donor')
                log('B'+str(l),l+1,41)
        result=dict(qk=raw.cpu().numpy())
        for name,group in bundles.items():
            E=t.cat([t.stack([state[k][ii,b[:,-1]]for k in TAGS],1)for b,_,state,_ in group])
            result[name+'S']=native_scores(t,net,E,log)
            result[name+'R']=np.concatenate([read8(t,net,x).cpu().numpy()for x in E.flatten(0,1).split(128)]).reshape(*E.shape[:2],11)
            result[name+'Dose']=t.cat(trace[name]).cpu().numpy()
        require(all(np.isfinite(x).all()for x in result.values()),'finite')
        size=sum(x.nbytes for x in result.values());require(size<30*2**20,'size')
        log('saving',41,41);np.savez(d/'field.npz',**result)
        print(size)
if __name__=='__main__':
    heads=read(D/'native/offline_plan.json')['design']['heads']
    spec=dict(SPEC,cuda=True,arms=TAGS,heads=heads,posthoc='P4551 X aligned the eight heads dramatically but did not restore the original contrast. A donor emitted separately still shares spelling with one candidate. Change only candidate names to the actual cue register so S now overlaps and X does not. Compare original vs repeated on equal-length pairs first. Also omit list entirely and test for actual identity recovery. A surface explanation predicts X-Y advantage on D collapses with list rewrite, S-W increases. Require both directions paired lower>0; not unique evidence due to ceiling and contextual changes. No repeat of original intervention. Check source exactly, use explicit donor indexes on both sides. Exploratory. Last scores only; donor F,C replay verified bitwise. Additional <30 MiB, serial CUDA <=2400s.')
    gpu(protocol('context',spec,['native','context'],['roster','native','measure']),collect,context(roster()))
