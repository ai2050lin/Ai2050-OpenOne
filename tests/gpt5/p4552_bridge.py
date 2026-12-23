"""P4552. Hold the third name list fixed and intervene with a donor absent from the list."""
from p4552_base import *
from p4552_native import entry
from p4551_context import TAGS,patch12
from p4549_native import diagnostics
def docs52():
    items=read(D/'three/local/roster.json')['selected']
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def ids(s):return tok.encode(s,add_special_tokens=False).ids
    docs=dict(alone=[],repeat=[])
    for i,v in enumerate(items):
        for j in range(8):
            o=j//2%2
            names=v['names']
            cue=names[j%2][j//4]
            for key,rows in docs.items():
                parts=['Plant list\n',names[o][2],'\n',names[1-o][2],'\nTarget plant\n',cue,'\nTypical flower color: "']
                if key=='alone':parts[:5]=['','','','','Target plant\n']
                x,b,y,e,z,u,f=np.cumsum([len(ids(t))for t in parts]).tolist()
                a=ids(''.join(parts));pos=[x,b,y,e,z,u-1,u,f-1]
                require(sum([ids(t)for t in parts],[])==a and f<=50 and z+1<u and not set(a[z:u])&set(a[x:b]+a[y:e]),'context')
                rows.append(dict(i=i,j=j,ids=a,pos=pos))
        for rows in docs.values():
            block=rows[-8:]
            for j,r in enumerate(block):
                k=r['pos'];other=block[j^1];z,u=k[4],k[6]
                require(k==other['pos']and r['ids'][:z]==other['ids'][:z]and r['ids'][u:]==other['ids'][u:]and r['ids']!=other['ids'],'pair')
                require(r['ids'][:z]==block[j^4]['ids'][:z]and k[4:]==block[j^2]['pos'][4:],'fixed candidates')
    return docs
def collect(p,d,docs):
    t,old,log=entry(d);heads=p['design']['heads']
    grab={l:([i for i,(b,h,s)in enumerate(heads)if b==l],[h for b,h,s in heads if b==l])for l,h,s in heads}
    save(d/'repeat.json',docs['repeat'])
    save(d/'alone.json',docs['alone'])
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
                if l==12:single=old.bits(t.cat(collected))
                log('B'+str(l),l+1,41)
        result=dict(single=single,qk=raw.cpu().numpy())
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
    heads=read(SRC51/'native/offline_plan.json')['design']['heads']
    spec=dict(SPEC,cuda=True,arms=TAGS,heads=heads,followup='P4551 list manipulation changed spelling. P4552 supplementary new name treatment, old exposed 24 pairs. List of common names held fixed or absent. Current versus historical scientific targets cross equally long partner. No list token overlap with either scientific span. F clean, C cuts B0..11. At hs12 add isolated F-C at all cue positions. X correct third name and Y partner third name, S same name and W partner same form. Matched realized energy within 2.5 percent. Report subset with neither binomial epithet repeated since all eight retrieval survivors repeat epithet. Compare X-Y and S-W on Delta and D both directions and same-color, lower>0 required alongside positive gain. Behavior diagnostic only. Up to 30 MiB. Serial CUDA 2400s guard.')
    docs=docs52()
    gpu(protocol('bridge',spec,['native','three','bridge'],['three','native']),collect,docs)
