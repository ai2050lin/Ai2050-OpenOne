"""Local audit for P4475. Re-read the material lines, full-vocabulary top two, interventions, held predictions."""
import csv,re
import p4473_verify as audit
import p4475_stem as st
import p4475_dose as ds
from p4475_dose import (c,fc,nat,p,BASE,h,oldn,mat,k,late,n,need,read,save,src,execute,file_sha,digest,
    validate_plan,lines,np,floats,natural,check_write,HERE,HUES,b,parent,logger,threadpool_limits,make,ci,Counter,Tokenizer)
def sources():
    q=read(nat.D/'questions.json');tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    need(q==read(p.D/'pool.json'),'frozen')
    data=q['cases']
    need(len({r['noun'] for r in data})*2==len(data),'unique')
    ref={a['line']:a for a in data}
    matched=0
    with p.F.open(encoding='utf-8-sig',newline='') as f:
        for i,item in enumerate(csv.DictReader(f),2):
            if i not in ref:continue
            v=ref[i]
            cols=[item[j].lower().strip().replace('grey','gray') for j in q['sources']]
            need(item['standard_taxon_name_binominal'].strip()==v['noun'] and cols==v['source']
                and cols.count(HUES[v['gold']])>=2 and set(cols)<=set([HUES[v['gold']],'na','nan','null','']),'provenance')
            matched+=1
    need(matched==len(data)//2,'facts')
    for i,a in enumerate(data):
        y=data[i^1];z=data[i^2]
        changes=[j for j,(a0,b0) in enumerate(zip(a['ids'],y['ids'],strict=True)) if a0!=b0]
        need(changes==a['changed'] and set(changes)<=set(a['spans']['N']) and a['genus']==y['genus'] and
              a['noun']==z['noun'] and a['noun']!=y['noun'] and a['pos']==y['pos'] and
              a['pos'][3]>max(a['spans']['P']+a['spans']['N']),'alignment')
        need(tok.encode(a['text'],add_special_tokens=False).ids==a['ids'] and
            tok.decode([a['ids'][j] for j in a['spans']['N']])==a['noun'],'tokens')
    lt=lines(nat.D)
    for tag in ['pilot','main']:
        test=[r for r in data if r['stage']==tag]
        answers=[v for v in lt if v['stage']==tag]
        ys=np.load(nat.D/f'{tag}_base.npz')['scores']
        allscores=np.load(nat.D/f'{tag}_logits.npy',mmap_mode='r')
        seq=read(nat.D/f'{tag}_words.json')['tokens']
        for j in range(0,len(test),32):
            ix=slice(j,j+32)
            z=audit.bits(allscores[ix])
            top=np.partition(z,-2,axis=1)[:,-2:][:,::-1]
            need(np.array_equal(top,ys[ix,13:15]),'top2')
            for a,t in enumerate(q['design']['choices']):
                need(np.max(abs(np.logaddexp.reduce(z[:,t].astype(float),axis=1)-ys[ix,a]))<1e-5,'score')
        pred=audit.decisions(ys[:,None],q)[:,0]
        for i,(v,x,w) in enumerate(zip(answers,test,seq,strict=True)):
            a=tok.decode(w,skip_special_tokens=False)
            text=re.split('["”\r\n]|<\\|',a,1)[0].lower().strip().replace('grey','gray')
            stop=any(j in a for j in '"”\r\n') or w[-1] in (151645,151643)
            need(x['case_id']==v['case_id'] and pred[i]==v['first'] and w[0]==ys[i,11]
                 and a==v['actual'] and bool(stop and text==HUES[x['gold']] and pred[i]==x['gold'])==v['strict'],'word')
    return dict(species=matched,questions=len(data),logits=int(len(data)*allscores.shape[1]))
def checkfit():
    rows=fc.data()['cases'];features=dict(fc.features(rows))
    score=np.load(nat.D/'main_base.npz')['scores'][:,:11].astype(float)
    y=score-score.mean(1,keepdims=True)
    y=np.column_stack([y,audit.bits(np.load(nat.D/'main_B34.npz')['product'][:,9998])])
    target=np.stack([y[j::4]-y[j+1::4] for j in [0,2]],1)
    folds=read(fc.D/'folds.json');out=dict(np.load(fc.D/'predictions.npz'));calcs=0
    for key,feat in [('heads',['A','B']),('adj',['Aadj','Badj']),('units',['Cz','Dz'])]:
        kernels=[]
        for name in feat:
            v=features[name].astype(float)
            dx=v[::2]-v[1::2];kernels.append(dx@dx.T)
        for fam,ids in folds.items():
            need(ids==[j for j,r0 in enumerate(rows[::4]) if r0['family']==fam],'families')
            sel=np.setdiff1d(np.arange(len(target)),ids)
            for j in (0,1):
                a=2*sel+(1-j);u=2*np.array(ids)+j
                gram,cross=0,0
                for G in kernels:
                    lam=np.mean(G[a,a])*len(kernels)
                    gram+=G[np.ix_(a,a)]/lam
                    cross+=G[np.ix_(u,a)]/lam
                weights=np.linalg.solve(gram+.25*np.eye(len(sel)),cross.T)
                yhat=weights.T@target[sel,1-j]
                need(np.max(abs(yhat-out[key][ids,j]))<1e-7,'pred')
                calcs+=1
    subset=np.array([a['panel']=='diff' and a['unseen'] for a in rows[::4]])
    rep=read(fc.D/'conclusion.json')
    for key,yhat in out.items():
        for name,sl in [('hue',slice(11)),('z',11)]:
            v=target[subset,:,sl]
            R=1-np.linalg.norm(v-yhat[subset,:,sl])**2/np.linalg.norm(v)**2
            need(abs(rep['newdiff'][key][name]-R)<1e-10,'R')
    obs=[x for x in lines(nat.D) if x['stage']=='main']
    labels=[r['gold'] for r in rows]
    choices=[r['word'] if r['word']==r['first'] else -1 for r in obs]
    chk=rep['assignment']['new']
    for j in [0,1]:
        ixs=[4*i+j*2 for i in np.where(subset)[0]]
        need(chk['exact'][j]==sum(choices[i:i+2]==labels[i:i+2] for i in ixs)
          and chk['reverse'][j]==sum(choices[i:i+2]==labels[i:i+2][::-1] for i in ixs),'label exchange')
    return dict(families=len(folds),refits=calcs,methods=len(out))
def stems():
    data=read(st.D/'source.json')
    rows=fc.data()['cases']
    need(not {v['noun'] for v in read(p.D/'pool.json')['cases']}.intersection({x[1] for x in data}),'stem names')
    bank=Counter()
    for line,name,fam,hue in data:
        for n0 in (5,None):
            for f in [None,fam]:bank[n0,name.split()[1][:n0],f,hue]+=1
    a=np.array([[[bank[n0,t,None,hue]-bank[n0,t,v['family'],hue] for hue in HUES]
        for n0 in [None,5] for t in [v['noun'].split()[1][:n0]]] for v in rows])
    need(np.array_equal(a,np.load(st.D/'counts.npy')),'stem counts')
    table=read(st.D/'conclusion.json')
    x=np.load(nat.D/'main_base.npz')['scores'].astype(float)
    for name in ['new','absent']:
        t=table[name];positive=forced=total=0
        for i,v in enumerate(rows[::2]):
            j=2*i
            if v['panel']!='diff' or not v['unseen'] or (name=='absent' and a[j:j+2,1].any()):continue
            y,z=[w['gold'] for w in rows[j:j+2]]
            positive+=int(x[j,y]+x[j+1,z]>x[j,z]+x[j+1,y])
            forced+=int(x[j,y]>x[j,z] and x[j+1,z]>x[j+1,y])
            total+=1
        need((total,positive,forced)==(t['rows'],t['positive'],t['forced']),'pair gap')
    return dict(source=len(data),absent=total,positive=positive)
def checkcausal():
    q,sel=c.select();rows=q['cases']
    g=c.groups(rows);y=np.array([v['gold'] for v in rows]);i=np.arange(len(y));j=i^1
    mask=np.load(c.D/'diff.npy')
    for a,v in enumerate(rows):
        need([s+64-len(v['ids']) for s,t in enumerate(v['ids']) if t!=rows[a^1]['ids'][s]]==
             np.where(mask[a])[0].tolist(),'mask')
    def calc(mod):
        need(q==read(mod.D/'questions.json'),'selection')
        raw=np.load(mod.D/'scores.npy');pred=audit.decisions(raw,q)
        x=raw[:,:,:11].astype(float)
        delta=x[i,:,y[j]]-x[i,:,y]
        ref=-delta[j,0]-delta[:,0];d=delta-delta[:,0,None]
        need(np.array_equal(pred[:,0],y),'nat')
        for a,t in enumerate(lines(mod.D)):
            need(t['case_id']==rows[a]['case_id'] and pred[a].tolist()==t['first'] and
                np.allclose(d[a],t['change'],rtol=0,atol=1e-7),'tab')
        return pred,d,ref
    pred,d,ref=calc(c);ix=c.ARMS.index;rep=read(c.D/'conclusion.json')
    for sub,m in g.items():
        for a,tag in enumerate(c.ARMS):
            t=rep[sub][tag]
            need((pred[m,a]!=y[m]).sum()==t['loss'],'loss')
            if (y[m]==y[j[m]]).all():continue
            r=ref[m]
            changed=pred[:,a]==y[j]
            need(abs((r@d[m,a])/(r@r)-t['slope'])<1e-9 and changed[m].sum()==t['to_mate']
                and (changed[m]&changed[j[m]]).sum()==2*t['both'],'slope')
    for tag,l in zip('ABCD',[28,30,30,31]):
        z=np.load(c.D/f'block{l}.npz')['heads' if tag in 'AB' else 'z']
        for a in [tag,'H' if tag in 'AB' else 'M','HM']:
            need(np.array_equal(z[:,ix(a)],z[j,0]),tag+a)
        if tag in 'CD':need(np.array_equal(z[:,ix('HresetM')],z[:,0]),'resetM')
    B=np.load(c.D/'block34.npz');z=B['z']
    for arm in ['HZ','HMZ','MZ']:need(np.array_equal(z[:,ix(arm)],z[:,0]),'z')
    for x in ['gate','up']:need(np.array_equal(B[x][:,ix('H'+x)],B[x][:,0]),x)
    need(np.array_equal(z[:,ix('onlyHZ')],z[:,ix('H')]) and np.array_equal(z[:,ix('Z')],z[j,0]),'only')
    pr,fd,ref2=calc(ds);du=read(ds.D/'conclusion.json');k0=ds.ARMS.index
    need(np.array_equal(ref,ref2),'dose base')
    units=np.load(ds.D/'units.npy')
    for a in ['HZ+','HZ-']:need(np.array_equal(units[:,k0(a)],units[:,0]),a)
    valid=np.ones(len(rows),bool)
    for tag in 'ABZ':
        amp=np.load(ds.D/f'dose{tag}.npy')
        for a,arm in enumerate(ds.ARMS):
            if not (arm.startswith(tag) or (tag in 'AB' and arm.startswith('H'))):need(not amp[:,a].any(),'off')
        valid &= amp.max(1)>0
    pairs=np.array(read(ds.D/'matched.json'))
    need(len(set(pairs.flatten()))==pairs.size and not (pairs%2).any(),'reuse')
    for a,t in pairs:
        need(g['new'][a] and g['fruit'][t] and ((9 in y[a:a+2])==(9 in y[t:t+2])) and
            .8<=ref[a]/ref[t]<=1.25,'match')
    ok=pairs[valid[pairs].all(1)&valid[pairs+1].all(1)]
    need(len(ok)==du['usable'] and (~valid).sum()==du['zeros'],'dose n')
    for tag in ['H','Z']:
        vals=(fd[:,k0(tag+'+')]-fd[:,k0(tag+'-')]-fd[:,k0(tag+'R+')]+fd[:,k0(tag+'R-')])/2
        for sub in ['new','fruit','newWhite','newOther']:
            need(abs(vals[g[sub]&valid].mean()-du[sub][tag+'net'][0])<1e-9,'dose net')
        pairscores=(vals[ok]+vals[ok+1])/2
        need(abs((pairscores[:,0]-pairscores[:,1]).mean()-du[tag+'matched'][0])<1e-8,'match scores')
    return dict(arms=pred.size,normalized=pr.size,matched=len(ok),directions=len(y))
@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20)
    stages={mod.ROOT.name:audit.stage(mod) for mod in [p,nat,fc,st,c,ds]}
    report=dict(local_only=True,code=file_sha(HERE/'p4475_verify.py'),parent=p.REF,stages=stages,
        bytes=sum(x['bytes'] for x in stages.values()),raw=sources(),fit=checkfit(),stems=stems(),effects=checkcausal())
    out=BASE/'verification.json'
    if not out.exists():save(out,report)
    need(read(out)==report,'audit')
    print('verified',report['bytes'],file_sha(out),flush=True)
if __name__=='__main__':main()
