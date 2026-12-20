"""Check P4476 input lineage, species separation, full first-step logits, forecasts and clamp conditions."""
import csv,re
import p4473_verify as audit, p4476_inventory as inv, p4476_causal as c
from p4476_causal import (fc,nat,p,BASE,mat,need,read,save,check_write,file_sha,digest,HUES,src,parent,HERE,lines,
    np,threadpool_limits,floats,Counter,ARMS)
from tokenizers import Tokenizer
def material():
    inv.prior()
    rows=read(nat.D/'questions.json')['cases'];items=read(inv.D/'pool.json')
    need(rows==nat.build()['cases'],'panel build')
    roster={v['taxon']:v for v in items if v['new']}
    names={v['taxon'] for v in rows}
    need(names<=set(roster) and not names&{v['noun'] for v in read(p.D/'pool.json')['cases']},'names')
    refs={t:roster[t] for t in names}
    for key,path in [('NHM',inv.nh.F),('KO',p.F),('USDA',mat.USDA)]:
        s={r['usda'] if key=='USDA' else r['raw'][key][0]:r for r in refs.values() if key=='USDA' or key in r['raw']}
        with path.open(encoding='cp1252' if key=='USDA' else 'utf-8-sig',errors='replace',newline='') as f:
            for j,w in enumerate(csv.DictReader(f),2):
                if j not in s:continue
                v=s.pop(j)
                if key=='USDA':
                    need(w['Common Name']==v['common'] and w['Symbol']==v['code'] and not w['Synonym Symbol'] and
                        w['Scientific Name with Author'].split()[:2]==v['taxon'].split(),'USDA')
                elif key=='NHM':
                    need(w['taxon'].strip()==v['taxon'] and v['raw'][key][1:]==[w['wfo'],w['flower colour'],w['fruit colour']],'NHM')
                else:
                    need(w['standard_taxon_name_binominal'].strip()==v['taxon'] and v['raw'][key][1:]==[w[k] for k in
                        ['GBIF_FC_frequent','TRY_FC_frequent','BIEN_FC_frequent','eFloras_FC']],'KO')
        need(not s,'input rows')
    nc={r['taxon']:r for r in read(inv.nc.D/'roster.json')}
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    for i,r in enumerate(rows):
        a=refs[r['taxon']];mate=rows[i^1];alias=rows[i^6]
        need(not a['seen'] and a[r['name']]==r['noun'] and r['taxon']==alias['taxon'] and r['field']==alias['field']
            and alias['name']!=r['name'] and alias['order']!=r['order'] and alias['gold']==r['gold'],'alias')
        need(set(r['sources'].values())=={HUES[r['gold']]} and r['sources']==a[r['field']+'_sources'],'label')
        if 'NCSU' in r['sources']:need(nc[r['taxon']][r['field']]==[HUES[r['gold']]],'NCSU')
        changed=[j for j,(x,y) in enumerate(zip(r['ids'],mate['ids'],strict=True)) if x!=y]
        span=r['spans']['P' if r['panel']=='organ' else 'N']
        need(changed==r['changed'] and set(changed)<=set(span) and max(span)<r['pos'][-1] and
            r['ids']==tok.encode(r['text'],add_special_tokens=False).ids,'mask')
    need(len({r['genus'] for r in rows})*8==len(rows),'genera')
    return dict(species=len(refs),genera=len(rows)//8,questions=len(rows))
def decisions():
    q=read(nat.D/'questions.json');ts=lines(nat.D)
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'));n=0;total=0
    for tag in ['pilot','main']:
        rows=[x for x in q['cases'] if x['stage']==tag];v=[x for x in ts if x['stage']==tag]
        src0=np.load(nat.D/f'{tag}_logits.npy',mmap_mode='r')
        total+=src0.size
        saved=np.load(nat.D/f'{tag}_base.npz')['scores']
        for i in range(0,len(v),24):
            cut=slice(i,i+24);x=audit.bits(src0[cut])
            need(np.array_equal(np.partition(x,-2,axis=1)[:,-2:][:,::-1],saved[cut,13:15]),'top')
            for t,cols in enumerate(q['design']['choices']):
                need(np.max(abs(np.logaddexp.reduce(x[:,cols].astype(float),axis=1)-saved[cut,t]))<1e-5,'group')
        tokens=read(nat.D/f'{tag}_words.json')['tokens']
        pred=audit.decisions(saved[:,None],q)[:,0]
        for j,(r,a,ids) in enumerate(zip(rows,v,tokens,strict=True)):
            text=tok.decode(ids,skip_special_tokens=False)
            hue=re.split('["”\r\n]|<\\|',text,maxsplit=1)[0].lower().strip().replace('grey','gray')
            end=any(w in text for w in '"”\r\n') or ids[-1] in [151645,151643]
            need(a['case_id']==r['case_id'] and ids[0]==saved[j,11] and text==a['actual'] and a['first']==pred[j]
                and a['strict']==bool(end and pred[j]==r['gold'] and hue==HUES[r['gold']]),'word')
            if tag=='main':n+=a['strict']
    return dict(scores=total,main_strict=n)
def recheck():
    rows=fc.data()['cases'];folds=read(fc.D/'folds.json')
    before=dict(np.load(fc.D/'before.npz'));fitted=dict(np.load(fc.D/'natural.npz'))
    new=fc.native(nat,rows)
    natural=fc.oldf.data()['cases']
    old=fc.native(fc.oldf.nat,natural)
    causal,previous=fc.trainarms()
    need(read(fc.D/'index.json')['end']<read(c.D/'index.json')['start'],'forecast before intervention')
    n=0
    for name,data,x,tests in [('causal',causal,previous,[(('a','b'),['H','HZ','cut']),(('z',),['Z'])]),
                              ('natural',natural,old,[(('a','b'),['x','z']),(('a2','b2'),['x','z'])])]:
        for f,train in enumerate(folds[name]):
            a=f//2*4+f%2;ix=[a,a+2];v=rows[2*a]
            family={data[s]['family'].lower() for j in train for s in (2*j,2*j+1)}
            genus={data[s]['genus'].lower() for j in train for s in (2*j,2*j+1)}
            stems={data[s]['taxon'].lower().split()[-1][:5] for j in train for s in (2*j,2*j+1)}
            need(v['family'].lower() not in family and v['genus'].lower() not in genus and set(v['roots']).isdisjoint(stems)
                and all(data[j*2]['order']!=v['order'] for j in train),'isolation')
            for features,targets in tests:
                # Refit in feature space where practical. Each branch has mean squared length 1/k.
                z=[];test=[]
                for key in features:
                    den=np.sqrt(np.mean((x[key][train]**2).sum(1))*len(features))
                    z.append(x[key][train]/den);test.append(new[key][ix]/den)
                z=np.hstack(z);test=np.hstack(test)
                y=np.hstack([x[k][train] for k in targets])
                w=np.linalg.solve(z.T@z+.25*np.eye(z.shape[1]),z.T@y)
                yh=test@w
                target=([before[k] for k in targets] if name=='causal' else
                        [fitted[('heads_' if features[0]=='a' else 'adj_')+k] for k in targets])
                need(np.max(abs(yh-np.hstack(target)[ix]))<1.e-7,'ridge')
                n+=1
    return n
def check_interventions():
    d=c.D;q=fc.data();rows=q['cases'];raw=np.load(d/'scores.npy')
    a=ARMS.index;pred=audit.decisions(raw,q);ix=np.arange(len(rows));flip=ix^1
    mask=np.load(d/'diff.npy')
    for i,t in enumerate(lines(d)):
        need(t['first']==pred[i].tolist() and t['case_id']==rows[i]['case_id'],'decisions')
        need(np.flatnonzero(mask[i]).tolist()==[k+64-len(rows[i]['ids']) for k in rows[i]['changed']],'mask')
    for tag,l in [('A',28),('B',30)]:
        heads=np.load(d/f'block{l}.npz')['heads']
        for arm in [tag,'H','HZ','Hgate','Hup']:need(np.array_equal(heads[flip,0],heads[:,a(arm)]),'swap')
    b34=np.load(d/'block34.npz');z=b34['z']
    for left,right in [('HZ','base'),('aliasHZ','base'),('onlyHZ','H')]:need(np.array_equal(z[:,a(left)],z[:,a(right)]),'restore')
    need(np.array_equal(z[flip,0],z[:,a('Z')]),'Z')
    for field,key in [('gate','Zg'),('up','Zu')]:
        v=b34[field]
        need(np.array_equal(v[flip,0],v[:,a(key)]) and np.array_equal(v[:,0],v[:,a('H'+field)]),'branches')
    x=raw[:,:,:11].astype(float)
    gap=x[flip,0]-x[:,0];gap-=gap.mean(1,keepdims=True)
    before=dict(np.load(fc.D/'before.npz'))
    report=read(d/'conclusion.json')
    for tag,sub in fc.masks(rows).items():
        sel=np.repeat(sub,8)
        for arm in ARMS+['cut']:
            delta=(x[:,a('H')]-x[:,a('HZ')]) if arm=='cut' else x[:,a(arm)]-x[:,0]
            delta-=delta.mean(1,keepdims=True)
            y=delta[sel];t=gap[sel]
            r=report[tag][arm]
            need(abs((t*y).sum()/(t*t).sum()-r['slope'])<1e-9,'slope')
            if (y*y).sum()>0:need(abs((y[:,9]**2).sum()/(y*y).sum()*1.1-r['white'])<1e-9,'white')
            if arm in before:
                for typ,bits in [('own',0),('alias',6)]:
                    ids=ix[sel]^bits
                    guess=before[arm][ids//2]*np.where(ids[:,None]%2,-1.,1.)
                    need(abs(1-((y-guess)**2).sum()/(y*y).sum()-report[tag]['forecast'][arm][typ]['R'][0])<1e-9,'effect')
    return pred.size
import p4476_separate as sep,p4476_readout as rd
def readback():
    q=fc.data()
    col=np.load(rd.D/'parameters.npz');v=np.load(rd.D/'predictions.npz')
    raw=np.load(c.D/'scores.npy')[:,:,:11].astype(float)
    goal=raw[:,ARMS.index('Z')]-raw[:,0];goal-=goal.mean(1,keepdims=True)
    z=audit.bits(np.load(c.D/'block34.npz')['z']).astype(float)
    dz=z[:,ARMS.index('Z')]-z[:,0]
    need(np.array_equal(v['dz'],dz),'product change')
    h=np.load(c.D/'last40.npy',mmap_mode='r')
    def decode(x):
        u=(x*col['gamma'])@col['rows'].T/np.sqrt((x*x).mean(1,keepdims=True)+float(col['eps']))
        scores=np.stack([np.logaddexp.reduce(u[:,np.isin(col['tokens'],ids)],axis=1) for ids in q['design']['choices']],1)
        return scores-scores.mean(1,keepdims=True)
    for j in range(0,len(goal),64):
        ix=slice(j,j+64);x=audit.bits(h[ix,0]).astype(float)
        pred=decode(x+dz[ix,None]*col['down'])-decode(x)
        need(abs(pred-v['column'][ix]).max()<1.e-9,'column')
    rep=read(rd.D/'conclusion.json');shape=read(sep.D/'conclusion.json')
    rows=q['cases'];x=raw[:,0];x-=x.mean(1,keepdims=True)
    delta=(x[::2]-x[1::2]).reshape(-1,4,11)
    folds=read(sep.D/'folds.json')
    for group,mask in fc.masks(rows).items():
        sel=np.repeat(mask,8)
        for k in ['column','post','roll','old','white','final']:
            R=1-((goal[sel]-v[k][sel])**2).sum()/(goal[sel]**2).sum()
            need(abs(rep[group][k]['R'][0]-R)<1e-9,'readout score')
        for key,idx in [('order',1),('name',2),('both',3)]:
            y=delta[mask];guess=y[:,np.arange(4)^idx]
            R=1-((y-guess)**2).sum()/(y*y).sum()
            need(abs(R-shape[group]['x'][key]['raw'][0])<1e-9,'transfer')
        means=np.stack([delta[folds[i]].mean(0) for i in np.where(mask)[0]])
        need(abs(1-((y-means)**2).sum()/(y*y).sum()-shape[group]['x']['mean'][0])<1e-9,'role')
    return len(dz)
@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20)
    stages={m.ROOT.name:audit.stage(m) for m in [inv,nat,fc,c,sep,rd]}
    report=dict(local_only=True,stages=stages,code=file_sha(HERE/'p4476_verify.py'),previous=inv.REF,source=file_sha(inv.nh.F),
        size=sum(v['bytes'] for v in stages.values()),data=material(),natural=decisions(),refits=recheck(),
        intervention_decisions=check_interventions(),direct=readback())
    out=BASE/'verification.json'
    if not out.exists():save(out,report)
    need(report==read(out),'manifest')
    print('verified',file_sha(out))
if __name__=='__main__':main()
