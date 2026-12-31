"""Select across-object native units only on legacy discovery rows. Independent wording and dual-attribute controls."""
from p4792_verify import *
from tools.power_analysis import n_required
from p4788_judge import matches
# typical, noisy. No labels are shown to the model.
dual="""school bus|a school bus|yellow|transport
ambulance|an ambulance|white|transport
taxi|a taxi|yellow|transport
chalk stick|a chalk stick|white|write
charcoal|charcoal|black|write
ink|ink|black|write
saucepan|a saucepan|gray|cook
wok|a wok|black|cook
skillet|a skillet|black|cook
soap|soap|white|clean
bread knife|a bread knife|gray|cut
cleaver|a cleaver|gray|cut
scalpel|a scalpel|gray|cut
wooden bench|a wooden bench|brown|sit
park bench|a park bench|brown|sit
leather armchair|a leather armchair|brown|sit
filing cabinet|a filing cabinet|gray|store
wooden chest|a wooden chest|brown|store
paper bag|a paper bag|brown|store
cast iron pan|a cast iron pan|black|cook
kitchen sponge|a kitchen sponge|yellow|clean
bar of soap|a bar of soap|white|clean
moving van|a moving van|white|transport
delivery van|a delivery van|white|transport
school chalk|school chalk|white|write
kitchen knife|a kitchen knife|gray|cut
surgical blade|a surgical blade|gray|cut
taxicab|a taxicab|yellow|transport
police van|a police van|white|transport
garbage bag|a garbage bag|black|store
bamboo chair|a bamboo chair|brown|sit
metal ruler|a metal ruler|gray|measure
wooden yardstick|a wooden yardstick|brown|measure
excavating machine|an excavating machine|yellow|dig
mini excavator|a mini excavator|yellow|dig
oil lantern|an oil lantern|gray|light"""

def words():
    d=read(old/'panel.json');r={}
    for x in d:
        if x['split']=='test'and x['task']!=1:r[x['name'],x['task']]=dict(name=x['name'],det=x['det'],task=x['task'],value=x['value'],old=x['id'])
    for line in dual.splitlines():
        name,det,c,u=line.split('|')
        for a,v in [(0,c),(2,u)]:
            if (name,a)in r:assert r[name,a]['value']==v
            else:r[name,a]=dict(name=name,det=det,task=a,value=v,old=-1)
    for i,x in enumerate(r.values()):x['id']=i
    rows=list(r.values())
    for x in rows:
        a=x['task'];n=x['name'];pool=[v for v in rows if v['task']==a and v['name']!=n]
        def key(y):
            return (bool(set(y['name'].split())&set(n.split())),abs(len(n)-len(y['name'])),hashlib.sha256((n+'|'+y['name']).encode()).hexdigest())
        x['same']=min((v for v in pool if v['value']==x['value']),key=key)['id']
        x['other']=min((v for v in pool if v['value']!=x['value']),key=key)['id']
        x['cross']=r.get((n,2-a),{}).get('id',-1)
    return rows
arms=['natural','off','control','paraphrase','same','other','cross']
def design(rows):
    out=[]
    for r in rows:
        for form in range(2):
            i=2*r['id']+form
            for arm in arms:
                if arm=='cross'and r['cross']<0:continue
                j=dict(paraphrase=i^1,same=r['same']*2+form,other=r['other']*2+form).get(arm,i)
                out.append(dict(seq=i,source=j,row=r['id'],arm=arm,tokens=[],logit=[],lp=[],rival=[],text='',stop=None))
    return out
def groups(tag,rows):
    # Reliable positive contribution to within-attribute value contrast in BOTH templates.
    m=np.load(old/tag/'lock.npz');d=read(old/'panel.json');fit=[d[j]for j in m['fit']]
    z=m['zfit'].astype(float);readout=m['read'].astype(float)
    selected={};ranking=[];rms=m['rms']
    for value in sorted(set(x['value'] for x in rows)):
        mask=np.array([x['value']==value for x in fit]);task=next(x['task']for x in fit if x['value']==value)
        rest=np.array([x['value']!=value and x['task']==task for x in fit])
        assert mask.sum()==4
        effect=(z[mask]-z[rest].mean(0))*readout[mask,None]
        score=effect.mean(0).min(0)
        ids=np.argsort(-score)[:32];assert score[ids].min()>0
        selected[value]=dict(units=ids.tolist(),fit=[x['name']for x in fit if x['value']==value],task=task,score=score[ids].tolist(),positive=(effect[:,:,ids]>0).sum((0,1)).tolist())
        ranking.append(score)
    used=set(j for x in selected.values()for j in x['units'])
    for v,x in selected.items():
        c=[]
        for j in x['units']:c.append(next(int(i)for i in np.argsort(abs(rms-rms[j]))if i not in used and i not in c))
        x['ctrl']=c
    np.save(R/(tag+'_discovery.npy'),np.stack(ranking))
    return selected
def build():
    check_write(R,12<<30);assert not (R/'seal.json').exists()
    rows=words();write(R/'panel.json',rows)
    print(len(rows),len(design(rows)),collections.Counter((x['task'],x['old']>=0)for x in rows))
    for tag,path in MODELS.items():
        doc=read(old/(tag+'.json'));assert doc['model']==describe(tag)
        tk=Tokenizer.from_file(str(path/'tokenizer.json'));seq=[];spans=[];meta=[]
        pre={y['row']:y for y in read(old/tag/'outputs.json')if y['style']=='stem'and y['arm']=='natural'}
        for x in rows:
            a=x['task'];name=x['name'];det=x['det'];cap=det[0].upper()+det[1:]
            plural=name in ['peas','shears','pruning shears']
            verb='are' if plural else 'is'
            for f in [0,1]:
                if a==0:prompt=[f'The typical color of {det} is',f'In terms of color, {det} {verb} usually'][f]
                else:prompt=[f'People often use {det} to',f'{cap} {verb} commonly used for'][f]
                prefix=[];orig=None
                if not f and x['old']>=0:
                    y=pre[x['old']];q=tk.decode(y['tokens'][:1]).strip()
                    if q in (['is','was'] if not a else ['to','for']):
                        orig=y['seq'];prompt=readtexts[orig];prefix=y['tokens'][:1]
                rep=tk.encode(prompt)
                if orig is not None:assert doc['seq'][orig]==rep.ids
                s=prompt.lower().rindex(name);span=[k for k,(l,h) in enumerate(rep.offsets)if l<s+len(name) and h>s]
                assert span
                seq.append(rep.ids+prefix);spans.append(span)
                meta.append(dict(prompt=prompt,prefix=prefix,history=tk.decode(prefix),original=orig))
        g=groups(tag,rows)
        print(tag,len(seq),max(map(len,seq)),sum(bool(v['prefix'])for v in meta),len(set(k for v in g.values()for k in v['units'])))
        write(R/(tag+'.json'),dict(model=doc['model'],seq=seq,spans=spans,labels=doc['labels'],meta=meta,groups=g))
    write(R/'power.json',dict(minimum=n_required(.15,.2,.05/6,.8),delta=.15,discordance=.2))
if __name__=='__main__':
    if 'seal'in sys.argv:
        assert not (R/'seal.json').exists();write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in [*src.glob('p4792*.py'),*R.glob('*.json'),*R.glob('*.npy'),R/'protocol.md']})
    else:
        readtexts=read(old/'prompts.json');assert sha(old/'prompts.json')==read(old/'final.json')['sha256'][str((old/'prompts.json').relative_to(ROOT))]
        build()
