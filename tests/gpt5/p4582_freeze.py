"""Select by source criteria only, keep an unopened genus reserve and commit before forward."""
from p4582_quick import *
import hashlib
def freeze():
    need(not PANEL.exists(),'frozen')
    x,extra=candidates()
    def order(v):return hashlib.sha256(('4582/'+v).encode()).hexdigest()
    reserve=sorted({a['genus']for a,c in x if not a['old'] and int(order(a['genus'])[:8],16)%5==0})
    reserve=sorted(set(reserve)|{a['genus']for a in extra if not a['old'] and int(order(a['genus'])[:8],16)%5==0})
    extra.sort(key=lambda a:(a['gold'],len(a['token'][0]),a['id']))
    keep=[p for p in x if p[0]['genus']not in reserve]
    keep.sort(key=lambda p:order(p[0]['id']))
    keep=keep[:400]
    pairCount=len(keep)
    add=[a for a in extra if a['genus']not in reserve]
    keep.extend([[i,j]for i,j in zip(add[::2],add[1::2])])
    # A full batch = two plants x two names x two frames.
    plants=[t for p in keep for t in p]
    rows=[]
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    for i,z in enumerate(plants):
        for j,u in enumerate(z['token']):
            for f,(pre,post)in enumerate(zip(PREF,POST)):
                text=pre+z['names'][j]+post
                ids=tok.encode(text).ids
                start=len(tok.encode(pre).ids);end=start+len(u)
                need(ids[start:end]==u and end+7==len(ids) and len(ids)<64,'position')
                rows.append(dict(ids=ids,pos=[0,0,0,0,start,end-1,end,end+6],plant=i,form=j,frame=f))
    need(len(rows)>=80 and len(set(z['id']for z in plants))==len(plants),'size')
    stats=dict(pairs=pairCount,species=len(plants),same=sum(a['gold']==c['gold'] for a,c in keep[:pairCount]),
        novelGenusSpecies=sum(not a['old'] for a in plants),genera=len(set(a['genus']for a in plants)),
        families=len(set(a['family'] for a in plants)),reserveSpecies=2*sum(p[0]['genus']in reserve for p in x)+sum(a['genus']in reserve for a in extra),
        strongSpecies=sum(a['strong'] for a in plants),pieces=int(valid(rows).sum()))
    print(stats)
    save(PANEL,dict(stats=stats,source=sha(SOURCE),screen=sha(R82/'quick.json'),plants=plants,rows=rows,prefix=PREF,suffix=POST,
        reserveRule='All eligible new genera with SHA256(4582/+genus) first 32 bits divisible by 5 held unopened. No model calls. IDs hash only.',
        reserve=order('|'.join(sorted(a['id']for a in [*[z for p in x for z in p],*extra] if a['genus']in reserve))),
        limits='Reused public source catalogue P4535, not new species to pretraining. Fresh relative to listed prompt/name screens and old panels. Cannot exclude unindexed archives, spellings, bare token arrays. P4535 ok single hue without marked part/alias conflicts, strong flagged separately. Blind by time order, no independent custodian.'))
if __name__=='__main__':freeze()
