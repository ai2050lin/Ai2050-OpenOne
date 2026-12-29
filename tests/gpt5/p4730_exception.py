"""Catalogue coverage outside the dual-name subset, with original evidence references."""
from p4730_identity import *
check_write(R,1<<28)
pool=collections.defaultdict(dict);evidence={}
for i,x in enumerate(csv.DictReader(case.open(encoding='utf-8-sig')),2):
    if x['ok']=='True'and x['altConflict']=='False' and x['partConflict']=='False'and x['color']in colors:
        pool[x['genus']][i]=x['color']
        evidence[i]=[x['taxon'],x['code'],x['tables'],json.loads(x['evidence'])]
def support(ids):
    valid=[]
    for i in ids:
        u=screen[i];m=pool[u['n'].split()[0]]
        assert m[u['id']]==u['gold']
        c=collections.Counter(v for j,v in m.items() if j!=u['id'])
        lab,v=c.most_common(1)[0]
        if lab!=u['gold'] and sum(c.values())>=3 and v*3>=2*sum(c.values()):valid.append(i)
    return valid
wide=support(majority())
out=dict(broad=wide)
for key in [*MODELS,'qwen_glm_llama']:
    if key in MODELS:
        if not (R/key/'identity.json').exists():continue
        verdict=read(R/key/'identity.json')
    else:
        if not (R/'joint.json').exists():continue
        verdict=read(R/'joint.json')[key]
    rows=[]
    for i,j in verdict['examples']:
        u=screen[i];g=u['n'].split()[0]
        m=pool[g]
        c=collections.Counter(v for k,v in m.items() if k!=u['id'])
        lab,v=c.most_common(1)[0]
        rows.append(dict(indices=[i,j],target=u,neighbor=screen[j],broad_counts=c,
             corroborated=i in wide and lab==screen[j]['gold'],evidence=[evidence[u['id']],evidence[screen[j]['id']]]))
    out[key]=rows
    print(key,len(rows),len({q['target']['id']for q in rows if q['corroborated']}))
write(R/'exceptions.json',out)
print('broad',len(wide))
