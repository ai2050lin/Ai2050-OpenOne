"""Offline input-only history screen. Never inspect held target activations here."""
from p4582_dev import *
import csv,subprocess,re
from collections import Counter,defaultdict
SOURCE=P/'p4535/sources/local/cases.csv'
PANEL=R82/'panel.json'
PREF=['Botanical survey record. Examine the flowers of this species.\nTaxon\n','Botanical survey record. Examine the leaves of this species.\nTaxon\n']
POST=['\nUsual flower color: "','\nTypical blossom color: "']
HUES='black blue brown gray green orange pink purple red white yellow'.split()
def txt(s):return s.strip().lower()
def scan():
    check(SOURCE,'274071d21803b8173d088a777e0accfcf265dc29b5fca0a40b21ba0651560b64')
    check_write(P,1024**3)
    mat=list(csv.DictReader(SOURCE.open(encoding='utf-8-sig')))
    terms=set(PREF)
    for z in mat:
        terms.add(z['taxon'])
        terms.update(t for t,k,i in json.loads(z['aliases']) if len(t)>=4 and '\n'not in t)
    fn=R82/'screen.txt'
    if not fn.exists():fn.write_text('\n'.join(sorted({txt(u) for u in terms if txt(u) and '\n'not in u}|{x.split('\n')[0].lower()for x in PREF}))+'\n',encoding='utf8')
    cmd=['rg','--no-ignore','--files','tests/gpt5/result','tests/glm5/result','-g','*.json','-g','*.csv','-g','*.jsonl','-g','*.tsv']
    files=[]
    for name in subprocess.check_output(cmd).decode().splitlines():
        n=name.replace(chr(92),'/').lower()
        if '/p4582/'in n or '/upstream/'in n or '/source/' in n or '/sources/'in n:continue
        base=n.split('/')[-1]
        if re.search('question|prompt|roster|stimuli|test_input|/bank.json|/items.json|/examples.json',n) or (re.search('p4(4[6-9]|5[0-7])|flower|botan|plant|genus|species',n) and (base in ['offline_plan.json','cases.json','tokens.json','trials.json','rows.json','panel.json','material.json'] or base=='cases.csv' and re.search('native|score|causal|behavior|/trace/|/probe/|/capture/',n))):
            files.append(name)
    files+=['research/gpt5/docs/AGI_GPT5_MEMO.md','research/glm5/docs/AGI_GLM5_MEMO.md']
    hit=set()
    import time
    begin=time.monotonic()
    hits=R82/'quick.tmp'
    with hits.open('wb')as h:
        with subprocess.Popen(['rg','--no-filename','--no-line-number','--no-heading','--no-unicode','-o','-F','-f',str(fn),'-'],stdin=subprocess.PIPE,stdout=h)as rg:
            for j,name in enumerate(files):
                with open(name,'rb')as f:
                    while chunk:=f.read(2**20):rg.stdin.write(chunk.lower())
                rg.stdin.write(bytes([10]))
                if j%200==0:
                    t=time.monotonic()-begin
                    msg=f'{time.strftime("%H:%M:%S")} scan {j}/{len(files)} elapsed={t:.1f} eta={t*(len(files)-j)/(j+1):.1f}'
                    with (R82/'quick.log').open('a')as z:print(msg,file=z)
                    print(msg,flush=True)
        need(rg.returncode in [0,1],'rg')
    with hits.open(encoding='utf8',errors='replace')as source:hit.update(txt(v)for v in source)
    hits.unlink()
    need(not any(txt(x.split('\n')[0])in hit for x in PREF),'frame')
    codes={z['code']for z in jsonread(P/'p4531/material/local/questions.json')}
    codes.update(x['id'] for x in jsonread(T80.parent/'offline_plan.json')['design']['bank']['plants'])
    print(len(files),len(hit),len(codes))
    save(R82/'quick.json',dict(files=files,hits=sorted(hit),codes=sorted(codes),terms=sha(fn)))
def candidates():
    cache=jsonread(R82/'quick.json')
    hit=set(cache['hits']);codes=set(cache['codes'])
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    enc=lambda s:tok.encode(s).ids
    need(len(set(len(enc(p))for p in PREF))==1 and all(len(enc(s))==7 for s in POST),'frame')
    old={x['genus'].split('|')[-1]for x in jsonread(T80.parent/'offline_plan.json')['design']['bank']['plants']}
    group=defaultdict(list);seen=Counter()
    for z in csv.DictReader(SOURCE.open(encoding='utf-8-sig')):
        if z['ok']!='True' or z['altConflict']=='True'or z['partConflict']=='True' or z['color'] not in HUES:continue
        al=json.loads(z['aliases'])
        if z['code'] in codes or any(txt(x)in hit for x in [z['taxon']]+[s for s,_,_ in al]):continue
        for label,kind,i in al:
            if kind!='common' or label!=label.strip() or len(label)<4:continue
            names=[z['taxon'],label]
            if any(w in txt(' '.join(names))for w in HUES+['violet','grey','cream','scarlet','lavender','gold','crimson','silver']):continue
            ids=[enc(x)for x in names]
            if any(not 2<=len(n)<=11 for n in ids)or set(ids[0])&set(ids[1]):continue
            if not all(enc(p+x+s)==enc(p)+u+enc(s)for p,s in zip(PREF,POST)for x,u in zip(names,ids)):continue
            a=dict(id=z['code'],names=names,token=ids,family=z['family'],genus=z['genus'],old=z['genus']in old,gold=HUES.index(z['color']),strong=z['strong']=='True',evidence=z['evidence'],source=z['line'])
            group[(a['family'],a['genus'])].append(a);seen.update(map(tuple,ids))
    pairs=[]
    for g,items in sorted(group.items()):
        candidates=[]
        for i,a in enumerate(items):
            for j,c in enumerate(items[:i]):
                if any(seen[tuple(t)]>1 for t in a['token']+c['token']):continue
                if any(set(n)&set(k)for n,k in zip(a['token'],c['token'][::-1])):continue
                gap=[abs(len(n)-len(k))for n,k in zip(a['token'],c['token'])]
                if max(gap)>2:continue
                candidates.append(((sum(v!=0 for v in gap),sum(gap),int(a['gold']!=c['gold']),-int(a['strong'])-int(c['strong']),i,j),a,c))
        used=set()
        for cost,a,c in sorted(candidates):
            if {a['id'],c['id']}&used:continue
            used.update([a['id'],c['id']]);pairs.append([a,c])
    print('eligible',sum(map(len,group.values())),len(group),'pairs',len(pairs),'fam',len(set(a['family']for a,c in pairs)),Counter((a['gold']==c['gold'],a['old'])for a,c in pairs),Counter(sum(len(x)==len(y)for x,y in zip(a['token'],c['token']))for a,c in pairs))
    used={a['id'] for pp in pairs for a in pp}
    single=[a for v in group.values() for a in v if a['id']not in used and all(seen[tuple(t)]==1 for t in a['token'])]
    return pairs,single
if __name__=='__main__':
    if not (R82/'quick.json').exists():scan()
    candidates()
