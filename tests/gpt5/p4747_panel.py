"""P4747 local-only. Reuse paired name groups, add independent prompts and calibration."""
from p4746_panel import *
prev=R;R=P/'p4747';N=3072
def panel():
    rows=list(csv.DictReader(US.open(encoding='utf8')))
    freq=Counter(x['common_name'].strip().casefold()for x in rows)
    items=[];used=set()
    for i,x in enumerate(rows,2):
        a=' '.join(x['scientific_name'].split()[:2]);b=x['common_name'].strip()
        f=x['Flower Color'].lower();s=x['Bloom Period'].lower().split(' ')[-1]
        if x['rank']!='Species'or f not in vocab[:11] or s not in vocab[11:]or freq[b.casefold()]!=1:continue
        if not b or not b.isascii()or not re.fullmatch('[A-Z][a-z]+ [a-z-]+',a):continue
        if {a.casefold(),b.casefold()}&used or any(re.search(r'\b'+c+r'\b',b.lower())for c in vocab+['autumn','gray','grey','gold','scarlet','violet']):continue
        used.update([a.casefold(),b.casefold()])
        items.append(dict(names=[a,b],id=i,family=x['family'],color=vocab.index(f),season=vocab.index(s),bloom=x['Bloom Period']))
    return items
def encode(tag,items):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    cols=[tok.encode(' '+c,add_special_tokens=False).ids for c in vocab]
    assert all(len(c)==1 for c in cols)
    templates=[('Plant: ','\nIts flowers are usually','\nIts flowering season is'),('Species: ','\nThe usual flower color is','\nIt typically blooms in')]
    prompts=[]
    for test,(pre,cf,sf)in enumerate(templates):
        for attr,suf in [('color',cf),('season',sf)]:
            for i,r in enumerate(items):
                for form,name in enumerate(r['names']):
                    text=pre+name+suf;t=tok.encode(text)
                    Npos=[j for j,(a,b)in enumerate(t.offsets)if b>len(pre)and a<len(pre)+len(name)]
                    assert Npos and Npos[-1]<len(t.ids)-1
                    prompts.append(dict(text=text,name=name,group=i,form=form,ids=t.ids,N=Npos,gold=r[attr],q=attr,test=test))
    return dict(model=describe(tag),cols=cols,rows=prompts,windows=windows[tag])
if __name__=='__main__':
    check_write(R,16<<30);assert not(R/'panel.json').exists()
    items=panel();print(len(items),Counter(r['season'] for r in items))
    write(R/'panel.json',items)
    for tag in MODELS:
        doc=encode(tag,items);print(tag,len(doc['rows']),max(len(r['ids'])for r in doc['rows']))
        write(R/(tag+'.json'),doc)
