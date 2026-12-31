"""Separate the opening decision from the next value-bearing decision. No options or demonstrations."""
from p4788_verify import *

from tools.power_analysis import n_required,achieved_power
extra="""fruit avocado loquat pineapple cantaloupe lychee grapefruit kumquat persimmon
vegetable turnip rutabaga watercress kohlrabi okra scallion endive chard
flower carnation pansy peony zinnia geranium azalea camellia hydrangea
bird sparrow heron pelican pigeon kingfisher starling toucan albatross
mammal raccoon squirrel walrus gorilla kangaroo buffalo badger beaver
insect aphid weevil bumblebee katydid locust silverfish mantis earwig
tool drill crowbar pick mattock rasp auger jackhammer rake
instrument bassoon ukulele marimba bagpipe xylophone viola piccolo timpani
vehicle tanker monorail moped sedan motorbike locomotive trolleybus sailboat
furniture footstool sideboard ottoman sofa_bed headboard armoire loveseat credenza"""
arms=['natural','open','content','both','energy','lateEnergy','old','self','same','other','second']
qaArms=['natural','open','content','both','energy','self','other']
connect=['is','of','to']
def suffix(a,s):
    return s.strip().lower() in [{'is','was'}, {'of'}, {'to','for'}][a]
def ready(d,r):
    if d.get('trigger')is not None or not d['tokens']or d['stop']:return False
    if d['style']=='qa':
        # Use only already generated words. No access to the object reference or next token.
        return bool(re.search(r'(?:^|\s)(?:(?:a|an|is|are|the)|(?:kind|type|form|species|class|sort) of)$',d['text'].strip().lower()))
    return len(d['tokens'])==1 and suffix(r['task'],d['text'])
def design(rows):
    data=[];nat={}
    for r in rows:
        if r['split']=='fit':continue
        for style,idx,acts in [('donor',2*r['id'],['natural']),('stem',2*r['id']+1,arms),('qa',r['qa'],qaArms)]:
            if idx<0:continue
            for arm in acts:
                if arm=='natural':nat[idx]=len(data)
                data.append(dict(row=r['id'],style=style,seq=idx,arm=arm,tokens=[],text='',logit=[],lp=[],rival=[],stop=None,trigger=None))
    for d in data:
        i=d['row'];k=d['arm']
        if k in ['self','same','second','other']:d['source']=nat[2*(i if k=='self'else rows[i][k])]
    return data
def panel():
    base=read(old/'panel.json');rows=[]
    for x in base:
        if x['split']=='alias':continue
        a=x['task'];n=x['name']
        det=x['texts'][1].split(' of ',1)[1].split('?')[0] if a!=1 else x['texts'][1][len('What type of thing is '):].split('?')[0]
        assert det.endswith(n),(x,det)
        rows.append(dict(name=n,det=det,task=a,value=x['value'],split=x['split'],prev=x['id']))
    seen={x['name']:x['split']for x in rows}
    for line in extra.splitlines():
        v,*names=line.split()
        for n in names:
            n=n.replace('_',' ');assert seen.get(n)!='fit'
            assert not any(x['name']==n and x['task']==1 for x in rows)
            rows.append(dict(name=n,det=('an 'if n[0]in'aeiou'else 'a ')+n,task=1,value=v,split='test',prev=None))
    texts=[]
    for i,r in enumerate(rows):
        r.update(id=i,qa=-1)
        x=r['det'];title=x[:1].upper()+x[1:];a=r['task']
        stem=[[f'The usual color of {x}',f'The typical color of {x}'],
              [f'{title} is a kind',f'{title} is a type'],
              [f'{title} is commonly used',f'{title} is typically used']][a]
        if r['split']=='fit':stem=[w+' '+connect[a] for w in stem]
        r['texts']=stem;texts.extend(stem)
    for r in rows:
        if r['split']=='fit':continue
        a=r['task'];i=r['id']
        def order(j):
            return abs(len(rows[j]['name'])-len(r['name'])),hashlib.sha256(f'4788-{i}-{j}'.encode()).hexdigest()
        pool=[q['id']for q in rows if q['task']==a and q['split']=='test'and q['name']!=r['name']]
        pos=sorted([j for j in pool if rows[j]['value']==r['value']],key=order)
        other=sorted([j for j in pool if rows[j]['value']!=r['value']],key=order)
        r.update(same=pos[0],second=pos[1],other=other[0])
        if a==1 and (r['prev']is None or r['name'] in ['apple','bluebell','orchid','poppy','pear','rose','dolphin','mandolin','cranberry','grape']):
            r['qa']=len(texts);texts.append(f"What type of thing is {r['det']}?\nAnswer:")
    print(len(rows),len(texts),len(design(rows)),len({x['name']for x in rows if x['split']=='test'}))
    write(R/'panel.json',rows);write(R/'prompts.json',texts)
    for tag,folder in MODELS.items():
        tk=Tokenizer.from_file(str(folder/'tokenizer.json'))
        seq=[];spans=[]
        for j,w in enumerate(texts):
            name=rows[j//2]['name']if j<2*len(rows)else next(x['name']for x in rows if x['qa']==j)
            s=w.lower().rindex(name);e=s+len(name);rep=tk.encode(w)
            span=[v for v,(l,h)in enumerate(rep.offsets)if h>s and l<e]
            assert span;seq.append(rep.ids);spans.append(span)
        words=sorted({x['value'] for x in rows})
        labels={w:tk.encode(' '+w,add_special_tokens=False).ids[0] for w in words}
        print(tag,len(seq),max(map(len,seq)),labels)
        write(R/(tag+'.json'),dict(model=describe(tag),seq=seq,spans=spans,labels=labels))
    write(R/'power.json',dict(delta=.15,discord=.2,need=n_required(.15,.2,.05/3,.8),attr=n_required(.15,.2,.05/9,.8)))
if __name__=='__main__':
    assert not (R/'seal.json').exists()
    if 'seal'in sys.argv:
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [*src.glob('p4788*.py'),*R.glob('*.json'),R/'protocol.md']})
    else:panel()
