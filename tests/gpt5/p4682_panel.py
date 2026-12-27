"""Only construct the inventory before the sealed experiment. A pair has eight rows."""
from p4680_panel import *
from pathlib import Path
prev=B
B=P/'p4682'
fresh="""marshmallow fluff/white|squid ink/black
baking soda/white|maple syrup/brown
sour cream/white|fresh spinach/green
milk powder/white|raspberry sauce/red
coconut meat/white|lemon curd/yellow
eggshell powder/white|pumpkin puree/orange
pearl/white|lapis lazuli/blue
alabaster/white|amethyst/purple
charcoal dust/black|dried turmeric/yellow
tar/black|fresh parsley/green
raven feathers/black|cherry puree/red
jet stone/black|sunflower petals/yellow
cocoa beans/brown|broccoli florets/green
coffee grounds/brown|marigold petals/orange
walnut shells/brown|paprika powder/red
cork/brown|porcelain dust/white
caramel syrup/brown|rose petals/red
tomato sauce/red|pea shoots/green
crushed cranberries/red|buttercup petals/yellow
brick dust/red|malachite/green
strawberry pulp/red|cobalt glass/blue
garnet/red|lavender petals/purple
lettuce leaves/green|corn kernels/yellow
avocado flesh/green|carrot juice/orange
jade/green|sapphire powder/blue
cucumber skin/green|grape jelly/purple
pistachio paste/green|cranberry juice/red
egg yolk powder/yellow|charred wood/black
brass/yellow|silver/gray
mandarin peel/orange|celery stalks/green
papaya flesh/orange|lapis powder/blue
clay/brown|aluminum foil/gray"""
same="""fresh cream/white|potato starch/white
sugar icing/white|skim milk/white
sea salt/white|plain yogurt/white
soft cheese/white|meringue/white
dark chocolate/brown|ground nutmeg/brown
oak bark/brown|hazelnut shells/brown
charcoal powder/black|india ink/black
fresh mint/green|basil leaves/green
kale leaves/green|wheatgrass/green
raspberries/red|tomato juice/red
sour cherries/red|pomegranate seeds/red
buttercups/yellow|sunflower pollen/yellow"""
def pairs(lines):
    return [[tuple(item.split('/')) for item in line.split('|')] for line in lines.splitlines()]
def buildsplit(train,tag,folder):
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    oldrows=read(prev/f'{tag}_test.json')['rows']
    known=materials(False)
    rows=[]
    if train:
        pairs0=[(j,g[i],g[(i+1)%4],i) for j,g in enumerate(known) for i in range(4)]
    else:
        actual=pairs(fresh+'\n'+same)
        assert len(actual)==44
        assert not {w for pair in actual for w,c in pair}&{w for g in known for w,c in g}
        pairs0=[(j,*pair,None) for j,pair in enumerate(actual)]
    for group,l,r,i in pairs0:
        for frame in (range(1) if train else range(2)):
            for switch in (0,1):
                (a,x),(b,y)=(l,r) if not switch else (r,l)
                for order in (0,1):
                    parts=['a coating of '+a,'a core of '+b]
                    name='bead with '+' and '.join(parts[::1-2*order])
                    prefix='Record:\n'+name
                    ends=len(tok.encode(prefix).ids)
                    for role in (0,1):
                        noun=['coating','core'][role]
                        tail=('What color is the {}?' if train else ['Which color best describes the {}?','What is the usual color of this {}?'][frame]).format(noun)+' Answer:'
                        text=prefix+'\n'+tail
                        enc=tok.encode(text)
                        ids=enc.ids
                        assert ids[:ends]==tok.encode(prefix).ids
                        spans=[]
                        for kind,word in zip(['coating','core'],[a,b]):
                            phrase=kind+' of '
                            lo=text.index(phrase)+len(phrase)
                            loc=[j for j,(u,v) in enumerate(enc.offsets) if u<lo+len(word) and v>lo]
                            assert loc and tok.decode([ids[j] for j in loc]).strip()==word
                            spans.append(loc)
                        if role:
                            change=[j for j,(u,v) in enumerate(zip(rows[-1]['ids'],ids,strict=True)) if u!=v]
                            assert len(change)==1
                            rows[-1]['slot']=slot=change[0]
                        priorrow=-1
                        if train:
                            m,n=i,(i+1)%4
                            if switch:m,n=n,m
                            priorrow=64*group+16*m+4*n+2*order+role
                            assert oldrows[priorrow]['ids']==ids
                        rows.append(dict(text=text,ids=ids,spans=spans,end=ends,start=len(tok.encode('Record:\n').ids),
                            slot=slot if role else None,role=role,order=order,frame=frame,group=group,prior=priorrow,
                            source=colors.index((x,y)[role]),goal=colors.index((y,x)[role])))
    for j,r in enumerate(rows):
        for u in [1,2,4]:
            o=rows[j^u]
            assert len(o['ids'])==len(r['ids']) and r['slot']==o['slot'] and o['end']==r['end']
            assert o['source']==(r['source'] if u==2 else r['goal'])
            if u!=1:
                assert r['ids'][r['end']:]==o['ids'][o['end']:] and sorted(o['ids'])==sorted(r['ids'])
    print(tag,len(rows),max(len(r['ids']) for r in rows))
    write(B/f"{tag}_{'train' if train else 'test'}.json",rows)
def prepare():
    check_write(B,14<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    for tag,d in zip(models,[Q,G]):
        for train in [True,False]:buildsplit(train,tag,d)
def seal():
    assert not (B/'seal.json').exists()
    files=[*B.glob('*json'),B/'protocol.md',code/'p4682_run.py',Path(__file__),prev/'final.json',P/'p4671/source.json',
           *[code/k for k in ['p4680_run.py','p4679_run.py','p4678_run.py','p4668_run.py','p4667_run.py','p4612_base.py','p4609_stream.py']]]
    write(B/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in files})
if __name__=='__main__':
    seal() if sys.argv[1:] else prepare()
