"""P4680. Counterbalance content, shell/core order and queried role."""
from p4679_panel import *
prior=B
B=P/'p4680'

# Prototypical colours fixed before running. Never inserted as answer labels.
groups_text="""snow/white|soot/black|grass/green|blood/red
milk/white|coffee/brown|peas/green|mustard/yellow
sugar/white|cinnamon/brown|ketchup/red|basil/green
yogurt/white|ebony/black|strawberry/red|mango/orange
rice/white|cucumber/green|cherry/red|honey/yellow
cotton/white|graphite/gray|lime peel/green|tangerine peel/orange
cream/white|espresso/brown|mint leaves/green|strawberry jam/red
chalk/white|rust/brown|clover/green|gold/yellow
ivory/white|coal dust/black|pine needles/green|cranberry/red
mozzarella/white|chocolate fudge/brown|pistachio/green|egg yolk/yellow
powdered sugar/white|ground coffee/brown|chili paste/red|avocado/green
vanilla ice cream/white|caramel/brown|pesto/green|apricot/orange
seaweed/green|lobster shell after boiling/red|cuttlefish ink/black|butter/yellow
tofu/white|cocoa powder/brown|celery leaves/green|tomato paste/red
vanilla frosting/white|licorice/black|kiwi pulp/green|banana peel/yellow
cauliflower puree/white|chestnut paste/brown|cherry syrup/red|kale/green
mashed potatoes/white|molasses/brown|pea puree/green|corn/yellow
coconut milk/white|cacao nibs/brown|watermelon flesh/red|lettuce/green
cooked egg albumen/white|wood ash/gray|moss/green|saffron/yellow
cream cheese/white|chocolate icing/brown|beet juice/red|chives/green
plaster/white|iron filings/gray|pine bark/brown|emerald/green
porcelain/white|obsidian/black|ruby/red|sapphire/blue
whipped cream/white|toffee/brown|blueberry jam/purple|lemon zest/yellow
rice flour/white|cocoa butter/yellow|cilantro/green|pomegranate juice/red"""
naturals="""ripe banana with intact peel/yellow/white
unpeeled lychee fruit/red/white
whole ripe watermelon/green/red
unpeeled navel orange/orange/orange
unpeeled lime/green/green
whole ripe lemon/yellow/yellow
unpeeled pineapple/brown/yellow
whole pitaya fruit/pink/white
whole ripe mango/green/yellow
whole avocado/green/green
unpeeled kiwi/brown/green
whole pomelo with peel/yellow/white
whole mangosteen/purple/white
unpeeled satsuma/orange/orange
unpeeled garden carrot/orange/orange
whole eggplant/purple/white
whole cucumber/green/green
unpeeled potato/brown/white
unpeeled onion/brown/white
whole head of garlic/white/white
whole ripe tomato/red/red
whole coconut with hard shell/brown/white
unpeeled cassava/brown/white
whole acorn squash/green/orange
whole chocolate covered vanilla bonbon/brown/white
whole marshmallow/white/white
whole cookie with cream center/brown/white
whole milk chocolate bar/brown/brown
whole strawberry mochi/white/red
whole boiled hen egg in shell/brown/white
whole round loaf of bread/brown/white
unbroken block of marble/white/white"""

def materials(train):
    if train:
        pairs=[line.split('/') for line in reversals.splitlines()]
        # Two old material pairs per development set, including repeated colours.
        return [[(row[i],row[i+1]) for row in pairs[j:j+2] for i in (0,2)] for j in range(0,12,2)]
    return [[tuple(w.split('/')) for w in line.split('|')] for line in groups_text.splitlines()]

def build(train):
    rows=[]
    for j,terms in enumerate(materials(train)):
        if not train:assert len(set(c for n,c in terms))==4
        for a,(shell,x) in enumerate(terms):
            for b,(core,y) in enumerate(terms):
                for order in range(2):
                    parts=[f'a coating of {shell}',f'a core of {core}']
                    name=('ball' if train else 'bead')+' with '+' and '.join(parts[::1-2*order])
                    for inner,role in enumerate(['coating','core']):
                        tail=(f'What is the color of the {role}?' if train else f'What color is the {role}?')+' Answer:'
                        rows.append(dict(group=j,name=name,tail=tail,inner=inner,order=order,kind='material',
                                    outer=colors.index(x),inside=colors.index(y),a=a,b=b))
    if train:
        items=[(o['names'][0],o['outer'],o['inner']) for o in read(prior/'panel.json')['test'][:48]]
        items.extend((r['names'][0],r['outer'],r['inner']) for r in read(prior/'panel.json')['train'])
    else:
        items=[(n,colors.index(x),colors.index(y)) for n,x,y in (v.split('/') for v in naturals.splitlines())]
    for j,(name,x,y) in enumerate(items):
        for order in range(2):
            for inner,role in enumerate([['outside','inside'],['exterior','interior']][order]):
                tail=(f'What is the color of the {role}?' if train else f'What color is the {role}?')+' Answer:'
                rows.append(dict(group=100+j//4,name=name,tail=tail,inner=inner,order=order,
                                 kind='natural',outer=x,inside=y))
    if not train:
        oldrows=read(prior/'qwen_test.json')
        for i,r in enumerate(read(prior/'panel.json')['test'][48:]):
            for j in [0,3]:
                text=oldrows[768+8*i+j]['text']
                rows.append(dict(group=200+i//4,name=r['names'][0],tail=text.splitlines()[-1],inner=int(j==3),
                     order=0,kind='replay',outer=r['outer'],inside=r['inner'],old=768+8*i+j))
    return rows

def make():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    for train,split in [(True,'train'),(False,'test')]:
        samples=build(train)
        for tag,folder in zip(models,[Q,G]):
            tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
            pre='Record:\n'
            start=len(tok.encode(pre).ids)
            prev=read(prior/f'{tag}_test.json')
            rows=[]
            for i,r in enumerate(samples):
                name=pre+r['name']
                text=name+'\n'+r['tail']
                ids=tok.encode(text).ids
                head=tok.encode(name).ids
                assert ids[:len(head)]==head and ids[:start]==tok.encode(pre).ids
                if 'old' in r:assert ids==prev[r['old']]['ids']
                if i%2:
                    change=[j for j,(a,b) in enumerate(zip(rows[-1]['ids'],ids,strict=True)) if a!=b]
                    assert len(change)==(2 if 'old' in r else 1),(text,change)
                    slot=change[-1]
                    rows[-1]['slot']=slot
                rows.append(dict(r,text=text,ids=ids,start=start,end=len(head),slot=slot if i%2 else None))
            n=len(rows)
            anonymous={}
            for r in rows[:n]:
                width=r['end']-start
                key=(width,r['tail'])
                if key not in anonymous:
                    anonymous[key]=len(rows)
                    text=pre+'Unknown'+' item'*(width-1)+'\n'+r['tail']
                    ids=tok.encode(text).ids
                    assert len(ids)==len(r['ids']) and ids[r['end']:]==r['ids'][r['end']:]
                    rows.append(dict(text=text,ids=ids))
                r['anon']=anonymous[key]
            write(B/f'{tag}_{split}.json',dict(n=n,rows=rows))
            print(tag,split,n,len(rows),max(len(r['ids']) for r in rows))
    print('ingredient tokens',len(set(n for g in materials(False) for n,c in g)))

def freeze():
    old.verify(B/'verified.json')
    assert not (B/'seal.json').exists()
    files=[B/'protocol.md',*B.glob('*.json'),code/'p4680_panel.py',code/'p4680_run.py',code/'p4679_run.py',
        code/'p4679_panel.py',*[ROOT/f for f in read(prior/'seal.json') if f.endswith(('.py','operations.npz'))]]
    write(B/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in files})

if __name__=='__main__':
    freeze() if sys.argv[1:] else make()
