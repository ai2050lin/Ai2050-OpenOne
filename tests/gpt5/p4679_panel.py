"""Natural typical-colour probes and controlled reversible material compositions."""
from p4678_panel import *
B=P/'p4679'
items="""fresh longan/鲜龙眼/brown/white
fresh durian/鲜榴莲/green/yellow
ripe jackfruit/成熟菠萝蜜/green/yellow
ripe pomelo/成熟柚子/yellow/white
ripe quince/成熟榅桲/yellow/white
ripe jujube/成熟鲜枣/red/white
ripe mamey sapote/成熟马米果/brown/orange
fresh salak/鲜蛇皮果/brown/white
ripe cherimoya/成熟毛叶番荔枝/green/white
fresh feijoa/鲜菲油果/green/white
ripe tamarind pod/成熟罗望子荚/brown/brown
ripe chokeberry/成熟腺肋花楸果/black/purple
sweet chestnut in shell/带壳甜栗/brown/yellow
whole peanut in shell/带壳花生/brown/white
uncracked pecan/带壳碧根果/brown/brown
uncracked Brazil nut/带壳巴西坚果/brown/white
whole rutabaga/整颗芜菁甘蓝/purple/yellow
fresh horseradish root/鲜辣根/brown/white
whole celery root/整颗根芹/brown/white
whole burdock root/整根牛蒡/brown/white
fresh bamboo shoot with husk/带壳鲜竹笋/brown/white
unpeeled garlic clove/带皮蒜瓣/white/white
radicchio head/整颗菊苣/purple/white
iceberg lettuce head/整颗结球生菜/green/white
matcha mochi with bean paste/抹茶豆沙麻薯/green/brown
milk chocolate coated almond/牛奶巧克力裹杏仁/brown/white
marshmallow with chocolate filling/巧克力夹心棉花糖/white/brown
strawberry filled mochi/草莓大福/white/red
whole butter croissant/整只黄油可颂/brown/yellow
baked sourdough pretzel/烤酸面碱水结/brown/white
coconut truffle with chocolate center/椰蓉巧克力夹心球/white/brown
chocolate truffle with cream filling/奶油夹心巧克力球/brown/white
plain tofu block/原味豆腐块/white/white
plain rice cake/原味米糕/white/white
plain yogurt cube/原味酸奶冰块/white/white
plain butter cube/黄油方块/yellow/yellow
solid gold ingot/纯金锭/yellow/yellow
solid silver ingot/纯银锭/gray/gray
solid graphite rod/实心石墨棒/gray/gray
solid cast iron sphere/实心铸铁球/gray/gray
block of obsidian/黑曜石块/black/black
solid anthracite lump/无烟煤块/black/black
block of alabaster/雪花石膏块/white/white
solid block of jadeite/整块翡翠/green/green
solid block of milk chocolate/实心牛奶巧克力块/brown/brown
solid caramel candy/实心焦糖糖果/brown/brown
plain matcha gelatin cube/纯抹茶冻块/green/green
solid block of beeswax/天然蜂蜡块/yellow/yellow"""
reversals="""coal/black/salt/white
chocolate/brown/marshmallow/white
spinach/green/beetroot/red
turmeric/yellow/charcoal/black
paprika/red/flour/white
carrot/orange/parsley/green
cocoa/brown/matcha/green
lemon peel/yellow/raspberry/red
sesame paste/brown/coconut flakes/white
broccoli/green/pumpkin/orange
blueberry/purple/banana/yellow
tomato/red/cauliflower/white"""

def frames(train):
    for f in range(4):
        for i in range(2):
            a,b=['the color of the '+p for p in ('exterior','interior')[::1-2*(i^(f%2))]]
            if f<2:
                X,Y=(a,b) if not f else (b,a)
                yes,no=('what is '+X,'without considering '+Y) if train else ('please give '+X,'please skip '+Y)
                left,right=(yes,no) if not f else (no,yes)
                text=left.capitalize()+', '+right+('?' if train else '.')
            else:
                select=['first','second'][f%2]
                text=(f'Consider {a} and {b}. Report the {select} one.' if train else
                      f'Between {a} and {b}, give only the {select} color.')
            yield f,i,text+' Answer:'

def make():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    prev=read(P/'p4678/panel.json')
    used={n.lower() for r in prev['train']+prev['test']+read(P/'p4671/panel.json')+read(P/'p4672/panel.json') for n in r['names']}
    test=[]
    for j,line in enumerate(items.splitlines()):
        en,zh,x,y=line.split('/')
        assert not used.intersection((en.lower(),zh)),(en,zh)
        test.append(dict(names=[en,zh],outer=colors.index(x),inner=colors.index(y),group=j//2,kind='real'))
    for j,line in enumerate(reversals.splitlines()):
        a,x,b,y=line.split('/')
        for outer,inner,l,r in [(a,b,x,y),(b,a,y,x),(a,a,x,x),(b,b,y,y)]:
            test.append(dict(names=[f'ball with a coating of {outer} and a core of {inner}'],outer=colors.index(l),inner=colors.index(r),group=24+j,kind='material'))
    panel=dict(train=prev['train'],test=test)
    write(B/'panel.json',panel)
    for tag,folder in zip(models,[Q,G]):
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        pre='Record:\n'
        start=len(tok.encode(pre).ids)
        for split,group in panel.items():
            names=[n for r in group for n in r['names']]
            widths=[len(tok.encode(pre+n).ids)-start for n in names]
            rows=[]
            for ix,name in enumerate(names+['Unknown'+' item'*j for j in range(max(widths))]):
                head=tok.encode(pre+name).ids
                e=len(head)
                assert head[:start]==tok.encode(pre).ids
                if ix>=len(names):assert e-start==ix-len(names)+1
                for f,i,q in frames(split=='train'):
                    text=pre+name+'\n'+q
                    tokens=tok.encode(text)
                    ids=tokens.ids
                    pos=[k for k in range(e,len(ids)) if tok.decode([ids[k]]).strip() in ('exterior','interior')]
                    assert ids[:e]==head and len(pos)==2,(tokens.tokens,pos)
                    u,v=pos
                    assert ids[u-4:u]==ids[v-4:v] and ids[u]!=ids[v]
                    rows.append(dict(i=ix,frame=f,inner=i,text=text,start=start,end=e,slots=pos,ids=ids))
                    if i:
                        assert [j for j,(m,n) in enumerate(zip(rows[-2]['ids'],ids,strict=True)) if m!=n]==pos
                assert len({len(r['ids']) for r in rows[-8:-4]})==1
                assert len({len(r['ids']) for r in rows[-4:]})==1
            print(tag,split,len(rows),max(widths),[(r['slots'],len(r['ids'])) for r in rows[:8:2]])
            write(B/f'{tag}_{split}.json',rows)
def freeze():
    assert not (B/'seal.json').exists()
    old.verify(B/'verified.json')
    fs=[B/'protocol.md',*B.glob('*.json'),code/'p4679_panel.py',code/'p4679_run.py',code/'p4678_run.py',
        *[ROOT/f for f in read(P/'p4678/seal.json') if f.endswith(('.py','operations.npz'))]]
    write(B/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in fs})
if __name__=='__main__':
    freeze() if sys.argv[1:] else make()
