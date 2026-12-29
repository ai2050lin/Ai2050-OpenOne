"""Identity and color calibration with counterbalanced slot, label and question."""
from p4714_panel import *
p14=R
R=P/'p4715'
N=80
pool='''banana coal lemon snow lime sky orange cherry grass fire blood milk egg coffee ocean chocolate leaf tomato apple carrot grape strawberry sun moon water sand honey gold rose cloud frog pepper cheese bread rice corn butter ice salt sugar tea cream cotton bear crow raven swan shark tiger lion elephant flamingo panda duck pumpkin peach coconut olive broccoli cucumber avocado onion potato garlic bean pea spinach mint lettuce cabbage mustard mushroom pepper peanut strawberry watermelon pineapple raspberry coconut plum blueberry pear corn wheat oat melon chicken fish beef pork meat tuna salmon wine juice beer beer soda cola cocoa tea spice sauce soup pasta cake toast cookie pie coffee chocolate jam jelly egg yolk butter cream powder syrup candy gum paper glass metal brick stone steel iron copper silver bronze aluminum plastic wood charcoal marble concrete clay chalk leather silk wool rubber denim fur velvet amber pearl diamond crystal jade ivory sapphire emerald ruby coal dirt mud soil rock gravel dust ash smoke flame lava sunset dawn rain fog storm lightning cloud sand beach forest river sea lake pond mountain hill desert garden tree moss pine bamboo oak rose flower lily cherry tulip bark stem roots branch palm weed bush plant grass seed hay petal orchid daisy leaf fern hair skin nail tongue eye lip teeth tooth bone heart liver brain tongue blood feather wing shell tail horn paw beak nose rabbit mouse horse cow sheep deer goat buffalo bird bat owl pig fox wolf monkey rat cat dog zebra giraffe duck goose penguin dolphin whale shrimp salmon crab lobster turtle bee butterfly spider snake ant dragon beetle worm fly insect seal chicken parrot eagle bird crow dove peacock hen sparrow turkey robin pigeon hawk shark snowman taxi bus truck train car van bike bicycle boat ship plane bus wheel tire road street traffic signal sign cone gate fence floor wall ceiling roof door window bridge building house chair table desk bed lamp sofa couch carpet shelf book phone computer camera screen keyboard pencil pen ink chalk notebook box bag boot hat glove dress jeans shoe shirt jacket coat scarf skirt sock towel sheet blanket rope thread ball bat ring chain button bottle cup plate bowl spoon fork knife pot pan watch key coin bell helmet vest knife sword battery diamond flag boots umbrella candle mirror pipe tire shoe marker balloon star screen disk brush paint suit carpet uniform curtain tie table shirt violin piano guitar map bottle cap oil petrol gas fuel soap tooth toothpaste shampoo toilet bowl oven clock tape brick block rod bar rope yarn thread glue wire hammer nail lock brush towel straw bed shell shell poison chalk lava cloud bronze desert coffee fog smoke water ash tree earth planet ocean river glacier fire sun coral moon planet earth satellite space night shadow light star sky air rainbow ruby fur gravel mask curtain drum trumpet boat match wheel orange bark wood forest sea yolk egg rose tea leaf coffee wine ink'''
anchors=[['snow','grass'],['milk','tomato'],['sky','chocolate'],['lemon','ash']]
def groups15():
    tok=[Tokenizer.from_file(str(p/'tokenizer.json')) for p in MODELS.values()]
    excl=set(sum(anchors,[])+colors+['gold','silver','bronze','amber','ivory','lime','peach','olive','boots','teeth','rainbow','banana','coal'])
    words=[w for w in dict.fromkeys(pool.split()) if w not in excl and all(len(t.encode(' '+w,add_special_tokens=False).ids)==1 for t in tok)]
    a=np.random.default_rng(4715).permutation(words)[:4*N-2].reshape(-1,2).tolist()
    return a[:N]+[['banana','coal']]+a[N:]+anchors
def panel15(tag,gs):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def row(text):return dict(text=text,ids=tok.encode(text).ids)
    def one(w):
        x=tok.encode(' '+w,add_special_tokens=False).ids
        assert len(x)==1
        return x[0]
    ids=[[one(w)for w in pair]for pair in gs]
    assert len(set(sum(ids,[])))==2*len(gs)
    main=[];ctrl=[];single=[]
    for g,pair in enumerate(gs):
        if g<2*N:
            for w in pair:
                single.extend([row(f'The typical color of the {w} is'),row(f'The usual color of the {w} is')])
        for rev,swap,q in product(range(2),repeat=3):
            a,b=pair[::1-2*rev];x,y=('AB','BA')[swap]
            stem=f'Object {x}: {a}. Object {y}: {b}. The '
            letter='AB'[q];slot=swap^q;target=rev^slot
            loc=['first','second'][slot]
            obj=f'object {letter}'
            m=dict(g=g,rev=rev,swap=swap,q=q,target=target)
            it=dict(**m,**row(stem+'typical color of '+obj+' is'))
            z=it['ids']
            assert len(z)==17+{'qwen':0,'glm':2,'llama':1}[tag] and z[-14]==one(a) and z[-9]==one(b) and z[-2]==one(letter)
            main.append(it)
            if g<2*N:
                for key,tail in [('direct','typical color of the '+pair[target]),('name','name of '+obj),
                                 ('ordinal','typical color of the '+loc+' object'),('ordName','name of the '+loc+' object')]:
                    ctrl.append(dict(**m,key=key,**row(stem+tail+' is')))
    for i,v in enumerate(main):
        for bit,expected in [(1,[-2]),(2,[-16,-11]),(4,[-14,-9])]:
            assert [j-len(z)for j,(l,r)in enumerate(zip(v['ids'],main[i^bit]['ids']))if l!=r]==expected
            assert v['target']!=main[i^bit]['target']
    return dict(model=describe(tag),colors=read(p14/f'{tag}.json')['colors'],main=main,ctrl=ctrl,single=single,objects=ids)
if __name__=='__main__':
    check_write(R,4<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    gs=groups15();assert len(gs)==2*N+4
    write(R/'groups.json',gs)
    for tag in MODELS:
        d=panel15(tag,gs);write(R/f'{tag}.json',d)
        print(tag,d['main'][N*8],len(d['ctrl']),max(len(r['ids'])for r in d['ctrl']))
