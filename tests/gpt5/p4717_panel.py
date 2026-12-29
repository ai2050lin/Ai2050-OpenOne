from p4716_panel import *
p16=R
R=P/'p4717'
bank="""bear powder pond fern liver paw sheep deer turtle fly seal dove street shoe ring button helmet boots map clock shadow almond pickle sausage maize peas lamb sage salad calf camel pony leopard carp crane cricket moth lizard hare chrome brass aluminium sulfur quartz ceramic linen nylon fabric wax slate acid tin pillow pants rug vase cushion jar wallet seat lid gloves basket board belt field maple bud jaw flesh mane ear arm foot kidney cheek lung iris heel horizon cave winter land pool canyon spring valley darkness telephone television film envelope page photograph garage engine motorcycle jet rocket airplane hotel school stadium prison platform machine chimney tank cart shield statue line symbol circle torch cloth net gin whisky gel rum screw fridge stove lens gun neck album kettle tissue tap drill tyre cash note chip meal dice basketball baseball hospital bomb pizza ginger tofu cinnamon squid roll chess flare root elm twig shoulder knee chest throat hip face back shrine bullet stage fan mug tent pad badge bathroom vehicle web cover blouse band loaf string necklace crust dollar banner makeup lipstick bow quilt cigarette toe pile collar tablet vacuum grill tattoo photo stick poster room controller foil sole bead beam newspaper hoof money instrument farm eyebrow jersey cannon gym cape bun elbow ruler sandwich case lace gem log dot dish cord needle zipper ornament""".split()
def groups17():
    train=read(p16/'groups.json')
    # independent donors entirely unseen in the two previous panels
    fresh=[['tofu','tyre'],['ginger','zinc'],['sulfur','steak'],['linen','bacon']]
    gs=[['dove','shadow']]+np.random.default_rng(4717).permutation([w for w in bank if w not in ['dove','shadow']+sum(fresh,[])])[:158].reshape(-1,2).tolist()
    assert not set(sum(gs+fresh,[]))&set(sum(train+read(p15/'groups.json'),[]))
    return gs+train[-8:]+fresh
def panel17(tag,gs):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def ids(txt):return tok.encode(txt).ids
    prev=read(p16/f'{tag}.json')
    assert prev['model']==describe(tag)
    terms=sum(gs,[])
    code=[tok.encode(' '+w,add_special_tokens=False).ids for w in terms]
    assert all(len(z)==1 for z in code) and len(set(z[0]for z in code))==184
    rows=[]
    for frame in range(2):
        for i,group in enumerate(gs):
            for rev in range(2 if i<N else 1):
                a,b=group[::1-2*rev]
                for q,c in enumerate(['AB','XY'][frame]):
                    txt=(f'Object A: {a}. Object B: {b}. The typical color of object {c} is' if not frame else
                         f'Here X means {a}. Here Y means {b}. The usual color of item {c} is')
                    z=ids(txt)
                    assert len(z)==17+dict(qwen=0,glm=2,llama=1)[tag] and z[-14]==code[2*i+rev][0] and z[-9]==code[2*i+1-rev][0]
                    if q:assert [k-len(z)for k,(l,r)in enumerate(zip(z,rows[-1]['ids']))if l!=r]==[-2]
                    rows.append(dict(text=txt,ids=z,frame=frame,i=i,rev=rev,q=q))
    assert len(rows)==688
    aux=[]
    for a,b in gs[:N]:
        for w in [a,b]:
            for adj in ('typical','usual'):
                text=f'The {adj} color of the {w} is'
                aux.append(dict(text=text,ids=ids(text)))
    return dict(rows=rows,aux=aux,train=prev['train'],model=prev['model'],colors=prev['colors'])
if __name__=='__main__':
    check_write(R,5<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    gs=groups17();write(R/'groups.json',gs)
    for tag in MODELS:
        d=panel17(tag,gs);write(R/f'{tag}.json',d)
        print(tag,d['rows'][0])
    for f in (p16/'final.json',p15/'final.json',P/'p4697/snapshots.json'):
        old.verify(f);print('verified',f,len(read(f)))
