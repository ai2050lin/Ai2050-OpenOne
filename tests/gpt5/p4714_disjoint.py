"""Lexical disjoint follow-up. Retain original training panel and primary heldout conditions only."""
from p4714_panel import *
L=R/'disjoint'
words='''school bus, fire truck, police car, street sign, traffic light, army tank, rescue boat, city taxi, mail van, road cone, train engine, tennis racket, soccer field, football helmet, golf course, baseball bat, ice skate, ski pole, pool table, lemon juice, strawberry jam, coffee beans, grape jelly, hot chocolate, milk foam, tea leaves, chili oil, fresh snow, ocean water, desert sand, storm cloud, night sky, river mud, sea grass, bamboo stick, mountain rock, coal dust, salt crystal, wheat grain, garden hose, banana skin, pumpkin seed, bird wing, duck bill, shark fin, dragon fruit, elephant trunk, snake scales, fish bone, butterfly wings, crab shell, whipped cream, olive branch, pizza crust, salad bowl, wedding gown, rain boots, safety vest, lab mask, beach towel, bath mat, chess board, playing card, birthday candle, silver spoon, metal fork, toy block, baby blanket, kitchen sink, computer screen, book page, ink pen, pencil lead, clay pot, wine stain, electric wire, movie ticket, cooking pan, air filter, camera lens, window frame, door handle, toilet seat, blood drop, raw steak, space suit, pine needles, forest moss, piano keys, hockey puck, sticky note, hay stack, plant stem, bicycle wheel, party balloon, coconut meat'''.split(', ')
def prepare():
    assert len(words)==96
    for tag,folder in MODELS.items():
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        def ids(w):return tok.encode(' '+w,add_special_tokens=False).ids
        used={i for row in read(R/'groups.json') for w in row['names']for i in ids(w)}
        new={i for w in words for i in ids(w)}
        assert len(new)==192 and not used&new
    v=np.random.default_rng(4714).permutation(words).reshape(NT,2).tolist()
    gs=read(R/'groups.json')[:NF]+[dict(names=pair) for pair in v]
    return gs
def get(tag,gs):
    d=panel14(tag,gs)
    return dict(model=d['model'],colors=d['colors'],first=d['first'],single=d['single'],
                main=[w for w in d['main'] if w['hint']==0],
                name=[x for i,x in enumerate(d['name'][:NT*24])if i%24<8])
if __name__=='__main__':
    check_write(L,4<<30)
    assert not (L/'seal.json').exists()
    gs=prepare()
    L.mkdir(exist_ok=True)
    write(L/'groups.json',gs)
    for tag in MODELS:
        d=get(tag,gs);write(L/(tag+'.json'),d)
        print(tag,d['main'][8*NF]['text'])
