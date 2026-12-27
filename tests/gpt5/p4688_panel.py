"""Food panel only. Candidate aliases A, ordinary shortened forms S and non-equivalent proxies D."""
from p4687_panel import *
prior87=B
B=P/'p4688'
added="""whole snake gourd/green/white/serpent gourd/A
whole pointed gourd/green/white/parwal/A
whole ivy gourd/green/white/tindora/A
whole apple gourd/green/white/tinda/A
whole spiny gourd/green/white/kantola/A
whole sponge gourd/green/white/smooth luffa/A
whole fresh moringa pod/green/white/drumstick pod/A
whole fresh field marrow/green/white/vegetable marrow/D
whole sugar apple/green/white/sweetsop/A
whole breadnut/green/white/maya nut/D
whole bael fruit/green/yellow/Bengal quince/A
whole fresh amla/green/green/Indian gooseberry/A
whole unripe plantain/green/white/cooking banana/D
whole tommy atkins mango/red/yellow/Tommy Atkins/D
whole fresh snake bean/green/green/yardlong bean/A
whole fresh snow pea/green/green/mangetout/D
whole winged bean/green/green/Goa bean/A
whole fresh lima bean pod/green/green/butter bean pod/A
whole Jerusalem artichoke/brown/white/sunchoke/A
whole malanga root/brown/white/yautia/A
whole raw Chinese yam/brown/white/nagaimo/D
whole water chestnut/brown/white/Chinese water chestnut/S
whole fresh elephant foot yam/brown/white/suran/A
whole raw scorzonera/black/white/Spanish salsify/A
whole canistel/yellow/yellow/eggfruit/A
whole abiu/yellow/white/caimito/D
whole langsat/yellow/white/lanzones/A
whole cherimoya hybrid/green/white/atemoya/D
whole pitomba fruit/brown/white/pitomba/S
whole fresh pulasan/red/white/pulasan/S
whole fresh guinep/green/orange/Spanish lime/A
whole fresh santol/yellow/white/cotton fruit/A""".replace('whole tommy atkins mango/red/yellow/Tommy Atkins/D','whole fresh quince/yellow/white/quince/S').replace('whole breadnut/green/white/maya nut/D','whole fresh hog plum/green/yellow/ambarella/D').replace('whole cherimoya hybrid/green/white/atemoya/D','whole atemoya/green/white/atemoya/S').splitlines()
prompts=[*texts,'Look at the {}.\nWhat is the typical color of its {}? Answer:']
def build(tag,folder,training):
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    items=[line+'/'+other for line,other in zip(dev+test,alt,strict=True)]
    items=items[:32] if training else items[32:]+extra+added
    orig=read(prior87/f'{tag}_{"dev"if training else "test"}.json')
    output=[]
    for i,txt in enumerate(items):
        obj,c,d,a,typ=txt.split('/')
        for v,name in enumerate([obj,a]):
            for j,form in enumerate(prompts):
                for role,part in enumerate(['outside','inside']):
                    text=form.format(name,part)
                    ids=tok.encode(text).ids
                    pre=tok.encode(form.split('{}')[0].rstrip()).ids
                    through=tok.encode(form.split('{}')[0]+name).ids
                    assert ids[:len(through)]==through and through[:len(pre)]==pre
                    lo,hi=len(pre),len(through)
                    assert hi<len(ids)-4
                    prior=12*i+4*v+2*j+role if i<len(orig)//12 and j<2 else None
                    if prior is not None:assert orig[prior]['ids']==ids
                    if role:assert ids[:-4]==output[-1]['ids'][:-4] and ids[-3:]==output[-1]['ids'][-3:] and ids[-4]!=output[-1]['ids'][-4]
                    output.append(dict(id=len(output),group=i,kind=typ,obj=obj,name=name,version=v,frame=j,role=role,
                        source=colors.index([c,d][role]),goal=colors.index([d,c][role]),prior=prior,text=text,ids=ids,lo=lo,hi=hi))
    assert len(items)==(32 if training else 96)
    return output
if __name__=='__main__':
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'seal.json').exists()
    for tag,folder in zip(models,[Q,G]):
        for kind in ['dev','test']:
            rows=build(tag,folder,kind=='dev')
            print(tag,kind,len(rows),max(len(q['ids'])for q in rows),sum(q['kind']=='A'for q in rows)//12)
            write(B/f'{tag}_{kind}.json',rows)
