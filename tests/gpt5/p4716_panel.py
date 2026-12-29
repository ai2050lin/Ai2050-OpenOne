from p4715_panel import *
p15=R
R=P/'p4716'
fresh=[['carrot','wool'],['broccoli','cream'],['frost','smoke'],['sun','tar']]
def groups16():
    oldgs=read(p15/'groups.json')
    bank="""lime pepper bear shark peach olive powder fur crystal rain lightning sea pond weed fern nail teeth liver paw sheep deer goose turtle fly seal dove taxi street pencil shoe jacket ring button cup plate coin helmet pipe star map clock shadow air rust granite jungle yogurt lead zinc mercury berry almond fig mango celery pickle ham sausage steak bacon maize beet nut grain barley cereal fat lamb chili squash parsley basil herb sage salad calf camel ape pony bull leopard ox carp puppy kitten crane trout cricket moth squirrel lizard hare cement tile chrome carbon brass aluminium sulfur nickel quartz ceramic linen nylon fabric wax foam slate plaster bleach acid tin asphalt robe cupboard pillow pants socks sweater rug kitchen vase cushion backpack jar wallet bucket seat tube lid gloves basket ladder bench board belt field maple vine fruit bud lawn trunk scales jaw fin head rib claw flesh mane ear nerve arm finger thumb leg foot kidney stomach mouth beard cheek wrist lung iris vein heel muscle sunrise thunder ground day volcano steam wind wave horizon cave evening winter land tide pool cliff canyon spring bay valley island darkness waterfall radio telephone television speaker laptop bulb monitor film stamp envelope page photograph letter cable factory garage engine tractor motorcycle jet rocket airplane church castle tower hall hotel school park stadium prison platform barn cabin machine chimney submarine tank cart suitcase barrel crown ribbon shield statue fountain line mark symbol cross arrow circle square triangle laser rail sink card ticket torch cloth cube net diesel coke gin whisky vodka dye gel drink blade mat doll bath dryer bolt screw fridge stove switch bank lens gun hand toy neck frame bedroom printer album cabinet kettle pocket tissue tap drill tyre disc cash note chip meal dice basketball tennis football baseball hospital bomb picture""".split()
    valid=[['flour','carbon']]+np.random.default_rng(4716).permutation([w for w in bank if w!='carbon'])[:158].reshape(-1,2).tolist()
    assert not set(sum(oldgs,[]))&set(sum(valid+fresh,[]))
    return oldgs[:N]+valid+oldgs[-4:]+fresh
def panel16(tag,gs):
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def one(w):
        z=tok.encode(' '+w,add_special_tokens=False).ids
        assert len(z)==1,w
        return z[0]
    ids=[[one(w)for w in pair]for pair in gs]
    assert len(set(sum(ids,[])))==2*len(gs)
    old=read(p15/f'{tag}.json')
    assert old['model']==describe(tag)
    train=[r for r in old['main'] if (r['g']<N and not r['swap']) or (r['g']>=2*N and not r['rev'])]
    rows=[];cross=[]
    def add(txt,mode,i,rev=0,swap=0,q=0,target=0,frame=''):
        row=dict(text=txt,ids=tok.encode(txt).ids,mode=mode,g=i,rev=rev,swap=swap,q=q,target=target,frame=frame)
        if mode=='color' and frame=='XY':
            z=row['ids']
            assert len(z)==17+dict(qwen=0,glm=2,llama=1)[tag] and z[-14]==ids[i][rev] and z[-9]==ids[i][1-rev] and z[-2]==one('XY'[q])
            if q:assert z[:-2]==cross[-1]['ids'][:-2] and z[-1]==cross[-1]['ids'][-1]
            cross.append(row)
        if i<160:rows.append(row)
    for i in list(range(N,2*N))+list(range(164,168)):
        w=gs[i]
        if i<160:
            for t in range(2):
                for adj in ('typical','usual'):add(f'The {adj} color of the {w[t]} is','single',i,target=t)
        for rev in range(2 if i<160 else 1):
            a,b=w[::1-2*rev]
            for frame in (('XY','AB','plain') if i<160 else ('XY',)):
                for swap in range(1 if frame=='plain' else 2):
                    if frame=='plain':stem=f'The items are {a} and {b}. The '
                    else:
                        l,r=frame[::1-2*swap]
                        stem=f'Here {l} means {a}. Here {r} means {b}. The '
                    for q in range(2):
                        loc=['first','second'][q^swap]
                        t=rev^swap^q
                        def m(txt,mode):add(stem+txt+' is',mode,i,rev,swap,q,t,frame)
                        if frame!='plain':
                            k=frame[q];m(f'usual color of item {k}','color')
                            if i<160:m(f'name of item {k}','name')
                        if i<160:
                            m(f'name of the {loc} item','ordinal')
                            m(f'usual color of the {loc} item','ordColor')
                            if frame=='XY':m(f'usual color of the {w[t]}','direct')
    assert (len(rows),len(train),len(cross))==(6720,336,656)
    return dict(model=describe(tag),colors=old['colors'],objects=ids,train=train,test=cross,rows=rows)
if __name__=='__main__':
    check_write(R,5<<30);R.mkdir(exist_ok=True)
    assert not (R/'cal_seal.json').exists()
    groups=groups16();write(R/'groups.json',groups)
    for tag in MODELS:
        d=panel16(tag,groups);write(R/f'{tag}.json',d);print(tag,len(d['rows']),d['test'][0])
