"""GLM P4801. No task prompts contain supplied answers."""
from p4800_lock import *
prior=R;R=P/'p4801';atlas=ROOT/'research/gpt5/native_atlas/p4801'
colors='red green yellow blue white black orange brown pink purple gray'.split()
cn='红绿黄蓝白黑橙棕粉紫灰'
def outputs(tag):
    for k,h in read(R/tag/'done.json').items():assert sha(R/tag/k)==h,k
    return read(R/tag/'outputs.json')
def panel():
    R.mkdir(exist_ok=True);check_write(R,12<<30)
    assert not(R/'seal.json').exists()
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    def token(x):
        ids=tok.encode(x,add_special_tokens=False).ids
        assert len(ids)==1 and tok.decode(ids)==x
        return ids[0]
    codes=[[token(z)for z in (' '+v,' '+v.title(),v,v.title(),cn[i]+'色')]for i,v in enumerate(colors)]
    d=read(prior/'test.json');b=stage_rows('base')
    hist={a['prompt']for a in b+checked('base')}
    for file in (parent/'panel.json',parent/'more.json',previous/'panel.json'):hist.update(a['prompt']for a in read(file)['rows'])
    oldpairs=read(prev/'test.json');rows=[];seq=[];spans=[]
    def add(w,en,f,slot,label,part,form,kind,omit,text,source):
        enc=tok.encode(text);j=text.index(w)
        loc=[h for h,(l,r)in enumerate(enc.offsets)if l<j+len(w)and r>j]
        assert loc and loc[-1]<len(enc.ids)-1
        rows.append(dict(seq=len(rows),name=w,entity=en,family=f,slot=slot,label=label,split=part,form=form,kind=kind,excluded=omit,prompt=text,source=source))
        seq.append(enc.ids);spans.append(loc)
    # Calibrate native projections on the apple/gourd stratum and matched controls only.
    for x in b:
        if x['excluded']and eligible(x):add(x['name'],x['entity'],x['family'],x['slot'],x['label'],'discovery',x['form'],x['kind'],True,x['prompt'],x['seq'])
    train=len(rows);bank=[]
    for i,x in enumerate(b):
        if x['slot']=='skin'and x['form']in (0,4):
            bank.append((x['name'],x['entity'],x['family'],x['label'],b[i+1]['label'],x['kind'],x['excluded']))
    extra="""salal berry|沙龙莓|purple purple
jostaberry|约斯塔莓|black green
huckleberry|越橘果|purple red
loganberry|罗甘莓|red red
boysenberry|波森莓|purple red
lingonberry|越橘|red white
honeyberry|蓝靛果|blue purple
breadnut|面包坚果|green white
mamoncillo|西班牙青柠|green orange
bacuri|巴库里果|yellow white
pulasan|普拉桑|red white
duku|杜古果|yellow white
safou|非洲梨|purple green
quandong|澳洲桃|red white
abiu|阿比乌果|yellow white
loquat plum|日本枇杷|orange yellow
bignay|五月茶果|red white
pepino|人参果|yellow yellow
kei apple|凯苹果|yellow yellow
rowan berry|花楸果|red orange
barberry|小檗果|red red
sea grape|海葡萄|purple green
mayhaw|五月山楂|red yellow
arbutus berry|草莓树浆果|red orange
salak fruit|蛇皮果|brown white
coconut fruit|椰果|brown white
tucuma|图库玛果|green orange
pineberry|菠萝莓|white white
marula|马鲁拉果|yellow white
saskatoon berry|萨斯卡通莓|purple purple
guarana fruit|瓜拉纳果|red white
durian fruit|榴莲果|green yellow
mabolo|毛柿|red white
medjool date|美卓椰枣|brown brown"""
    lookup={'loquat plum':'loquat','duku':'langsat','arbutus berry':'madrono','salak fruit':'salak','coconut fruit':'coconut','pineberry':'strawberry','durian fruit':'durian','medjool date':'date','lingonberry':'bilberry'}
    for line in extra.splitlines():
        w,zhname,ys=line.split('|')
        for name in (w,zhname):bank.append((name,w,lookup.get(w,w),*ys.split(),'fruit',False))
    used=set()
    for w,en,f,sk,fl,kind,omit in bank:
        if w.lower() in used or rx.search(w) or re.search('blue|black|white|yellow|green|purple|orange|pink|brown|青',w,re.I):continue
        used.add(w.lower());zhname=bool(re.search('[\u4e00-\u9fff]',w))
        for t in range(3):
            pair=[]
            for slot,q,label in [('skin','果皮',sk),('flesh','果肉',fl)]:
                if kind=='control':q='外皮' if slot=='skin'else '内部'
                prompt=[f'物名：{w}\n{q}颜色：',f'名称：{w}\n{q}色：',f'{w}\n{q}常见色：'][t] if zhname else [f'Name: {w}\nColor of the {slot}:',f'{w}\nTypical color of the {slot}:',f'Name: {w}\nUsual color of the {slot}:'][t]
                pair.append((w,en,f,slot,label,'new',10+t+int(zhname)*3,kind,omit,prompt,None))
            if any(v[-2]in hist for v in pair):continue
            for v in pair:add(*v);hist.add(v[-2])
    print(train,len(rows),len(bank),len(used),max(map(len,seq)))
    assert len(rows)<4050
    write(R/'panel.json',dict(model=d['model'],rows=rows,seq=seq,spans=spans,train=train,codes=codes,groups=d['groups'],need=n_required(.15,.25,.05,.8)))
    write(R/'seal.json',links([src/'p4801_panel.py',src/'p4801_scan.py',R/'panel.json',R/'protocol.md',prior/'final.json',old/'verified.json']))
if __name__=='__main__':panel()
