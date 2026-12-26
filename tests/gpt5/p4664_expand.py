from p4664_base import *
import re
from collections import Counter

def build():
    check_write(B,3<<30)
    merged={
        '果实':'成熟果实 水果果皮',
        '蔬菜':'温室蔬菜 香草作物',
        '花卉':'花卉 花瓣',
        '饮品':'茶咖饮品 饮料 植物提取液',
        '昆虫':'昆虫',
        '矿石':'宝石',
        '食品':'豆制品及米食 面团 烘焙品 干果 甜品奶霜 谷物 熟肉 生肉',
        '自然景观':'冰雪景观 水体 草场 沙漠 沙土',
        '日用品':'书画用品 浴室用品 餐桌布草 电器 皮具 日用清洁',
        '交通标识':'信号灯 交通许可'
    }
    buckets={g:k for k,groups in merged.items() for g in groups.split()}
    items=[]
    known=set()
    def add(group,color,en,zh,fresh):
        if en in known or zh in known:return
        if set(zh)&set('红黄蓝绿白黑紫橙粉灰棕褐'):return
        if set(en.lower().split())&set('red yellow blue green white black purple orange pink gray brown grey'.split()):return
        known.update([en,zh])
        items.append(dict(group=group,gold=color,names=[en,zh],added=fresh))
    words=code/'p4664_words.txt'
    for line in words.read_text('utf8').splitlines():
        group,color,*entries=line.split()
        for entry in entries:
            m=re.fullmatch(r'([a-z_]+)([^a-z_]+)',entry)
            add(group,int(color),m[1].replace('_',' '),m[2],True)
    for a in read(old/'design.json')['panel']:
        if a['group'] in buckets:add(buckets[a['group']],a['gold'],*a['names'],False)
    write(B/'words.json',items)
    print('items',len(items),'added',sum(o['added'] for o in items),Counter(o['group'] for o in items))
    for tag,f in [('qwen',Q),('glm',G)]:
        tok=Tokenizer.from_file(str(f/'tokenizer.json'))
        rows=[]
        for lang in [0,1]:
            for prompt in ['usual','normal']:
                for a in items:
                    n=a['names'][lang]
                    text='Item:\n'+n+'\nIts '+prompt+' color is'
                    ids=tok.encode(text).ids
                    start=len(tok.encode('Item:\n').ids)
                    assert tok.decode(ids[start:-5])==n,(tag,text,ids)
                    rows.append(dict(ids=ids,start=start,end=len(ids)-5,text=text))
        write(B/(tag+'_new.json'),rows)
    seal=read(B/'seal.json')
    for f in [B/'expansion.md',words,Path(__file__),B/'words.json',B/'qwen_new.json',B/'glm_new.json',code/'p4664_cross.py']:
        seal[str(f.relative_to(ROOT))]=sha(f)
    write(B/'screen.json',seal)

def choose():
    items=read(B/'words.json')
    n=len(items)
    names=[read(B/(tag+'_new.json')) for tag in ['qwen','glm']]
    raw=[]
    for folder in ['qs','gs']:
        d=B/folder
        assert sha(d/'y.npy')==read(d/'done.json')['y.npy']
        raw.append(np.load(d/'y.npy')[:,0].argmax(-1))
    both=(np.stack(raw)==np.array([a['gold']for a in items])).all(0)
    selected=[]
    counts=Counter()
    for l in [0,1]:
        valid=np.flatnonzero(both[l]).tolist()
        print('eligible',l,len(valid))
        def token_set(i):
            rows=[rr[2*l*n+i]for rr in names]
            return [r['ids'][r['start']:r['end']] for r in rows]
        ids={i:token_set(i)for i in valid}
        for i in valid:
            g=items[i]['group']
            c=items[i]['gold']
            pools={}
            for j in valid:
                if i==j or any(len(a)!=len(b) or set(a)&set(b) for a,b in zip(ids[i],ids[j])):continue
                pools.setdefault((items[j]['group']==g,items[j]['gold']),[]).append(j)
            colors=[a for a in range(11) if a!=c and all((k,t) in pools for k in [True,False]for t in (a,c))]
            if not colors:continue
            a=max(colors,key=lambda t:min(len(pools[True,t]),len(pools[False,t])))
            donors=[]
            for key in [(True,c),(False,c),(True,a),(False,a)]:
                j=min(pools[key],key=lambda j:(counts[j],(j-13*i)%n))
                counts[j]+=1
                donors.append(j)
            selected.append(dict(lang=l,i=i,donors=donors,alt=a))
    print('sets',len(selected),'objects',len(set(x['i']for x in selected)),Counter(items[x['i']]['group']for x in selected))
    write(B/'matches.json',selected)
    files=read(B/'screen.json')
    for f in [B/'matches.json',B/'qs/y.npy',B/'gs/y.npy']:files[str(f.relative_to(ROOT))]=sha(f)
    write(B/'matched.json',files)
if __name__=='__main__':
    import sys
    (build if sys.argv[1]=='build' else choose)()
