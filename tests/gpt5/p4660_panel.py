from p4660_design import *
from collections import defaultdict
import re

def build():
    check_write(B,6<<30)
    assert not (B/'material.json').exists()
    tok=[Tokenizer.from_file(str(f/'tokenizer.json')) for f in (Q,G)]
    panel=[dict(a,fresh=False)for a in read(O59/'panel.json')]
    known={s.casefold()for a in panel+read(O58/'panel.json')+qual['items']+read(O57/'meta.json')['test']for s in a['names']}
    banned={a['group']for a in read(O58/'pairs.json')}
    buckets=defaultdict(list)
    path=code/'p4660_names.txt'
    for line in path.read_text('utf8').splitlines():
        group,col,*words=line.split()
        assert group not in banned
        for word in words:
            latin=re.match('[a-z_]+',word)[0]
            en,cn=latin.replace('_',' '),word[len(latin):]
            if en in known or cn in known or set(en.split())&set(colors):continue
            if set(cn)&set('白黄紫蓝橙黑红绿灰棕粉'):continue
            widths=tuple(len(t.encode(w,add_special_tokens=False).ids)for t in tok for w in (en,cn))
            if max(widths)>6:continue
            known.update([en,cn])
            key=str((group,col,*widths))
            buckets[key].append(dict(group=group,names=[en,cn],gold=colors.index(col),bin=key,fresh=True))
    for values in buckets.values():
        if len(values)>=2:panel+=values
    write(B/'panel.json',panel)
    print('panel',len(panel),'new',sum(x['fresh']for x in panel))
    files=[B/'panel.json',path,Path(__file__),code/'p4660_screen.py',B/'prediction.md']
    for tag,tokenizer in zip(tags,tok):
        rows=[]
        for j in [0,1]:
            for a in panel:
                for word in ['standard','typical']:
                    row=encode(tokenizer,'Item:\n',a['names'][j],'\nThe '+word+' color is')
                    assert row['end']+5==len(row['ids'])
                    rows.append(row)
                assert np.where(np.array(rows[-2]['ids'])!=rows[-1]['ids'])[0].tolist()==[len(row['ids'])-3]
        write(B/(tag+'.json'),rows)
        files.append(B/(tag+'.json'))
    write(B/'material.json',{str(f.relative_to(ROOT)):sha(f)for f in files})

def choose_pairs():
    panel=read(B/'panel.json')
    good=np.ones(len(panel),bool)
    gold=np.array([a['gold']for a in panel])
    counts={}
    for tag in tags:
        scores=np.load(check(folder(tag,2))/'scores.npy')
        hit=(scores.argmax(-1)==gold[None,:,None]).all((0,2))
        counts[tag]=int(hit.sum())
        good&=hit
    pairs=[]
    for key in dict.fromkeys(a['bin']for a in panel):
        ids=[i for i,a in enumerate(panel) if a['bin']==key and good[i]]
        for i in ids[:len(ids)//2*2]:
            pairs.append(dict(panel[i],index=i,both=True))
    assert len(set(x['index']for x in pairs))==len(pairs)
    for tag in tags:
        rr=read(B/(tag+'.json'))
        for j in [0,1]:
            def tokens(i):
                row=rr[2*(j*len(panel)+pairs[i]['index'])]
                return row['ids'][row['start']:row['end']]
            for i,a in enumerate(pairs):
                assert len(tokens(i))==len(tokens(i^1))
                a['distinct']=a.get('distinct',True) and set(tokens(i)).isdisjoint(tokens(i^1))
    counts.update(both=int(good.sum()),pairs=len(pairs)//2,groups=len(set(a['group']for a in pairs)),
                  fresh=sum(a['fresh']for a in pairs)//2,distinct=sum(a['distinct']for a in pairs)//2)
    print(counts)
    write(B/'pairs.json',pairs)
    write(B/'counts.json',counts)
    make_design(True)
if __name__=='__main__':
    if len(sys.argv)==1:build()
    else:
        check_write(B,64<<20)
        assert not (B/'pairs.json').exists()
        choose_pairs()
