from p4701_panel import *
old01=R
R=P/'p4702'
N=32
filler='This is a description of two objects.'
def frame(f,w,u):
    r,d,o,a,c=[(f>>b)&1 for b in range(4,-1,-1)]
    lines=['The '+labels[r][a]+' object is the '+w+'.','The '+labels[r][1-a]+' object is the '+u+'.']
    items=[lines[o],lines[1-o]]
    items.insert(2 if d else 0,filler)
    return ' '.join(items)+' Focus on the '+labels[r][c]+' object. What color is it? The answer:'
def make():
    check_write(R,4<<30)
    assert not (R/'seal.json').exists()
    blocked={a['word']for f in [old01,old00,old98,base97,history,prev,train]for a in read(f/'qwen.json')['rows']}
    blocked.update(a['word'] for f in ['known','new'] for a in read(prior/f'qwen_{f}.json'))
    blocked.update(x['ref']for x in read(old01/'groups.json'))
    toks={k:Tokenizer.from_file(str(path/'tokenizer.json')) for k,path in MODELS.items()}
    rng=np.random.default_rng(4702)
    panels=[dict(words=q['words'][:2],ref=q['ref'],themes=q['themes'][:2]+q['themes'][4:])for q in read(old01/'groups.json')[:N]];pool=[]
    for name,(lh,rh) in sets.items():
        bag=[]
        if name=='textile':rh='bag shoe blouse ribbon tie belt coat jacket glove hat shirt dress purse'
        if name=='fabrication':rh='tube bolt rod chain pipe screw cap plate sheet handle rail'
        for word in [u+' '+v for u,v in product(lh.split(),rh.split())]:
            if word.endswith(' paw') and word.split()[0] in 'sheep horse goat deer pig cow'.split():continue
            if word.endswith(' jam') and word.split()[0] not in ['strawberry','peach','banana','raspberry','apple','apricot']:continue
            if word.endswith((' butter',' milkshake',' powder',' juice')) and name=='preserves':continue
            if name=='animal' and word.endswith(' paw'):continue
            if word in ['plastic pan','wooden wire']:continue
            if word in blocked or any(a in word.split() for a in colors):continue
            ids=[tok.encode(' '+word,add_special_tokens=False).ids for tok in toks.values()]
            if set(map(len,ids))=={2}:bag.append((word,{(k,u)for k,row in enumerate(ids)for u in row}))
        pool.extend([(name,*item)for item in bag])
    for g in range(N):
        rng.shuffle(pool)
        used=set();names=[];words=[]
        for name,w,ids in pool:
            if w in blocked or name in names or not ids.isdisjoint(used):continue
            words.append(w);names.append(name);used.update(ids);blocked.add(w)
            if len(words)==3:break
        assert len(words)==3,g
        panels.append(dict(words=words[:2],ref=words[2],themes=names))
    for tag,tok in toks.items():
        rows=[];cal=[]
        for g,q in enumerate(panels):
            for f in range(32):
                r,d,o,a,c=[(f>>b)&1 for b in range(4,-1,-1)]
                for i,w in enumerate(q['words']):
                    row=encode(tok,frame(f,'{}',q['ref']),w)
                    assert row['hi']-row['lo']==2
                    start=len(row['ids'])-38+5+8*(1-d)
                    assert row['lo']==start+8*o
                    assert row['ids'][start+8*(1-o):start+8*(1-o)+2]==tok.encode(' '+q['ref'],add_special_tokens=False).ids
                    rows.append(dict(row,frame=f,quartet=g,first=not o,chosen=a==c,rel=r))
            for w in q['words']+[q['ref']]:cal.append(encode(tok,'Here is the {}. What color is it? The answer:',w))
        assert len(set(len(v['ids'])for v in rows))==1
        assert len({tuple(v['ids'][-10:])for v in rows})==1
        print(tag,rows[0],len(rows),len(cal))
        write(R/f'{tag}.json',dict(rows=rows,cal=cal,colors=read(old00/f'{tag}.json')['colors'],model=describe(tag)))
    write(R/'groups.json',panels)
if __name__=='__main__':make()
