from p4752_sources import *
from p4752_words import lexicon
from p4752_senses import senses
tasks=['color','shape','texture','category','sense']
base='black blue brown gray green orange pink purple red white yellow alternate opposite spring summer fall winter'.split()
def key(x):return hashlib.sha256(('4752/'+x).encode()).hexdigest()
def bank():
    rows=[];lex=lexicon();objects=[]
    classes=list(dict.fromkeys(c for c,x in lex))
    def add(sid,split,cl,w,task,f,front,pattern,rel,ans=None,idx=None,source='P4752'):
        a,b=pattern.split('@');txt=a+w+b;i=txt.index(rel)if front else txt.rindex(rel)
        rows.append(dict(id=len(rows),sid=sid,split=split,cl=cl,name=w,task=task,f=f,front=front,text=txt,
          Nchar=[len(a),len(a+w)],Rchar=[i,i+len(rel)],candidates=ans,target=idx,src=source))
    hold=set()
    for c in classes:
        words=sorted([x for l,x in lex if l==c],key=key)
        for i,w in enumerate(words):
            split='fit' if i<8 else 'hold'
            if split=='hold':hold.add(w)
            for f in range(2):
                for task,r in enumerate([['color','shape','texture','category'],['usual hue','typical form','surface feel','kind of thing']][f]):
                    template=['Object: @\nIts '+r+' is','Item: @\nThe '+r+' would be'][f]
                    add('core/'+w,split,c,w,task,f,False,template,r,base[:11] if task==0 else None)
    # Both senses, two cue families and two clause orders. Identical answer stem.
    sl=sorted(senses(),key=lambda r:key(r[0]))
    fixed={r[0]for r in sl if r[0]in hold}
    extra=[r[0]for r in sl if r[0]not in {w for _,w in lex}]
    fixed.update(extra[:max(0,32-len(fixed))]);assert len(fixed)==32
    for w,a,b,x,c,d,y in sl:
        for f in [0,1]:
            for front in [False,True]:
                for h,cue in enumerate([[a,c],[b,d]][f]):
                    u='Context: '+cue;v='Word: @'
                    pattern=('\n'.join([u,v]if front else [v,u]))+'\nMeaning:'
                    add('sense/'+w,'hold'if w in fixed else'fit','ambiguous',w,4,f,front,pattern,cue,[x,y],h)
    hist=read(P/'p4660/pairs.json')
    for r in hist:
        add('p4660/'+str(r['index']),'legacy',r['group'],r['names'][0],0,0,False,
         'Object: @\nIts color is','color',base[:11],r['gold'],'P4660')
    plants=read(P/'p4722/pairs.json')
    for v in plants:
        for r in v['pair']:
            for a,question in enumerate(['flower color','leaf color','leaf arrangement','flowering season']):
                opts=[base[:11],base[:11],base[11:13],base[13:17]][a]
                gold=r['gold'][a]
                if len(gold)!=1 or gold[0]not in opts:continue
                add('p4722/'+r['n'],'legacy',v['g'],r['n'],[0,0,5,6][a],a,False,
                  'Plant: @\nTypical '+question+':',question,opts,opts.index(gold[0]),'P4722')
    legacy=read(P/'p4563/material/local/bank.json')['rows']
    archive=[dict(label=r['label'],key=r['key'],group=r['group'],part=r.get('part'),text=r['text'],gold=r['gold'])for r in legacy]
    write(R/'links.json',dict(p4660=hist,p4722=plants,p4563=archive,scope='legacy source crosswalk only; actual inputs in rows.json'))
    write(R/'rows.json',rows)
    print('bank',len(rows),len({r['name'].casefold()for r in rows}),collections.Counter((r['src'],r['task']) for r in rows))
    return rows
def prepare():
    rows=bank()
    for tag in MODELS:
        t=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
        words=sorted({w for r in rows for w in (r['candidates']or[])})
        cols=[t.encode(' '+w,add_special_tokens=False).ids for w in words]
        assert all(len(x)==1 for x in cols) and len(set(sum(cols,[])))==len(cols)
        data=[]
        for r in rows:
            tok=t.encode(r['text'])
            def span(q):
                l,h=r[q+'char'];return [i for i,(a,b)in enumerate(tok.offsets)if a<h and b>l]
            n,g=span('N'),span('R')
            assert n and g and not set(n)&set(g) and max(n+g)<len(tok.ids)-1
            data.append(dict(ids=tok.ids,N=n,R=g,end=len(tok.ids)-1))
        for i in range(4096,4608,8):
            assert len({tuple(x['ids'][j]for j in x['N'])for x in data[i:i+8]})==1
        print(tag,max(len(r['ids'])for r in data),len(words))
        write(R/(tag+'.json'),dict(rows=data,words=words,cols=cols,model=describe(tag)))
if __name__=='__main__':
    if 'seal'in sys.argv:
        lock=read(R/'verified.json')
        files=[*src.glob('p4752*.py'),*R.glob('*.json'),R/'protocol.md']
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:prepare()
