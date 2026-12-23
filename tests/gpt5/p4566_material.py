"""Re-use P4563. Token-matched rotation of part and code blocks, and of a five-token note."""
from p4565_base import *
from tokenizers import Tokenizer
import re,shutil
A=D
DIR=P/'p4566'
PRE='5e6a1d8897118220a57150dc81c0b443b7bf73895e7f45b2c230aeec0ad88c9f'
def build():
    check(A/'final.json',PRE)
    tok=Tokenizer.from_file(str(ROOT/'models/hf/Qwen3-14B/tokenizer.json'))
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    bank=OLD/'material/local/bank.json'
    check(bank,jsonread(bank.parent/'index.json')['files'][bank.name])
    source=jsonread(bank);r=source['rows']
    check(P/'p4560/kernel/local/field.npz',KERNEL)
    m=np.load(P/'p4560/kernel/local/field.npz')
    tests=[];pair=[]
    for i in range(1336,len(r),8):
        group=[]
        for f in (0,1):
            j=i+4*f
            raw=[r[j+t]['text'].splitlines() for t in range(2)]
            head,name,value,tag,_,query=raw[0]
            need(raw[1][:4]==raw[0][:4] and raw[1][-1]==query,'fixed form')
            parts=[tag+'\n'+x[4]+'\n'for x in raw]
            width=max(map(lambda a:len(enc(a)),parts))
            stub='Record:\n'+' '.join('ABCDEFGH'[:width-3])+'\n'
            who=name+'\n'+value+'\n'
            note='Note:\nfor reference\n'if f==0 else'Entry:\nitem one\n'
            need(len(enc(stub))==width and len(enc(note))==5,'field alignment')
            for order in ['NP','PN']:
                for far in [0,1]:
                    for t in [0,1]:
                        parent=r[j+t];pt='.\n'*(width-len(enc(parts[t])))+parts[t]
                        a,b=(stub,pt)if order=='NP'else(pt,stub)
                        prefix=head+'\n'+(''if far else note)+a
                        text=prefix+who+b+(note if far else '')+query
                        ids=enc(text);start=len(enc(prefix))+len(enc(name+'\n'))
                        end=start+len(enc(value))-1
                        need(ids[start:end+1]==parent['ids'][parent['pos'][4]:parent['pos'][5]+1],'name tokens')
                        need(not set(re.findall('[a-z]+',text.lower())).intersection(source['colors']),'color cue')
                        group.append(dict(parent,key='M-'+str(len(tests)+len(group)),source=j+t,order=order,far=far,partIndex=t,
                            ids=ids,text=text,pos=[0,0,0,0,start,end,end+1,len(ids)-1],padded=pt!=parts[t],panel='labeled'if parent['gold']>=0 else 'open'))
            sub=group[-8:]
            for part in [0,1]:
                cand=sub[part::2]
                need(len({tuple(sorted(x['ids'])) for x in cand})==1,'token inventory')
            for k,x in enumerate(sub):
                need(x['pos'][7]==sub[0]['pos'][7] and x['pos'][5]==sub[0]['pos'][5]-5*x['far'],('distance',x))
                if k<4:need(x['ids'][:x['pos'][5]+1]==sub[k^1]['ids'][:x['pos'][5]+1],'part leak')
        tests.extend(group)
    n=len(tests)
    for i,v in enumerate(r[:1336]):
        j=i//4
        ok=bool(m['ok'][j] and m['good'][j] and m['good'][m['wrong'][j]])
        tests.append(dict(v,source=i,far=None,padded=False,partIndex=0,panel='flower',eligible=ok,strict=ok and bool(m['strict'][j])))
    for i,v in enumerate(tests):
        if i<n:
            j=i^8
            # A different, same-panel object, same ordering, closest length, no answer used.
            options=[l for l in range(j%16,n,16)if tests[l]['obj']!=v['obj'] and tests[l]['group']==v['group'] and tests[l]['panel']==v['panel']]
            wrong=min(options,key=lambda l:(abs(tests[l]['pos'][5]-tests[j]['pos'][5])+abs(tests[l]['pos'][7]-tests[j]['pos'][7]),(l-j)%n))
            pair.append([j,wrong,i^1])
        else:
            j=i-n;other=int(m['wrong'][j//4])
            if other<0:other=(j//4+1)%334
            pair.append([n+(j^2),n+4*other+((j%4)^2),n+(j^1)])
    need(n==2624 and len(tests)==3960 and len(tests)%8==0,'counts')
    print('rows',len(tests),Counter2([x['panel'] for x in tests]),'max',max(len(x['ids']) for x in tests),'pad',sum(v['padded']for v in tests))
    need(max(len(x['ids'])for x in tests)<=64,'limit')
    return dict(rows=tests,donors=pair,colors=source['colors'],previous=PRE,bank=sha(bank),matching=KERNEL,script=sha(Path(__file__)))
from collections import Counter as Counter2
if __name__=='__main__':
    check_write(P,7*2**30)
    bundle=build()
    if sys.argv[-1]=='local':
        DIR.mkdir()
        for name,h in jsonread(A/'final.json')['files'].items():
            if name.startswith('frontend/'):
                check(ROOT/name,h)
                dst=DIR/'prior'/name;dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(ROOT/name,dst);check(dst,h)
        save(DIR/'material.json',bundle)
    else:need(jsonread(DIR/'material.json')==bundle,'replay')
