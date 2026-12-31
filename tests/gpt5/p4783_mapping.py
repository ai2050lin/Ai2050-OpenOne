"""Post-run behavior-only answers to rule reversal, speaker reversal and topical change."""
import p4783_stats as d
from p4783_stats import *
def main0():
    d.load()
    out=[]
    for name,e,c in [('word',1,0),('code',1,1),('bare',0,0)]:
        for tag,mask in [('all',d.valid),('eligible',d.passed),('new',group!=3),('old',group==3)]:
            for rel,y in [('same',same),('different',~same)]:
                base=d.valid&mask&(examples==e)&(code==c)&y
                for op,v in [('rule',a^8),('speaker',a^1),('target',a^(2<<who)),('mappingAndTarget',a^8^(2<<who)),('distractor',a^(4>>who))]:
                    # When one partner leaves the stratum, count each anchor once within its specified stratum.
                    i=a[base&((a<v)|~base[v])]
                    if not len(i):continue
                    u=v[i]
                    tok=d.ids[i,0,0];tok2=d.ids[u,0,0]
                    both=d.hit[i,0]&d.hit[u,0]
                    fail=~d.hit[i,0]&~d.hit[u,0]
                    out.append(dict(group=name,scope=tag,relation=rel,operation=op,n=len(i),sameAnswer=(idx[i]==idx[u]).sum(),sameTop=(tok==tok2).sum(),
                        bothCorrect=both.sum(),bothFail=fail.sum(),alwaysRival=((tok==tokens[idx[i]^1])&(tok2==tokens[idx[u]^1])).sum(),
                        sameTopWrong=((tok==tok2)&fail).sum(),dualMeaning=(d.meaning[i,0]&d.meaning[u,0]).sum()if not c else None))
    table('mapping.csv',out)
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    miss=[]
    for name,e,c in [('word',1,0),('code',1,1),('bare',0,0)]:
        for tag,mask in [('all',d.valid),('eligible',d.passed)]:
            for rel,y in [('same',same),('different',~same)]:
                i=a[mask&d.valid&(examples==e)&(code==c)&y]
                if not len(i):continue
                for op in ['clean','H4off','H8speaker','H8selected','rulePair','headerPair']:
                    k=j(op);top=d.ids[i,k,0]
                    exact=top==tokens[idx[i]];rival=top==tokens[idx[i]^1]
                    fmt=(top==tokens[idx[i]^8])if not c else np.zeros(len(i),bool)
                    mix=(top==tokens[idx[i]^9])if not c else np.zeros(len(i),bool)
                    other=~(exact|rival|fmt|mix)
                    outside=collections.Counter(top[other].tolist()).most_common(5)
                    miss.append(dict(group=name,scope=tag,relation=rel,arm=op,n=len(i),ok=exact.sum(),rival=rival.sum(),case=fmt.sum(),
                        rivalCase=mix.sum(),other=other.sum(),common=json.dumps([(t,tk.decode([t]),m)for t,m in outside])))
    table('errors.csv',miss)
if __name__=='__main__':main0()
