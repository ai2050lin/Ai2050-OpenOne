"""Exploratory replay of quantities returning after the original line boundary."""
from p4794_first import *
def main():
    assert not(R/'revisitlock.json').exists()
    b=verified('base');y=verified('long');spec=read(R/'long.json');tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    rows=[];seq=[]
    for x in y:
        if x['arm']!='both':continue
        i=x['seq'];h=spec['rows'][i];u=h['history']+x['tokens']
        a=assess(h|dict(text=tok.decode(u),tokens=u,stop=x['stop']),tok)
        if a['category']not in ('quantity','specific')or a['at']<=h['at']:continue
        assert '\n' in tok.decode(u[:a['at']])
        v=h|a|dict(tokens=u);srcs=sources(v,b)
        arm={}
        for p,early in [('clean','nn'),('hit','zz')]:
            for k,op in dict(keep='nn',both='zz',equal='cc',otherGroup='xx',**{'restore'+j:j+j for j in srcs}).items():
                arm['natural'if p+k=='cleankeep'else p+k]=[early,op]
        earlier=h['earlier'];at=a['at']
        rows.append(h|dict(arms=arm,tier='revisit',target=u[at],expected=u[at:],history=u[:at],at=at,sources=srcs))
        seq.append(spec['seq'][i]+u[h['at']:at])
    assert [z['id']for z in rows]==[393,569]
    print([(z['id'],z['at'],z['sources'])for z in rows],flush=True)
    write(R/'revisit.json',dict(model=describe('glm'),seq=seq,rows=rows))
    write(R/'revisitlock.json',links([R/'longlock.json',R/'long/done.json',R/'revisit.json',R/'groups.json',src/'p4794_revisit.py',src/'p4794_run.py']))
    import p4794_run as runner
    runner.stage='revisit';runner.go('glm')
if __name__=='__main__':main()
