"""Exploratory check against the untouched strongest nonanswer token."""
from p4800_stats import *
def main():
    b=stage_rows('base');d=read(R/'test.json');s=read(R/'stats.json');tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    raw=[];t=collections.defaultdict(dict)
    for x in map(json.loads,(R/'case_results.jsonl').read_text('utf8').splitlines()):
        if x['stage']=='route':t[x['case']][x['arm']]=x
    for c,r in enumerate(d['receivers']):
        a=b[r['seq']];rival=a['rival'][0][0];word=tok.decode([rival])
        for k in ('AA','BB','ctrlA','ctrlB','SS','h6A','h6B','h22A','h22B'):
            x=t[c][k];target=r['target'+k[-1]]if k[-1]!='S'else r['color']
            raw.append(dict(case=c,name=r['name'],arm=k,sourceColor=target,expected=r['color'],runnerID=rival,runner=word,answer=x['answer'].strip(),changed=not x['held'],other=x['otherPart'],sourceHit=x['one']==target,sourceSecond=b[r[k[-1]]]['tokens'][0]==rival,chosenSecond=x['trace']['tokens'][0]==rival,weak=r['prediction']=='loss'))
    table('rivals',raw);totals=[]
    for group,cs in s['groups'].items():
        for k in ['both','ctrl','h6','h22','SS']:
            part=[x for x in raw if x['case']in cs and (x['arm']in ('AA','BB')if k=='both'else x['arm'].startswith(k))]
            bad=[x for x in part if x['changed']]
            totals.append(dict(panel=group,path=k,n=len(part),wrong=len(bad),second=sum(x['chosenSecond']for x in bad),other=sum(x['other']for x in bad),follow=sum(x['sourceHit']for x in bad),followNonSecond=sum(x['sourceHit']and not x['chosenSecond']for x in bad),opportunity=sum(x['sourceSecond']for x in part),weak=sum(x['weak']for x in bad)))
    table('rival_counts',totals)
    for x in totals:
        if x['panel']=='exact' or x['path']=='both' and x['panel']in ('all','strict','legacy','otherFruit'):print(x)
if __name__=='__main__':main()
