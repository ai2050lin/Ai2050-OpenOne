"""Post-hoc negative controls. Same target colour scored for either source."""
from p4799_stats import *
def main():
    d=read(R/'test.json');s=read(R/'stats.json');b=checked('base');z={}
    for fn in ('responses','follow'):
        g=collections.defaultdict(dict)
        for x in csv.DictReader((atlas/(fn+'.csv')).open(encoding='utf-8-sig')):
            g[int(x['case'])][x['arm']]=x
        z[fn]=g
    g=z['follow'];q=z['responses'];rows=[]
    for c in s['groups']['different']:
        r=g[c];a=r['natural'];i=int(a['seq'])
        row=dict(case=c,name=a['name'],slot=a['slot'],label=a['label'],family=a['family'],offLoss=r['off']['held']=='False',z=a['z'],wrongZ=r['keepWrong']['setZ'],matched=d['info'][c]['matched'])
        for k in ['keep0','keepMean','keepWrong','keepOther','restoreWrong0','restoreTrue0']:row[k]=r[k]['held']=='True'
        for k in ['mean','wrong','wrongUp','wrongGate','sd','ss','unit0']:row[k]=q[c][k]['held']=='True'
        if row['matched']:
            sd=d['info'][c]['sd'];ss=d['info'][c]['ss'];target=b[sd]['label']
            row.update(sdName=b[sd]['name'],ssName=b[ss]['name'],sdColor=target)
            assert b[i]['label']!=target and b[ss]['label']==b[i]['label']
            for k in ['addSS','addSD','intactVsd','intactVss','keepSD','fixSD']+[p+str(j)for p in ('only','same','skip')for j in range(26,36)]:
                row['hit'+k]=r[k]['color']==target
        rows.append(row)
    table('specificity',rows)
    out={}
    for k in ['negative','positive','injured']:
        a=[r for r in rows if (r['offLoss'] if k=='injured'else (float(r['z'])<0)==(k=='negative'))]
        print(k,len(a),sum(float(r['z'])<0 for r in a),sum((float(r['z'])*float(r['wrongZ']))>0 for r in a))
    for key,x,y in [('heads','intactVsd','intactVss'),('B36','addSD','addSS')]+[('B'+str(j),'only'+str(j),'same'+str(j))for j in range(26,36)]:
        for panel in ['all','nonApple']:
            a=[r for r in rows if r['matched']and(panel=='all'or r['family']!='apple')]
            yes=[r for r in a if r['hit'+x]];no=[r for r in a if r['hit'+y]]
            out[key+panel]=dict(n=len(a),sd=len(yes),ss=len(no),both=sum(r['hit'+y]for r in yes),contrastFamilies=sorted(set(r['family']for r in yes if not r['hit'+y])))
    write(R/'specificity.json',out)
    print({k:v for k,v in out.items() if k.startswith(('B26','heads','B36'))})
    print('wrong case overlap',[(k,sum(r['wrong']and r[k] for r in rows if r['offLoss'])) for k in ['keep0','keepWrong','mean','restoreWrong0']])
if __name__=='__main__':main()
