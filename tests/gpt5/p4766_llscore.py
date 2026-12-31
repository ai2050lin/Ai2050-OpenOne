from p4766_score import *
import re,csv
def gen():
    data=read(R/'generation/full.json')
    for r in data:
        text=r['output'].split('<|end_of_text|>')[0].strip()
        x,y=r['answer'],r['other']
        line=text.splitlines()[0] if text else ''
        words=re.findall('[A-Za-z]+',line.lower())
        choice=next((q for q in words if q in (x,y)),None)
        digit=re.fullmatch(r'([12])[.)]?',line)
        r.update(complete=r['stop']!='limit',exact=line==x,first=words[:1]==[x],choice=choice,only1=line=='1',ordinal=bool(digit and int(digit[1])==r['order']+1),
          has1=line.startswith('1'),line=line,contains=x in words)
    def tab(a):
        return dict(n=len(a),**{k:sum(int(r[k])for r in a)for k in ('complete','exact','first','contains','has1','only1','ordinal')},
          material=sum(r['choice']==r['answer']for r in a),rival=sum(r['choice']==r['other']for r in a),
          full1=sum(r['complete']and r['only1']for r in a),stops=dict(collections.Counter(r['stop']for r in a)),
          order=[dict(n=len(b),first=sum(r['first']for r in b),one=sum(r['only1']for r in b),ordinal=sum(r['ordinal']for r in b))for k in [0,1]for b in [[r for r in a if r['order']==k]]])
    for r in data:r['group']='old'if r['origin']=='old'else ('numbered'if r['numbers']else 'plain')
    out={o:{arm:tab([r for r in data if r['group']==o and r['arm']==arm])for arm in ('clean','off','ctrl')}for o in ('old','plain','numbered')}
    write(R/'generation_report.json',out)
    return data,out
def metric(f,n):
    F=np.logaddexp(f['copy'],f['syn'])-f['space'];C=f['copy']-f['syn']
    vals=dict(F=F[::16],C=(C[::2]-C[1::2]).reshape(n,8,-1).mean(1),Cplain=(C[::16]-C[1::16]),copy=C[::16],syn=C[1::16],space=f['space'][::16])
    return vals
def rowsAndData():
    from p4766_members import panel
    d=read(R/'llama.json');rr=panel(d)
    f=[dict(np.load(R/'llama'/name))for name in ['discovery.npz','held_old.npz']]
    return rr,d,f
def score():
    rr,d,(x,y)=rowsAndData();g=read(R/'llama/selection.json')
    h={k:v[:-120]for k,v in y.items()};o={k:v[-120:]for k,v in y.items()}
    v=metric(h,72);u=metric(x,28)
    results={};arms=d['arms']
    for i,name in enumerate(arms):
        one={};ctrl=arms.index(name.replace('Off','Ctrl'))if name.endswith('Off')else 3
        for k,z in v.items():
            one[k]=dict(absolute=estimate(z[:,i]),delta=estimate(z[:,i]-z[:,0]),ctrl=estimate(z[:,i]-z[:,ctrl]),rescue=estimate(z[:,i]-z[:,2]))
        for k,ix in dict(held=np.arange(1152),plain=np.arange(0,1152,16),bothOrders=np.arange(0,1152,2)[np.arange(576)%8<2],numbered=np.arange(4,1152,16),response=np.arange(8,1152,16),copy=np.arange(0,1152,2),syn=np.arange(1,1152,2)).items():
            hit=h['ids'][ix,i]==np.array([d['ref'if rr[448+j]['role']==0 else 'literal'][448+j]for j in ix])
            one[k+'Hits']=[int(hit.sum()),len(ix),int((h['ids'][ix,i]==220).sum()),int((h['ids'][ix,i]==16).sum())]
        one['old']=[int((o['ids'][:,i]==d['ref'][-120:]).sum()),int((o['ids'][:,i]==220).sum())]
        results[name]=one
    mem=[]
    for a,(j,id)in enumerate(d['units']):
        z=results['single'+str(a)]
        mem.append(dict(index=a,unit=f'B{j}/U{id}',group=next((k for k,vv in g['groups'].items()if a in vv),'rest'),fDiscovery=g['signedF'][a],cDiscovery=g['signedC'][a],**{k+nm:val for k in ['F','C']for nm,val in zip(['','Low','High'],z[k]['delta'])},oldSpace=z['old'][1],heldSpace=z['plainHits'][2]))
    with (R/'members.csv').open('w',encoding='utf-8-sig',newline='')as stream:
        c=csv.DictWriter(stream,list(mem[0]));c.writeheader();c.writerows(mem)
    assert np.allclose([q['fDiscovery']for q in mem],(u['F'][:,6:]-u['F'][:,0:1]).mean(0),atol=1e-6)
    # Interaction of disjoint early & late blocks. Diagnostic only.
    interaction={k:estimate(z[:,2]+z[:,0]-z[:,4]-z[:,5])for k,z in v.items()}
    report=dict(groups=g['groups'],members=mem,arms=results,nonadditive=interaction)
    write(R/'llama_report.json',report)
    for a in [*arms[:6],*arms[-6:]]:
        r=results[a];print(a,r['old'],r['plainHits'],r['copyHits'],r['synHits'],*[np.round(r[k]['delta'],3).tolist()for k in ['F','C']])
    print(g['groups'],interaction['F'])
if __name__=='__main__':
    if 'gen'in sys.argv:
        rows,r=gen();print(r['old']);print([(z['row'],z['output'][:60])for z in rows[:10]])
    else:score()
