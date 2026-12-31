"""Post hoc, descriptive. One direction per paired prompt in N-L, both for output."""
from p4797_stats import *
def load_cases():
    g=collections.defaultdict(dict)
    for line in (R/'case_results.jsonl').read_text('utf8').splitlines():
        x=json.loads(line)
        if x['stage']!='base':g[x['case']][x['arm']]=x
    return g
def main():
    g=load_cases();st=read(R/'stats.json');d=read(R/'test.json')
    z=np.load(R/'route/trace.npz')
    rows=[];units=[];arms=['natural','q','k','l','qk','ql','kl','qkl']
    for i,y in g.items():
        a=y['natural'];u=z['grid'][a['row']].astype(float)
        assert abs(u[:,:,2]-1/(1+np.exp(u[:,:,1]-u[:,:,0]))).max()<1e-5
        assert abs(u[5,:,0]-u[1,:,0]).max()<1e-5 and abs(u[5,:,1]-u[3,:,1]).max()<1e-5
        for h,head in enumerate(d['heads']):
            q=u[1,h,0]-u[0,h,0];l=u[0,h,1]-u[3,h,1]
            rows.append(dict(case=i,root=a['root'],form=a['form'],name=a['name'],part=a['part'],head=head,deltaN=q,minusDeltaL=l,
                logOddsChange=q+l,oppose=q*l<0,attenuate=abs(q+l)<abs(q),interactionQK=u[4,h,0]-u[2,h,0]-q,
                **{arm:y[arm]['margin'] for arm in arms},outputQL=y['ql']['dm']-y['q']['dm']-y['l']['dm']))
    save(atlas/'competition.csv',rows)
    for j,team in d['teams'].items():
        nodes=z['nodes'+j]
        for u,neuron in enumerate(team['units']):
            ids=st['groups']['all'][::2]
            arr=np.array([nodes[g[i]['natural']['base'],:3,u] for i in ids],float)
            ref=np.array([nodes[g[i+1]['natural']['base'],2,u] for i in ids],float)
            act=arr[:,2];p=np.argmax(abs(act))
            units.append(dict(block=j,id=neuron,rank=u+1,pairs=len(ids),pos=int((act>0).sum()),gateSD=arr[:,0].std(),upSD=arr[:,1].std(),zSD=act.std(),peak=act[p],peakName=g[ids[p]]['natural']['name'],maxPartGap=abs(act-ref).max()))
    save(atlas/'profile.csv',units)
    result={}
    for group,idx in st['groups'].items():
        lines=[a for a in rows if a['case']in idx and a['case']%2==0]
        dif=[i for i in idx if not g[i]['q']['held']and g[i]['ql']['held']]
        result[group]=dict(n=len(lines),oppose=sum(int(a['oppose'])for a in lines),attenuate=sum(int(a['attenuate'])for a in lines),recovered=dif,head={str(head):sum(int(a['oppose'])for a in lines if a['head']==head)for head in d['heads']},
            cases=[i for i in idx if not g[i]['q']['held']])
    ids=st['groups']['matched']
    for k in ['vAlias','vWrong','alias','wrong']:
        e=[i for i in ids if i%2==0 and g[i]['natural']['root']!='watermelon']
        result[k]=dict(pairN=len(e),joint=sum(g[i][k]['held']and g[i+1][k]['held']for i in e))
    result['profile']=dict(n=len(units),maxDiff=float(max(a['maxPartGap']for a in units)),signChange=sum(0<a['pos']<a['pairs']for a in units))
    write(R/'map.json',result);print(result)
if __name__=='__main__':main()
