"""Join primary 22-arm readouts and independent greedy replays, update versioned atlas."""
import p4768_stats as st
st.setup()
from p4768_stats import *
import re
def continuations():
    lookup=collections.defaultdict(dict)
    for split in ['training','held']:
        for r in read(G/(split+'.json')):
            assert r['tid']==r['natural']==r['ids'][0]
            lookup[r['pos']][r['arms'][0]]=dict(ids=r['ids'],text=r['text'])
    pred=read(G/'forecast.json')
    L=[lookup[N+i]for i in pred['heldRows']]
    def tally(A):
        c=[x['clean']['ids']for x in A]
        damaged=np.array([x['cutBoth']['ids']!=z for x,z in zip(A,c)])
        ret={}
        for a in L[0]:
            q=[r[a]['ids']for r in A]
            diff=np.array([x!=y for x,y in zip(c,q)])
            ret[a]=dict(n=len(A),changed=int(diff.sum()),sameFirstLaterDiff=sum(x[0]==y[0]and x!=y for x,y in zip(c,q)),
                restored=int((damaged&~diff).sum()),new=int((~damaged&diff).sum()),space=sum(x[0]==220 for x in q),
                one=sum(x[:2]==[220,16]for x in q),digit=sum(bool(re.match(r'^\s*\d',x[a]['text']))for x in A),
                numbered=sum(bool(re.match(r'^\s*1[.)、．]',x[a]['text']))for x in A))
        return ret
    ans={'all':tally(L),'split':{},'neighbor':{}}
    for a,x in zip(['emb','hs8','hs14'],pred['predictions']):
        ans['neighbor'][a]=[sum(u[:k]==z['clean']['ids'][:k]for u,z in zip(x,L))for k in [1,8]]
    for l in range(3):
        for k in range(2):
            ans['split'][LANG[l]+str(k)]=tally([x for i,x in zip(pred['heldRows'],L)if lang[i]==l and style[i]==k])
    return lookup,ans
def publish():
    assert (G/'done.json').exists()
    dec,b=continuations()
    stats=read(R/'stats.json');stats['decode']=b
    stats['byTask']={}
    for kk in [lang,task]:
        for l in range(3):
            v=held[kk[held]==l]
            e=f['otherStyleGap']
            stats['byTask'][(LANG if kk is lang else attr)[l]]=dict(n=len(v),compression=ci(e[:,0]-e[:,ix('fmtCut')],v),
                vsPeer=ci(e[:,ix('fmtCtl')]-e[:,ix('fmtCut')],v),vsWrong=ci(e[:,ix('fmtWrong')]-e[:,ix('fmtCut')],v),
                changes=int((win[v,0]!=win[v,ix('fmtCut')]).sum()))
    stats['run']='P4768/llama/'+sha(R/'seal.json')[:16]
    stats['selection']=sel
    stats['interpretation']={'format':'B14/H12 instruction source causal for format margin in this panel','object':'B19/H27 specificity unsupported','B29':'joint restoration failed','limits':'no unique correct answers. Not a claim about object identity or instruction compliance.'}
    write(R/'conclusion.json',stats)
    pr=np.load(M/'prediction.npz');t=dict(np.load(M/'train.npz'))
    with (R/'case_results.jsonl').open('w',encoding='utf8')as stream:
        for j,row in enumerate(rows):
            z=dict(row=j,**row,ids=d['seq'][j],reg=d['reg'][j],decode=dec.get(j),reference='open, full vocabulary argmax',run=stats['run'])
            if j<N:
                z.update(natural={k:t[k][j].tolist() for k in ['ids','logit','sp','gap','number','z']})
            else:
                i=j-N
                z.update(held=i,comparisonRows=[int(N+partner[i])if partner[i]!=i else None,N+(i^1),N+i//6*6+(i%6+2)%6],
                    pred=pr['pred'][:,i].tolist(),peer=pr['near'][:,i].tolist(),arms={k:{q:f[q][i,h].tolist()for q in ['ids','logit','sp','gap','number','terminal','partnerGap','otherStyleGap','otherTaskGap']}for h,k in enumerate(arms)})
            stream.write(json.dumps(z,ensure_ascii=False,allow_nan=False)+'\n')
    parent=base/'p4767/llama.json';old=read(parent)
    nodes={k:dict(parentNode=k,structural=old['nodes'].get(k,{}).get('structural'),effect=stats['new']['arms'][a],scope=a)for k,a in [('B31/H14','head14Off'),('B31/U4790','terminalOff'),('B31/U5099','terminalOff')]}
    groups={'P4768.terminal':dict(ids=['B31/U4790','B31/U5099'],arm='terminalOff',restore='terminalBack')}
    for r,a,control in [('object','obj','unconfirmed'),('format','fmt','confirmed for format margin')]:
        j,h,m=sel[r]
        nodes[f'B{j}/H{h}']=dict(source=r,arm=a+'Cut',peer=f'B{j}/H{m}',controls=[a+'Ctl',a+'Wrong'],scope=control,
                                 effect=stats['new']['arms'][a+'Cut'],regions=['object','question','format','other'])
        nodes[f'B{j}/H{m}']=dict(scope='scaled full head peer',arm=a+'Ctl')
    for ixg,(g,a,r)in enumerate([('objects','objGroup','objBack'),('formats','fmtGroup','fmtBack'),('ctrl','groupCtrl','ctrlBack')]):
        members=[f'B29/U{i}'for i in sel[g]];name='P4768.'+g
        groups[name]=dict(ids=members,arm=a,restore=r,effect=stats['new']['arms'][a])
        for col,k in enumerate(members):
            h=8*ixg+col
            nodes[k]=dict(memberOf=[name],column=h,meanZ=float(f['raw'][held,0,h].mean()),negative=int((f['raw'][held,0,h]<0).sum()),discovery=t['groups'][4,:,sel[g][col]].tolist(),scope='group effect only')
    release.mkdir(exist_ok=True,parents=True)
    write(release/'llama.json',dict(schema='native-1.6',model='llama',snapshot=old['snapshot'],run=stats['run'],parent=dict(path='../p4767/llama.json',sha=sha(parent)),
       scope='zero-based last prompt colon 25. pre-O head, pre-Down z. new template primary, 64 held objects.',nodes=nodes,groups=groups,
       links={k:stats['new'][k]['vs'] for k in columns},arms=arms,verdict=stats['interpretation'],
       evidence={k:sha(R/k)for k in ['case_results.jsonl','conclusion.json','main/scores.npz','main/lock.json','decode/held.json','verified.json','seal.json','decode_seal.json']}))
    print(b['all'],b['neighbor'])
if __name__=='__main__':publish()
