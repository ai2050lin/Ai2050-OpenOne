"""Native layer ledgers and independent scoring of the printed-label conflict panel."""
import p4773_stats as st
from p4773_stats import *
def extra(stage='cross'):
    d=read(R/(stage+'_input.json'));rows=d['rows'];a=np.load(R/stage/'part0.npz')
    assert not len(a['changed'])
    win=a['ids'][:,:,0];ok=win==tok[[voc.index(r['answer'])for r in rows],None]
    err=a['option'][:,:,0]-a['option'][:,:,2]
    z=a['z'][:,:,:2]
    st.clusters=np.array([r['entity']for r in rows])
    with (R/(stage+'_case_results.jsonl')).open('w',encoding='utf8')as fp:
        for k,r in enumerate(rows):
            v=dict(**r,row=k,run=run+'/'+stage,ids=d['seq'][k],top=a['natural_ids'][k].tolist(),winners=win[k].tolist(),correct=ok[k].tolist(),margin=err[k].tolist())
            fp.write(json.dumps(v,allow_nan=False)+'\n')
    results={}
    for key in ['country','city','total']:
        results[key]={}
        for flip in [0,1]:
            i=np.array([k for k,r in enumerate(rows)if (r['target']==key or key=='total')and r['flip']==flip and not r['ask']])
            dz=z[0]-np.roll(z[0],-1,axis=0)
            q=results[key][str(flip)]=dict(n=len(i),dz=[ci(v,i)for v in dz.T],
                excess=ci(abs(dz[:,0])-abs(dz[:,1]),i),arms={})
            for h,name in enumerate(arms):
                q['arms'][name]=dict(copy=int(ok[i,h].sum()),retrieve=int(ok[i+1,h].sum()),both=int((ok[i,h]&ok[i+1,h]).sum()),
                    changes=int((win[np.r_[i,i+1],h]!=win[np.r_[i,i+1],0]).sum()),error=float(abs(err[np.r_[i,i+1],0]-err[np.r_[i,i+1],h]).mean()))
            print(key,flip,len(i),np.round(q['dz'],3),[(t,q['arms'][t]['copy'],q['arms'][t]['retrieve'],q['arms'][t]['both'])for t in ['clean','joint','predict']])
    write(R/(stage+'_conclusion.json'),results)
def atlas():
    st.setup();a=st.a;release.mkdir(exist_ok=True,parents=True)
    docs=read(R/'conclusion.json');new=L['b31'][0];nu=L['units']
    vl=st.files[0]['direct'];oldatlas=base/'p4772/llama.json'
    nodes={}
    for h in range(2):
        layer=30+h;ids=sum(L['b'+str(layer)],[])if layer==30 else nu
        for k,u in enumerate(ids):
            role=('candidate'if k<16 else 'control')if layer==30 else ('old' if k<9 else 'candidate'if k<25 else 'control')
            node=nodes[f'B{layer}/U{u}']=dict(layer=layer,unit=u,column=k,role=role)
            if layer==31:node['direct']=vl[:,k].tolist()
    for l,h,c in [(23,13,25),(30,12,18)]:nodes[f'B{l}/H{h}']=dict(layer=l,head=h,peer=c)
    write(release/'llama.json',dict(schema='native-1.11',run=run,snapshot=doc['model'],parent=dict(path='../p4772/llama.json',sha=sha(oldatlas)),
           nodes=nodes,words=voc,arms=arms,panels=docs['panels'],demo=read(R/'demo_conclusion.json'),cross=read(R/'cross_conclusion.json'),
           evidence={k:sha(R/k)for k in ['demo_seal.json','demo/done.json','demo_conclusion.json','demo_case_results.jsonl','seal.json','cross_seal.json','verified.json','main/lock.json','main/done.json','cross/done.json','conclusion.json','cross_conclusion.json','case_results.jsonl','cross_case_results.jsonl']}))
    files=[]
    def table(name,header):
        p=(release/(name+'.csv')).open('w',newline='',encoding='utf8');files.append(p)
        w=csv.writer(p);w.writerow(header.split());return w
    act=table('units','set layer unit z jointZ meanAbsChange neg direct dropRms maxRow minRow')
    path=table('source','set layer path gate11873 gate10544 up11873 up10544')
    route=table('heads','set layer head region mass gate11873 gate10544 up11873 up10544')
    delta=table('branches','set layer branch dGate11873 dGate10544 dUp11873 dUp10544 dMargin absMargin')
    label=table('examples','row task natural joint predict restoredNew restoredNine text')
    scores=table('rank','layer unit rankScore rms')
    p=np.load(M/'part0.npz')
    for l in ['30','31']:
        for k in np.argsort(-p['rank'+l]):scores.writerow([l,k,p['rank'+l][k],p['rms'+l][k]])
    x=st.idx
    sets={t+'_'+k:x[(target[x]==t)&(task[x]==k)]for t in ['country','city']for k in tasks}
    sets.update(replay=x[task[x]=='replay'],replayCopy=x[(task[x]=='replay')&(ans[x]=='country')],replayTopic=x[(task[x]=='replay')&(ans[x]!='country')])
    for key,i in sets.items():
        vec=(vl[0]-vl[[voc.index(rr[k]['right'])for k in i]])/a['natural_rms'][i,None]
        for layer,units in [(30,sum(L['b30'],[])),(31,nu)]:
            v=a['z30'if layer==30 else'z']
            for k,u in enumerate(units):
                r=v[0,i,k];d=r-v[6,i,k]
                ac=[(r*vec[:,k]).mean(),np.sqrt(((d*vec[:,k])**2).mean())] if layer==31 else ['','']
                act.writerow([key,layer,u,r.mean(),v[6,i,k].mean(),abs(d).mean(),int((r<0).sum()),*ac,448+i[r.argmax()],448+i[r.argmin()]])
        for k,y in enumerate((a['proj'][i]/a['preRMS'][i,:,None]).mean(0)):
            path.writerow([key,(k-1)//2,'embed'if k==0 else 'attention'if k%2 else 'mlp',*y])
        for l,h,c in [(23,13,25),(30,12,18)]:
            for q in [h,c]:
                for b in range(6):
                    y=(a['p'+str(l)][i,q,b]/a['preRMS'][i]).mean(0)
                    route.writerow([key,l,q,b,a['mass'+str(l)][i,q,b].mean(),*y])
        v=(a['motion'][0,i]-a['motion'][1,i])/a['natural_rms'][i,None,None]
        for k,y in enumerate(v.mean(0)):delta.writerow([key,23+k//2,'mlp'if k%2 else'attention',*y,abs(v[:,k,-1]).mean()])
    for i in x:
        if (st.win[i,6]!=st.win[i,0])or(st.win[i,j('predict')]!=st.win[i,0]):
            label.writerow([448+i,task[i],*st.win[i,[0,6,j('predict'),j('new'),j('nine')]],rr[i]['text']])
    for f in files:f.close()
if __name__=='__main__':extra();extra('demo');atlas()
