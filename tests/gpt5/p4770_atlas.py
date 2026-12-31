"""Native projected input and exact direct logit decomposition for a preselected group."""
import p4770_stats as st
st.setup()
from p4770_stats import *
def partname(j):return 'embedding' if j==0 else 'B%d/%s'%((j-1)//2,('attn'if j%2 else 'mlp'))
def decomp():
    direct=(readout[city]-readout[co])*z[:,0,at]/a['rms'][:,0:1]
    norm=m[:,ix('off')]*(a['rms'][:,ix('off')]/a['rms'][:,0]-1)
    err=np.abs(d[:,ix('off')]-(direct.sum(1)+norm))
    assert err.max()<.001,float(err.max())
    return direct,norm,err
def tables():
    release.mkdir(exist_ok=True,parents=True)
    direct,norm,err=decomp();print('check',err.max())
    dimnames=['gate','up'];tok=doc['words']
    with (release/'structural.csv').open('w',newline='',encoding='utf8')as fp:
        w=csv.writer(fp);w.writerow(['unit',*tok,'city_minus_country','municipality_minus_nation','A_minus_B'])
        for u,v in zip(G8,readout.T):w.writerow([u,*v,v[0]-v[1],v[2]-v[3],v[4]-v[5]])
    with (release/'attention.csv').open('w',newline='',encoding='utf8')as fp:
        w=csv.writer(fp);w.writerow(['layer','head','region','meanProjectionNorm','meanWriteNorm','meanMass'])
        for l,h in enumerate(np.load(M/'part0.npz')['heads']):
            for k,name in enumerate(['name','choice']):
                for j in range(32):w.writerow([l,j,name,*h[k,:,j]])
    nodes={};preds={}
    for h,uid in enumerate(G8):
        nodes['B31/U'+str(uid)]=dict(unit=uid,memberOf=['P4769.category'],control=doc['groups'][7][h],traceCol=at[h],preRMSDirection=readout[:,h].tolist(),conditions={})
    for k,(j,h,peer)in enumerate(lock['heads']):
        nodes[f'B{j}/H{h}']=dict(source=['name','choice'][k],peer=f'B{j}/H{peer}',arm=['name','choice'][k])
    with (release/'paths.csv').open('w',newline='',encoding='utf8')as fp,(release/'effects.csv').open('w',newline='',encoding='utf8')as ef:
        w=csv.writer(fp);w.writerow(['panel','class','unit','branch','source','mean','sd','meanAbs'])
        e=csv.writer(ef);e.writerow(['panel','class','unit','n','gate','up','z','negative','nameAbsDz','choiceAbsDz','jointAbsDz','direct','singleOff','singleFlips','highZ','lowZ'])
        for name,mask in groups.items():
            preds[name]={}
            for k,c in enumerate(['city','country']):
                i=ids[mask&keep&(cls==k)]
                if not len(i):continue
                item=preds[name][c]=dict(direct=float(direct[i].sum(1).mean()),rescale=float(norm[i].mean()),maxerr=float(err[i].max()),
                    naturalCorrect=int(hit[i,0].sum()),massAndMagnitude=[a[hdr][i].mean(0).tolist()for hdr in ['head0','head1']])
                for h,uid in enumerate(G8):
                    rec=nodes['B31/U'+str(uid)]['conditions'];ind=ix('u'+str(uid));v=z[i,0,at[h]]
                    changed=[float(abs(z[i,ix(arm),at[h]]-v).mean())for arm in ['name','choice','both']]
                    high=int(i[v.argmax()])+640;low=int(i[v.argmin()])+640
                    e.writerow([name,c,uid,len(i),a['gate'][i,h].mean(),a['up'][i,h].mean(),v.mean(),(v<0).sum(),*changed,direct[i,h].mean(),d[i,ind].mean(),(win[i,ind]!=win[i,0]).sum(),high,low])
                    rec[name+'.'+c]=dict(n=len(i),z=float(v.mean()),direct=float(direct[i,h].mean()),single=ci(d[:,ind],i),changes=changed,high=high,low=low,paths={})
                    for j,n in enumerate(dimnames):
                        val=pr[i,:,h+8*j];means=val.mean(0);spread=val.std(0);mag=abs(val).mean(0)
                        rec[name+'.'+c]['paths'][n]=[[partname(b),float(means[b]),float(spread[b])]for b in np.argsort(-mag)[:4]]
                        for b in range(64):w.writerow([name,c,uid,n,partname(b),means[b],spread[b],mag[b]])
                if name in ['legacy','plain','alias','AB','BA']:
                    print(name,c,'direct/norm',np.round([item['direct'],item['rescale']],4),'per',np.round(direct[i].mean(0),3))
    return nodes,preds
def cases(run):
    with (R/'case_results.jsonl').open('w',encoding='utf8')as fp:
        for start in range(0,len(rows),640):
            p=np.load(M/f'part{start}.npz');primary=p['natural_ids'];legacy=p['legacy'].tolist()
            pre=p['prefix_ids'][:,0].reshape(-1,3);toks=doc['seq']
            for h,r in enumerate(rows[start:start+640]):
                j=h+start
                path=pre[legacy.index(h)].tolist()if h in legacy else None
                ex=dict(run=run,row=j,**r,inputIds=toks[j],region=doc['reg'][j],history=path,top=primary[h].tolist(),sampledPrefix=path==[220,16,13]if path else None,
                  greedyFirst=int(path[0]if path else primary[h,0]),file=f'main/part{start}.npz',index=h)
                if start:
                    i=j-640;ex.update(valid=bool(keep[i]),reached=bool(reached[i]),correct=hit[i].tolist(),topByArm=win[i].tolist(),margin=m[i].tolist(),selection=target[i].item())
                fp.write(json.dumps(ex,ensure_ascii=False,allow_nan=False)+'\n')
def main():
    assert (M/'done.json').exists()
    nodes,preds=tables()
    run='P4770/llama/'+sha(R/'seal.json')[:16]
    cases(run)
    parent=base/'p4769/llama.json'
    summ=read(R/'summary.json')
    write(R/'conclusion.json',dict(run=run,model=doc['model'],results=summ,terms=preds,scope='category output competition, within Llama English first-token tests',arms=arms))
    write(release/'llama.json',dict(run=run,schema='native-1.8',model='llama',snapshot=read(parent)['snapshot'],
        parent=dict(path='../p4769/llama.json',sha=sha(parent)),nodes=nodes,groups={'P4769.category':G8,'matched':doc['groups'][7],'union':doc['groups'][8]},labels=doc['words'],
        scope='zero based last query, B31 post-attention normalized Gate/Up and pre-Down product; see README for negative controls and interpretation',
        links={name:{c:v[c]['upstream']for c in ['city','country']}for name,v in summ.items()},arms=arms,
        evidence={k:sha(R/k)for k in ['case_results.jsonl','conclusion.json','main/done.json','main/lock.json','verified.json','seal.json','protocol.md']}))
if __name__=='__main__':main()
