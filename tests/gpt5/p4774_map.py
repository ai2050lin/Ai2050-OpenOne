"""Native response, activation and output ledgers; post-hoc all-competitor diagnostic."""
import p4774_stats as st
st.setup()
from p4774_stats import *
def main():
    release.mkdir(exist_ok=True,parents=True);handles=[]
    def tab(name,h):
        f=(release/(name+'.csv')).open('w',encoding='utf8',newline='');handles.append(f)
        w=csv.writer(f);w.writerow(h.split());return w
    branch=tab('sources','family set layer path g7212 g11873 g10544 u7212 u11873 u10544')
    heads=tab('heads','family set block head zone mass g7212 g11873 g10544 u7212 u11873 u10544')
    effect=tab('cells','family set arm neuron gate up z negativeZ n')
    leadtab=tab('leads','family set arm min max n flips lost gain')
    cases=tab('switches','row family set task target natural no7212 no11873 no10544 offThree H0 oldBoth predicted text')
    summary=read(R/'conclusion.json')['results'];scores={};atlas={}
    raw=a['option']*a['rms'][:,:,None]
    residue=raw[:,0]-raw[:,j('off7')]-sum(raw[:,0]-raw[:,j('off'+str(k))]for k in [1,2,4])
    assert abs(residue).max()<.001
    # Max over other vocabulary tokens is present even when music wins.
    competitor=np.where(a['ids'][:,:,0]==4731,a['ids'][:,:,1],a['ids'][:,:,0])
    alt=np.where(a['ids'][:,:,0]==4731,a['logits'][:,:,1],a['logits'][:,:,0])
    music=a['option'][:,:,2]-alt
    assert np.array_equal(music>0,win==4731)
    for family in ['country','rock']:
        cells={};scores[family]={};atlas[family]={}
        for cond in ['non','music','near']:
            mask=(fam==family)&((mode=='near')if cond=='near'else (mode=='tag')&(sem==int(cond=='music')))
            ii=ix[mask]
            for w0 in [0,1]:
                for q0 in [0,1]:
                    cells[cond+str(w0)+str(q0)]=ii[(word[ii]==w0)&(opt[ii]==q0)]
            o=scores[family][cond]={}
            for key in ['clean','off1','off2','off4','off7','ctl7','cut','peer','old','all','cut_one','old_pred','all_three']:
                k=j(key)
                for x,y in [(0,.5),(.5,1),(1,2),(2,4),(4,np.inf)]:
                    i=ii[(lead[ii]>=x)&(lead[ii]<y)]
                    leadtab.writerow([family,cond,key,x,y,len(i),sw[i,k].sum(),(ok[i,0]&~ok[i,k]).sum(),(~ok[i,0]&ok[i,k]).sum()])
                o[key]=dict(n=len(ii),musicMargin=float(music[ii,k].mean()),absError=float(abs(music[ii,k]-music[ii,0]).mean()),
                   wordHits=int(ok[ii[::2],k].sum()),topicHits=int(ok[ii[1::2],k].sum()),gainedMusic=int(((win[ii,k]==4731)&(win[ii,0]!=4731)).sum()),
                   lostMusic=int(((win[ii,k]!=4731)&(win[ii,0]==4731)).sum()))
            idx=ii[sw[ii,j('off1')]]
            o['switchAlternatives']=dict(sorted(__import__('collections').Counter(map(str,competitor[idx,0])).items()))
            for i in ii:
                if sw[i].any():cases.writerow([256+i,family,cond,task[i],ans[i],*win[i,[0,j('off1'),j('off2'),j('off4'),j('off7'),j('cut'),j('old'),j('old_pred')]],rr[i]['text']])
        regions={}
        for l,h in [(28,0),(28,20),(23,13),(30,12)]:
            v=np.concatenate([p['p'+str(l)][:,h]for p in files])
            mass=np.concatenate([p['mass'+str(l)][:,h]for p in files])
            regions[(l,h)]=(v/a['preRMS'][:,:,None],mass)
        for name,i in cells.items():
            for h,key in enumerate(arms[:11]):
                for k,uid in enumerate(anchor):effect.writerow([family,name,key,uid,g[h,i,k].mean(),u[h,i,k].mean(),z[h,i,k].mean(),(z[h,i,k]<0).sum(),len(i)])
            for k,t in enumerate((a['proj'][i]/a['preRMS'][i,:,None]).mean(0)):
                branch.writerow([family,name,(k-1)//2,'embed'if not k else 'attention' if k%2 else 'mlp',*t])
            for (l,h),(v,mass)in regions.items():
                for k,r in enumerate(v[i].mean(0)):heads.writerow([family,name,l,h,k,mass[i,k].mean(),*r])
        # Exact normalized gap accounting, including final denominator change of the B31 MLP input.
        i=cells['non00'];p=a['proj'];r=a['preRMS'][:,0];b=i+8
        avg=.5*(1/r[b]+1/r[i])
        mix=(p[b]-p[i])*avg[:,None,None]
        scale=.5*(p[b]+p[i]).sum(1)*(1/r[b]-1/r[i])[:,None]
        gap=mix.sum(1)+scale
        assert abs(gap-np.c_[g[0,b]-g[0,i],u[0,b]-u[0,i]]).max()<.001
        chunks={'embed':mix[:,0]}
        for l,h in [(0,7),(8,13),(14,19),(20,27),(28,30),(31,31)]:
            for side in [1,2]:chunks[f'{l}-{h}'+('att'if side==1 else'mlp')]=mix[:,2*l+side:2*h+side+1:2].sum(1)
        chunks['rms']=scale
        atlas[family]=dict(gap=gap.mean(0).tolist(),pieces={k:v.mean(0).tolist()for k,v in chunks.items()},head28=((regions[(28,0)][0][b]-regions[(28,0)][0][i]).mean(0)).tolist())
    for h in handles:h.close()
    write(release/'competition.json',dict(full=scores,additiveResidual=float(abs(residue).max())))
    write(release/'formation.json',atlas)
    oldatlas=base/'p4773/llama.json'
    nodes={f'B31/U{h}':dict(unit=h,column=units.index(h),static=files[0]['direct'][:,units.index(h)].tolist(),role='anchor'if h in anchor else'matched')for h in anchor+control}
    for b,h,c in [(28,0,20),(23,13,25),(30,12,18)]:nodes[f'B{b}/H{h}']=dict(layer=b,head=h,peer=c)
    write(release/'llama.json',dict(schema='native-1.12',parent=dict(path='../p4773/llama.json',sha=sha(oldatlas)),run=run,model=doc['model'],words=words,nodes=nodes,results=summary,select=read(R/'select_conclusion.json'),
          evidence={k:sha(R/k)for k in ['verified.json','seal.json','main/lock.json','main/done.json','case_results.jsonl','conclusion.json','select_seal.json','select/done.json','select_case_results.jsonl','select_conclusion.json']}))
if __name__=='__main__':main()
