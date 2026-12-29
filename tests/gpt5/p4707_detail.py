from p4707_score import *
import json
def details(tag):
    root=R/tag[0]
    doc=read(R/f'{tag}.json')
    ep=dict(np.load(root/'endpoints.npz'))
    cal=np.load(root/'cal.npy').argmax(1).reshape(32,3)
    base=ep['base'].argmax(1)
    out={}
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8')as stream:
        for i,row in enumerate(doc['binary']+doc['three']):
            print(json.dumps(dict(model=tag,id=i,text=row['text'],slot=row['slot'],group=row['g'],mode=row.get('mode','binary'),winners={k:colors[v[i].argmax()] for k,v in ep.items()})),file=stream)
    for layer in [8,14]:
        info=out[str(layer)]={}
        scores=read(R/f'{tag}_stats.json')[str(layer)]
        s=str(layer)
        for mode in ['binary','near','exact','null','letters']:
            tri=mode!='binary'
            sel=np.load(root/f'{"three"if tri else "binary"}{layer}.npz')
            rows=doc['three']if tri else doc['binary']
            sub=np.array([j for j,row in enumerate(rows) if row.get('mode','binary')==mode])
            ids=sub+(256 if tri else 0)
            data=scores[str(tri)][mode]
            score=sel['score'][sub]
            wanted=np.array([rows[i]['slot']for i in sub])
            old=center(ep['base'][ids]);whole=center(ep[s+'whole'][ids])-old
            def ratio(key):return float(np.linalg.norm(sel[key][sub])/np.linalg.norm(score))
            x=info[mode]=dict(rmsDrop=ratio('drop'),flipKept=float((sel['flip'][sub].argmax(1)==score.argmax(1)).mean()))
            if data['margin']['control'][1]>0:x['share']=data['margin']['net'][0]/data['margin']['control'][0]
            for key in ARMS:
                v=center(ep[s+key][ids])-old
                x[key]=dict(projection=ci(total(v*whole)/total(sq(whole))),
                    length=ci(np.sqrt(total(sq(v))/total(sq(whole)))),
                    flips=ci(total(base[ids]!=ep[s+key][ids].argmax(1))/len(ids)))
            if not tri:
                ref=np.array([cal[row['g'],0 if row['chosen']else 2]for row in rows])
                j=np.arange(len(ref))^1
                valid=(ref!=ref[j])&(base[ids]==ref)&(base[ids[j]]==ref[j])
                x['qualified']=int(valid.sum())
                x['opposite']={key:int((valid&(ep[s+key][ids].argmax(1)==ref[j])).sum())for key in ARMS}
            else:
                detail={}
                cols=np.array([cal[rows[i]['g'],rows[i]['order']]for i in sub])
                good=cols.min(1)!=cols.max(1)
                success=cols==base[ids,None]
                val=1.5*success[np.arange(len(ids)),wanted]-.5*success.sum(1)
                subgroups={'slot'+str(j):wanted==j for j in range(3)}
                if mode=='near':
                    cue=np.array([relations[rows[i]['fam']][1].split()[rows[i]['cue']] for i in sub])
                    subgroups.update({k:cue==k for k in np.unique(cue)})
                for key,m in subgroups.items():
                    detail[key]=dict(n=int(m.sum()),acc=ci(total(m*(score.argmax(1)==wanted))/total(m)),
                        behavior=ci(total(m*good*val)/total(m*good)))
                x['words']=detail
    write(R/f'{tag}_detail.json',out)
    for l in ['8','14']:
        a=out[l]['binary']
        print(tag,l,a['qualified'],a['opposite'],'drop RMS',round(a['rmsDrop'],5),'P',np.round(a['drop']['projection'],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:details(tag)
