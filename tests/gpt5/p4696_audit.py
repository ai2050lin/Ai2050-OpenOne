"""Recount event and response statistics without relying on summary outputs."""
from p4696_stats import *
import p4696_stats as stats
import re
from PIL import Image
tags=('qwen','glm','llama')
def audit():
    last=''
    prompts=read(B/'qwen.json')
    for tag,folder in [('qwen',B),('glm',B),('llama',B),('llama',B/'aligned')]:
        if tag=='llama' and folder==B:
            for name,h in read(B/'lt/done.json').items():assert sha(B/'lt'/name)==h
            trace=(B/'lt/progress.log').read_text()
            assert trace[:19]>last and 'complete 100/100' in trace
            last=trace.splitlines()[-1][:19]
        stats.B=folder
        doc,z,p=load(tag)
        path=folder/tag[0]
        assert doc['edges']==prompts['edges']
        for row,ref in zip(doc['rows'],prompts['rows'],strict=True):
            assert row['word']==ref['word']
            assert (row['text']==ref['text'])==(tag!='llama' or folder!=B)
        log=(path/'progress.log').read_text()
        assert log[:19]>last and 'complete 100/100'in log
        last=log.splitlines()[-1][:19]
        audit=read(path/'audit.json')
        assert max(audit['errors'].values())<.005 and len(set(sum(audit['cols'],[])))==48
        assert (path/'lock.json').stat().st_mtime<(path/'arms.npz').stat().st_mtime
        words={r['word']for r in doc['rows']}
        assert len(words)==452
        for bank in [train/'qwen.json',prev/'qwen.json',prior/'qwen_known.json',prior/'qwen_new.json']:
            ref=read(bank)
            assert not words.intersection(r['word']for r in (ref if type(ref)==list else ref['rows']))
        i,j=np.array(doc['edges']).T
        assert len(i)==2712 and np.all(i//4==j//4) and np.all(i!=j) and len(set(zip(i,j)))==len(i)
        assert np.array_equal(z['focus'],np.flatnonzero(i%8<4))
        for key,v in p.items():
            if not key.endswith('_55'):assert np.allclose(margins(v),p[key+'_55'])
        assert np.allclose(p['four'],contrast(p['joint'],cells(226)))
        assert np.allclose(p['interaction'],split(p['joint']))
        assert all(np.isfinite(a).all()for a in z.values())
        summary=read(folder/f'{tag}_analysis.json')
        ref=z['base'].astype(float)
        a,b,c=ref[i].argmax(1),ref[j].argmax(1),z['dynamic'].argmax(1)
        r,s,t=p['natural'][i].argmax(1),p['donor'].argmax(1),p['joint'].argmax(1)
        third=(a!=b)&(c!=a)&(c!=b)
        guessed=(r!=s)&(t!=r)&(t!=s)
        lo=np.sort(ref[j],axis=1)
        for label,mask in [('all',i>=0),('low',lo[:,-1]-lo[:,-2]<=1)]:
            for name,event in [('third',third),('strict',(a!=c)&(a==r)&(c==t)),('changes',a!=c),('thirdTP',guessed&third),('thirdFP',guessed&~third),('thirdExact',third&(a==r)&(b==s)&(c==t))]:
                assert (mask&event).sum()==summary['score'][label]['joint'][name]
        grid=[]
        rows={v:k for k,v in enumerate(zip(i,j))}
        for off in range(0,len(ref),4):
            for a,b in combinations(range(off,off+4),2):
                u,v=sorted(set(range(off,off+4))-{a,b})
                grid.append([rows[a,u],rows[a,v],rows[b,u],rows[b,v]])
        def four(k):
            x=z[k][grid].astype(float)
            return margins(x[:,0]-x[:,1]-x[:,2]+x[:,3])
        ref=four('dynamic')
        for key in ('A','B','AB','C','AC','BC'):
            rec=1-np.sum((ref-four(key))**2)/np.sum(ref**2)
            assert abs(rec-summary['window'][key]['recovery'][0])<1e-8
        take=np.arange(len(grid))%12<6
        focus=ref[take]
        compact=np.searchsorted(z['focus'],np.asarray(grid)[take])
        for key in ('A','B'):
            for mode,metric in [('save','recovered'),('wrong','wrong')]:
                terms=z[mode+key][compact].astype(float)
                result=margins(terms[:,0]-terms[:,1]-terms[:,2]+terms[:,3])
                rec=1-np.sum((focus-result)**2)/np.sum(focus**2)
                assert abs(rec-summary['window']['rescue'+key][metric][0])<1e-8
        for key in ('A','B','AB'):
            y=z['dose'+key].astype(float)
            assert y.shape==(226,2,11,11)
            w=y[:,0]-y[:,1]
            x=margins((w-w[:,5:6]).reshape(-1,11)).reshape(226,11,55)
            for k in range(1,6):
                pred=(x[:,6]-x[:,4])*2**(k-1)/2
                quad=(x[:,6]+x[:,4])*4**(k-1)/2
                target=x[:,[5-k,5+k]]
                for n,v in [('linear',np.stack([-pred,pred],1)),('quadratic',np.stack([quad-pred,quad+pred],1))]:
                    rec=1-np.sum((target-v)**2)/np.sum(target**2)
                    assert abs(rec-summary['dose'][key][k-1][n][0])<1e-7
        print(tag,log[:19],read(path/'lock.json')['time'],last,max(audit['errors'].values()),*[max(map(float,re.findall(k+r'=([0-9.]+)',log)))for k in ('peak','shared')])
    for name in ['window','rescue','dose','predict','case','diagnostic']:
        with Image.open(B/(name+'.png')) as im:im.verify()
if __name__=='__main__':
    audit()
    f=B/'final.json'
    if '--seal' in sys.argv:
        assert not f.exists() and (B/'README.md').exists()
        files=sorted([p for p in B.rglob('*')if p.is_file()]+list((ROOT/'tests/gpt5').glob('p4696_*.py')))
        write(f,dict(phase=4696,n=len(files),time=time.strftime('%F %T'),offline=True,size=sum(p.stat().st_size for p in files),files={p.relative_to(ROOT).as_posix():sha(p)for p in files}))
    if f.exists():
        doc=read(f)
        assert all(sha(ROOT/k)==h for k,h in doc['files'].items())
        print(doc['n'],doc['size'],sha(f))
