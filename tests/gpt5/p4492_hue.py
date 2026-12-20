"""Do effects of terminal clamps survive projecting out white vs all other colours?"""
from p4492_base import *
import p4492_path as path,p4492_white as failed
ROOT=BASE/'hue';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='1f4d3819b953c12aa5d4fc44375ac0699fe9859bb283d86fff2e1e33060f7470'
BAD='0327af65c625ad65f6ef8c5ab050df0e1bf6821fd04f64ff9a7b36df74c062e3'
def prior():
    failed.prior()
    need(file_sha(failed.D/'index.json')==BAD and read(failed.D/'index.json')['state']=='failed','failure')
def design():
    return plan92(__file__,'hue','校正拼接维度，剔除白色对其他十色的共同优势后，检验 B34/9998 与三块作用',
      '若 9998 的作用主要在白色方向，去该方向后原有特异性将不能复现。三块合计仍保留。',
      '沿用 P4455 对白色的先验，直接投影十一个色组分数，分开白色对比和其余十色。核对 9998 变化被何种对比解释。',
      'Post hoc exposed fixed D. Orthogonal decomposition: white-minus-rest and ten-color centered remainder. '
      'For interaction and part both forms and precisions: dominance if >.50 of squared 9998 '
      'clamp effect lower>.50 and larger than every other hue (descriptive max only). '
      'Ten centered scores require 9998 attenuation and excess over sham each >=.05 lower>0. '
      'Middle removal attenuation >=.10 lower>0. Also report all 11 single-hue shares, matched '
      'dose difference against same full denominator, first-color transitions and flower reference. '
      '4000 family bootstrap seed4475. CPU 900s 72MiB no edited model.',
      dict(parent=PAR,primary=9,bad=BAD,fix='Keep 11 per colour group, bypart matrix stores four groups per row.'),['p4492_predict.py','p4492_path.py','p4492_white.py'])
def ten(x):
    a=np.delete(x,9,axis=-1)
    return a-a.mean(-1,keepdims=True)
def white(x):return x[...,9:10]*np.sqrt(1.1)
def shares(x,f):
    den=(flat(x)**2).sum(1)
    a=x.reshape(85,-1,11)
    return [ratio(1.1*(a[:,:,j]**2).sum(1),den,f) for j in range(11)]
def one(x,d,f):
    z=x['c15'];u=x['unit'];c=x['sham'];m=x['c9']
    p=lambda v:align(d(v),d(z),f)
    unit=p(z-u);matched=p(c-u);middle=p(z-m)
    ok=lambda v,a:v[0]>=a and v[1]>0
    return dict(unit=unit,matched=matched,middle=middle,
           specific=ok(unit,.05) and ok(matched,.05),blocks=ok(middle,.10))
def run(q,s):save(D/'source.json',dict(grid=digest(q),index=PAR))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    f=fam(q);rows=cases92(q);colors=q['design']['colors']
    need(colors[9]=='white','index')
    out={};tab=[];summary=[]
    votes=lines(path.D)
    def column(k):return np.array([r[k] for r in votes])
    for k in ['native','tail32']:
        data=path.readout92(k);o=out[k]={}
        for i,name in enumerate(FRAMES):
            sl=rowslice(i);r=o[name]={}
            for tag,fn in [('record',lambda a:a),('part',bypart),('interaction',cross)]:
                x={v:fn(a[sl]).reshape(85,-1,11) for v,a in data.items()}
                z=x['c15'];u=z-x['unit']
                need(np.allclose((u*u).sum(),(ten(u)**2).sum()+(white(u)**2).sum()),'decomposition')
                sh=shares(u,f)
                w=sh[9]
                before=one(x,white,f);after=one(x,ten,f)
                m=shares(z-x['c9'],f)[9];target=shares(z,f)[9]
                dom=bool(w[1]>.5 and all(t[0]<w[0] for j,t in enumerate(sh) if j!=9))
                r[tag]=dict(ten=after,white=before,energy=dict(zip(colors,sh)),middle_white=m,target_white=target,
                            dominant=dom,total_white=align(white(u),white(z),f)[0]*target[0])
                summary.append(dict(frame=name,mode=k,metric=tag,unitWhite=w[0],largest=colors[np.argmax([v[0] for v in sh])],
                       dominant=dom,middleWhite=m[0],targetWhite=target[0],unit10=after['unit'][0],
                       excess10=after['matched'][0],middle10=after['middle'][0]))
            if k=='native':
                orig=column('self')[sl];ref=column('c15')[sl]
                gold=np.array([v['gold'] for v in rows[sl]])
                flower=np.array([v['field']=='flower' for v in rows[sl]])
                r['votes']={}
                for t in ['self','c15','unit','sham','c9']:
                    u=column(t)[sl]
                    r['votes'][t]=dict(flips=int((u!=ref).sum()),white=int(((u!=ref)&((ref==9)|(u==9))).sum()),
                        recovered=int(((ref!=orig)&(u==orig)).sum()),damaged=int(((ref==orig)&(u!=orig)).sum()),
                        reference=int(((u==gold)&flower).sum()))
    for j,v in enumerate(rows):
        d=data['c15'][j]-data['unit'][j]
        tab.append(dict(case=v['case_id'],noun=v['noun'],part=v['field'],gold=v['gold'] if v['field']=='flower' else -1,
                        **{t:votes[j][t] for t in ['self','c15','unit','sham','c9']},
                        white32=float(white(d)[0]),rest32=float(np.linalg.norm(ten(d)))))
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
