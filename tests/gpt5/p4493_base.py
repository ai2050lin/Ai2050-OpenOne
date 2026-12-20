"""P4493. Single-name fixed signal and colour contrasts independent of white."""
from p4492_base import *
import p4492_base as old92,p4492_predict as oldpred,p4492_link as link,p4492_path as path92,p4492_hue as hue
BASE=old92.BASE.parent/'p4493'
REF93='54358ade03d034ac54ef5ed0bf566592bc6202aaf6e8b234a1a30b8332344802'
EX93=['p4492_predict.py','p4492_base.py','p4492_link.py','p4492_path.py','p4492_hue.py',
      'p4492_white.py','p4492_stress.py','p4492_verify.py','p4493_base.py']
def plan93(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan92(entry,key,title,hyp,method,rule,dict(parent92=REF93,**settings),EX93+list(extra),gpu)
    plan['title']=plan['title'].replace('P4492','P4493')
    k='p4493-'+key
    plan['dataset'].update(id=k,exposure='P4492 known 85 genera, 44 test families with two forms, 47 separate dev genera. No new blind set.')
    plan['analysis']['method_version']=k+'-v1'
    plan.update(objective=hyp,alternatives='单元幅度、白色主效应、一般二阶预测、下游重算、位置数和权重之差、数值误差。')
    validate_plan(plan)
    return plan,q,s
def prior93():
    need(file_sha(old92.BASE/'audit.json')==REF93,'P4492')
    z=read(old92.BASE/'audit.json')
    need(z['script']==file_sha(HERE/'p4492_verify.py'),'audit')
    prior92()
    for k,v in z['stages'].items():
        d=old92.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             file_sha(d.parent/'preflight.json')==v['receipt'],'prior '+k)
MODES=['native','tail32']
def prior_y(mode,k='remaining'):
    z=center(np.load(link.D/'scores.npz')[mode])
    pair0={'remaining':('b34','unit'),'all':('self','full'),'nonname':('onlyN','full'),
           'unit':('unit','full'),'withoutA':('self','att'),'control':('b34','full')}
    a,b0=pair0[k]
    return z[:,link.idx(a)]-z[:,link.idx(b0)]
def ten(x):return hue.ten(x)
def compare(y,p,c,f):
    return metrics(ten(y),ten(p),ten(c),f)
def allgood(r):
    return all(r[k]['passed'] for k in ['record','part','interaction'])
def reportrows(f,out,Y,P,method,ref):
    for j,mode in enumerate(MODES):
        for i,frame in enumerate(FRAMES):
            ix=rowslice(i)
            s=out.setdefault(mode,{}).setdefault(frame,{})
            y=Y[j][ix];p=P[ix];control=ref[ix]
            info=s[method]=compare(y,p,control,f)
            yield dict(frame=frame,mode=mode,key=method,passed=allgood(info),**{k:v['R'][0] for k,v in info.items()})
