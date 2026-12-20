"""Finish only the summary of P4467-trace. No recomputed features or model passes."""
import csv,numpy as np
import p4467_trace as tr,p4467_shared as sh
from p4467_shared import BASE,HERE,read,save,need,b,file_sha,host,src,execute
ROOT=BASE/'summary';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='0d7b97c404a1cfcf835d5d6b9cbeb084afaa2f984483c755d5ffcdb9280dfd7d'
def design():
    return sh.design(__file__,[HERE/'p4467_trace.py'],'P4467 已存跨名矩阵计分恢复',
        'hs27 和 hs33 的联合检索优于词嵌入。','只补充 CSV 读取依赖并使用发生异常之前的原始矩阵，指标不变。',
        tr.RULE+' Preceding run incomplete due to missing csv import. Score only. No new matrices.',
        'summary',dict(prior=REF,artifact=file_sha(tr.D/'cosines.npz')))
def prior():
    sh.prior()
    host.reviewed(tr.design()[0],tr.ROOT,read(tr.PF)['preflight_id'])
    index=read(tr.D/'index.json')
    need(file_sha(tr.D/'index.json')==REF and index['state']=='failed' and 'NameError' in index['error'] and
         index['files']==src.inventory(tr.D),'source')
    with np.load(tr.D/'cosines.npz') as f:need(len(f.files)==85,'matrix count')
def compute(q,s):save(D/'source.json',dict(artifact=file_sha(tr.D/'cosines.npz')))
def score(q,s,first):
    tr.csv=csv
    out=tr.score(q,s,False)
    return out
if __name__=='__main__':execute(src.arguments(),ROOT,design,compute,score,prior)
