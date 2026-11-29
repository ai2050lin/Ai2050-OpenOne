"""Resolve powder sense and aliases without inspecting any sealed prompts."""
from urllib.request import Request, urlopen
from urllib.error import URLError
from hashlib import sha256
from unaided_language_transfer import OUT,PARENT,read,lines,save,file_sha
from human_typical_colour import SURVEYS,QWEN,key

SOURCES=[
('JECFA 407','https://www.fao.org/fileadmin/user_upload/jecfa_additives/docs/Monograph1/Additive-407.pdf',
 '同一化合物可称 baking soda 和 sodium bicarbonate；规格涵盖无色或白色的晶块、晶粉。'),
('CXS 105','https://www.fao.org/input/download/standards/68/CXS_105e.pdf','压榨可可饼磨成粉，干粉与混糖饮品分别定义。'),
('美国 2025 年版 21 CFR 163.113','https://www.govinfo.gov/content/pkg/CFR-2025-title21-vol2/pdf/CFR-2025-title21-vol2-sec163-113.pdf','特定脂肪含量范围的 cocoa 也可命名为 medium fat cocoa。'),
('Barry Callebaut NCP-10C302-47A','https://www.barry-callebaut.com/en-IN/manufacturers/products/barry-callebaut-DF506-11/NCP-10C302-47A','一个具体天然可可粉产品呈浅棕色。产品资料只支持该样品。')]

def material():
    hist=read(OUT/'history.json');prior=PARENT.parent/'run-5_anqrqw'
    old=read(prior/'alias-pairs.json')
    nodes=[r for r in old['rows'] if r['name'] in ('cocoa','baking soda')]
    assert len(nodes)==2 and file_sha(prior/'alias-pairs.json')==hist['parents'][read(prior/'closeout.json')['run']]['files']['alias-pairs.json']
    sources=[]
    for name,url,fact in SOURCES:
        try:
            with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0 (research source verification)'}),timeout=20) as r:
                data=r.read(8*2**20);assert data and not r.read(1)
                if url.endswith('.pdf'):assert data.startswith(b'%PDF')
            h,reason=sha256(data).hexdigest(),None
        except (URLError,TimeoutError) as exc:
            h,reason=None,'已逐页核对公开原文；本地字节下载失败：'+str(exc)
        sources.append(dict(title=name,url=url,sha256=h,reason=reason,fact=fact))
    variants={'baking soda':['baking soda','sodium bicarbonate'],'cocoa':['cocoa','medium fat cocoa']}
    candidates={v for vs in variants.values() for v in vs}|{'cocoa powder','bicarbonate of soda','sodium hydrogen carbonate','medium-fat cocoa'}
    found={s:[] for s in sorted(candidates)}
    for d in [*SURVEYS,QWEN,PARENT]:
        hashes={a['name']:a['sha256'] for a in read(d/'server-receipt.json')['artifacts']}
        assert file_sha(d/'case_results.jsonl')==hashes['case_results.jsonl']
        for r in lines(d/'case_results.jsonl'):
            if key(r.get('noun','')) in found and (isinstance(r.get('output'),str) or r.get('generated_ids')):
                found[key(r['noun'])].append(r['case_id'])
    prompts=[dict(object=n,name=a,text=f'A cook measures the dry, unmixed ingredient labeled {a}. In daylight, what color is the powder? Give one color word.') for n,vs in variants.items() for a in vs]
    assert all(not {'white','brown','red','green','yellow','blue'}.intersection(p['text'].lower().split()) for p in prompts)
    save(OUT/'material.json',dict(sources=sources,original_human_items=nodes,variants=variants,exact_existing_cases=found,prompts=prompts,
      confirmed_new_pairs=0,usable_for_model=False,center_status='正式中心运行标题检索已完成。身份级保密家族未取得全中心否定证明；局部零匹配不能证明独立。',
      remaining=['Memory Colors 对 cocoa 的人类参照没有区分饮料或待称量的干粉；需专门针对粉末的独立人类参照。','medium fat cocoa 与 cocoa 共享核心词，只能验证部分词形变化；不能单独验证词形无关。','需对同一物的全部别名核对中心历史家族，当前一对也不足 24 对。']))
    print({k:len(v) for k,v in found.items()})

if __name__=='__main__':material()
