"""Native Qwen3-14B layer geometry for matched English and Chinese color words."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from tokenizers import Tokenizer
from wordfreq import top_n_list, zipf_frequency

ROOT = next(p for p in Path(__file__).resolve().parents if (p/"deploy/storage_policy.json").is_file())
sys.path[:0] = [str(ROOT),str(ROOT/"tests/gpt5"),str(ROOT/"tests/glm5")]
from deploy.storage_policy import check_write, checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha
from color_word_embedding_geometry import MODEL, SNAPSHOT, TOKENIZER_SHA, SOURCE_IDENTITY, unit

OUT = ROOT/"tests/gpt5/result/bilingual_color_hidden_geometry_v1"
PRIOR = ROOT/"tests/gpt5/result/color_word_embedding_geometry_v1/color_words.json"
SEED = 371002
LAYERS, WIDTH, BATCH, BOOT = 41, 5120, 16, 3999
FRAMES = {"en":("Entry: ", "The note reads: ", "The selected word is: "),
          "zh":("词条：","纸上写的是：","本次记录的词是：")}
ZH_CORE = "红 橙 黄 绿 蓝 紫 粉 棕 黑 白 灰".split()
ZH_EXT = ("青 褐 赤 黛 绯 赭 朱 乳白 雪白 珍珠白 象牙白 米白 乌黑 墨黑 炭黑 银灰 烟灰 "
          "绯红 朱红 枣红 玫红 胭脂红 桃红 赭红 杏黄 鹅黄 柠檬黄 橘黄 姜黄 橙黄 "
          "墨绿 浅绿 草绿 碧绿 橄榄绿 藏青 宝蓝 深蓝 湖蓝 蔚蓝 靛青 藕紫 深紫 淡紫 "
          "咖啡棕 栗棕 栗褐 金棕 铜棕 琥珀 驼黄 土黄 赭石").split()
ZH_EXTRA = set("色 颜色 色调 色彩 彩色 色泽 色相 色度 光谱 染色 染料 颜料 综合色 黑白 红绿 青蓝 彩虹".split())


def read(path):
    return json.loads(Path(path).read_bytes())


def sites(tok, language, word):
    result=[]
    for prefix in FRAMES[language]:
        end=len(prefix)+len(word)
        full=tok.encode(prefix+word,add_special_tokens=False)
        pos=[i for i,(a,b) in enumerate(full.offsets) if a<end and b>len(prefix)]
        if not pos or pos!=list(range(pos[0],len(full.ids))) or len(pos)>4:
            return None
        allowed=len(prefix)-(language=="en")
        if any(full.offsets[i][0]<allowed for i in pos):
            return None
        result.append({"text":prefix+word,"ids":full.ids,"word_positions":pos})
    return result


def prepare():
    out=checked_dir(OUT,128*2**20,operation="双语冻结")
    # wordfreq's Mandarin segmenter may build a cache while looking up frequencies.
    tmp=checked_dir(ROOT/"tests/gpt5_temp/bilingual-color-geometry",16*2**20,operation="中文分词缓存")
    import tempfile
    tempfile.tempdir=str(tmp)
    assert file_sha(MODEL/"tokenizer.json")==TOKENIZER_SHA
    tok=Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    en=[]
    for row in read(PRIOR)["formats"]["leading_space"]["targets"]:
        entries=[{"word":item["word"],"zipf":item["zipf"],"frames":sites(tok,"en",item["word"])}
                 for item in [row,*row["controls"]]]
        if not all(item["frames"] and all(len(f["word_positions"])==1 for f in item["frames"]) for item in entries):
            raise ValueError("Frozen English leading-space panel differs in these frames")
        for entry,previous in zip(entries,[row,*row["controls"]],strict=True):
            if any(frame["ids"][frame["word_positions"][0]]!=previous["ids"][0] for frame in entry["frames"]):
                raise ValueError("English token IDs differ from the frozen L0 comparison")
        en.append({"core":row["core"],"entries":entries})
    def zh_info(word):
        frames=sites(tok,"zh",word)
        if not frames:
            return None
        return {"word":word,"zipf":zipf_frequency(word,"zh"),"frames":frames}
    def shape(entry):
        return (len(entry["word"]), tuple(tuple(f["word_positions"]) for f in entry["frames"]))
    pools={}
    target_words=ZH_CORE+ZH_EXT
    color_chars=set("红橙黄绿蓝紫粉棕黑白灰青褐赤黛绯赭朱")
    for word in top_n_list("zh",200000):
        if (not re.fullmatch("[\u4e00-\u9fff]{1,4}",word) or word in target_words or word in ZH_EXTRA
                or "色" in word or set(word)&color_chars):
            continue
        info=zh_info(word)
        if info:
            pools.setdefault(shape(info),[]).append(info)
    targets=[]
    for word in target_words:
        item=zh_info(word)
        alternatives=[] if not item or not item["zipf"] else [
            v for v in pools.get(shape(item),[]) if abs(item["zipf"]-v["zipf"])<=.35
            and not set(v["word"])&set(word)]
        alternatives.sort(key=lambda row:(abs(row["zipf"]-item["zipf"]),row["word"]))
        targets.append((word,item,alternatives))
    excluded, used=[],set()
    zh_by_word={}
    for word,item,alternatives in sorted(targets,key=lambda t:(len(t[2]),t[0])):
        matches=[row for row in alternatives if row["word"] not in used][:6]
        if len(matches)!=6:
            excluded.append({"word":word,"eligible_controls":len(alternatives)})
            continue
        used.update(row["word"] for row in matches)
        zh_by_word[word]={"core":word in ZH_CORE,"entries":[item,*matches]}
    zh=[zh_by_word[word] for word in target_words if word in zh_by_word]
    if not set(ZH_CORE)<=zh_by_word.keys() or len(zh)<28:
        raise ValueError(f"Too few eligible Chinese families: {len(zh)}, excluded={excluded}")
    identity=read(SOURCE_IDENTITY)
    assert identity["model_snapshot"]==SNAPSHOT
    data={"schema":"bilingual_color_layer_materials.v1","snapshot":SNAPSHOT,"tokenizer":TOKENIZER_SHA,
          "languages":{"en":en,"zh":zh},"zh_excluded":excluded,"prefixes":FRAMES,
          "identity":identity["files"],"prior_english_material":file_sha(PRIOR)}
    source=out/"color_layer_questions.json"
    save(source,data)
    code=file_sha(Path(__file__))
    deps=[ROOT/"tests/gpt5/color_word_embedding_geometry.py",ROOT/"tests/gpt5/c022_bounded_bf16_reader.py",
          ROOT/"tests/glm5/kv_bf_q14.py"]
    dependencies={str(p.relative_to(ROOT)):file_sha(p) for p in deps}
    inp=file_sha(source)
    count=sum(len(family["entries"])*3 for values in data["languages"].values() for family in values)
    design={
        "schema":"research_test_plan.v1","kind":"real","title":"Qwen3-14B 中英文颜色词的跨层原生 HiddenState 相似度",
        "objective":"估计词嵌入至 40 个块输出的色词组内余弦优势与首个持续变化层",
        "principle":"使用每个词最后一个 token 的 5120 维原生状态，另存词跨 token 原值供均值读出复核。在三个中性句式各自比较配对相似度。",
        "hypothesis":"同语种颜色词的条件匹配优势会随深度改变，且部分走势在去背景均值后保留。",
        "alternatives":"同前缀共享方向、词形与颜色多义、词频、词长、分词和层别归一化变形。",
        "criteria":"各语种基本与扩展分别报告。每层相对 L0，按词组配对重采样计算 95% 同时带。第一处持续变化要求差值幅度至少 0.01、同时带排除 0、下一层同向也过门。主读数是词末原始余弦。分句式、背景去均值、中文不共享字符/词元和词平均仅作敏感性。",
        "domains":["KN"],"family_ids":["color-word-lexical-geometry","bilingual-color-hidden-geometry"],
        "entrypoint_sha256":code,"execution_args":[],
        "dataset":{"id":"qwen14-bilingual-color-layer-words","revision":"v1","content_sha256":inp,
                   "questions_file_sha256":inp,"split_manifest_sha256":digest(data["languages"]),
                   "case_count":count,"exposure":"公开词库。英文复用 Phase 3710 全部词与匹配控制，中文为冻结探索。三个句式作为重复测量。"},
        "acquisition":{"model_id":"Qwen3-14B","model_snapshot":SNAPSHOT,"tokenizer_sha256":TOKENIZER_SHA,
                       "inputs_sha256":inp,"entrypoint_sha256":code,"questions_file_sha256":inp,
                       "code_sha256":digest({"script":code,"bindings":dependencies}),
                       "environment_sha256":digest(runtime_identity()),"precision":"native BF16 CUDA, FP64 scoring",
                       "seed":SEED,"generation":{"script_args":[],"steps":0,"batch":BATCH},
                       "capture":{"layers":list(range(LAYERS)),"readouts":["all tokens of the actual word span"],
                                  "boundary":"embedding, then original residual after each block before final RMSNorm"}},
        "analysis":{"method_version":"bilingual-color-hidden-geometry.v1","code_sha256":code,"scoring_sha256":code,
                    "selection":{"dependencies":dependencies,"bootstrap":BOOT,"stable_layers":2,"effect":.01,
                                 "gpu_budget_minutes":45,"simultaneous":"max absolute centered bootstrap deviation"},
                    "required_artifact_roles":["results","case_results","native_field"]},
    }
    save(out/"plan.json",design)
    print(f"English {len(en)}, Chinese {len(zh)}, {count} sequences, no weights loaded",flush=True)


def collection(data,out):
    import torch
    from c022_bounded_bf16_reader import bounded_engine
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from long_color_binding import progress

    rows, panels={},{}
    for lang,families in data["languages"].items():
        rows[lang]=[r["frames"][f] for f in range(3) for group in families for r in group["entries"]]
        panels[lang]=np.cumsum([0]+[len(row["word_positions"]) for row in rows[lang]])
    save(out/"span-index.json",{key:value.tolist() for key,value in panels.items()})
    for item in data["identity"]:
        path=MODEL/item["path"]
        print(f"Snapshot check · {path.name}",flush=True)
        if path.stat().st_size!=item["bytes"] or file_sha(path)!=item["sha256"]:
            raise ValueError(f"Model checkpoint member changed: {path.name}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native CUDA BF16 is required")
    started=time.monotonic()
    bindings={}
    parts=[]
    with GpuLease(),torch.inference_mode(),ExitStack() as stack:
        model=bounded_engine(Engine)()
        stack.callback(model.close)
        files={lang:stack.enter_context(ZipFile(check_write(out/f"native-{lang}.npz",
                     int(panels[lang][-1])*WIDTH*LAYERS*2+2**20),mode="x",compression=ZIP_DEFLATED,compresslevel=1))
               for lang in rows}
        def span_bits(x, placements):
            pair=[(batch,j) for batch,positions in enumerate(placements) for j in positions]
            b,p=zip(*pair)
            return x[list(b),list(p)].contiguous().view(torch.uint16).cpu().numpy()
        def archive(layer):
            for lang,handle in files.items():
                bits=np.concatenate([part["bits"] for part in parts if part["lang"]==lang],axis=0)
                if len(bits)!=panels[lang][-1]:
                    raise ValueError("native span archive disagreement")
                with handle.open(f"l{layer:02d}.npy","w") as file:
                    np.lib.format.write_array(file,bits,allow_pickle=False)
        for lang,items in rows.items():
            for start in range(0,len(items),BATCH):
                actual=items[start:start+BATCH]
                width=max(len(r["ids"]) for r in actual)
                ids=torch.as_tensor([r["ids"]+[model.tok.pad_token_id]*(width-len(r["ids"])) for r in actual],device="cuda")
                pos=torch.arange(width,device="cuda")[None,:].expand(len(actual),width)
                mask=torch.ones((width,width),device="cuda",dtype=torch.bool).tril()[None,None]
                indices=[row["word_positions"] for row in actual]
                x=model.decoder.embed_tokens(ids)
                parts.append({"lang":lang,"x":x.cpu(),"pos":pos,"mask":mask,"sites":indices,"bits":span_bits(x,indices)})
        archive(0)
        progress("Bilingual native residual field",0,40,started,model)
        for b in range(40):
            if time.monotonic()-started>=45*60:
                raise TimeoutError("Frozen 45-minute GPU budget exhausted; native prefix retained")
            with model.block(b) as block:
                for chunk_index,part in enumerate(parts):
                    x=part["x"].cuda()
                    rope=model.rope(x,part["pos"])
                    q,k,v=model.qkv(block,x,rope)
                    y=model.residual(block,x,model.attention(block,q,k,v,part["mask"]))
                    if chunk_index==0:
                        ref=block(x,attention_mask=part["mask"],position_embeddings=rope)
                        if isinstance(ref,tuple):
                            ref=ref[0]
                        err=float((ref.float()-y.float()).norm()/ref.float().norm().clamp_min(1e-9))
                        if err>0.002:
                            raise ValueError(f"BF16 residual differs from native block forward, B{b}: {err}")
                        bindings[str(b)]=err
                    part["bits"]=span_bits(y,part["sites"])
                    part["x"]=y.cpu()
            archive(b+1)
            progress("Bilingual native residual field",b+1,40,started,model)
    save(out/"capture-audit.json",{"rel_l2_reference_by_block":bindings,"capture_seconds":time.monotonic()-started,
                                  "forward_count":len(rows["en"])+len(rows["zh"]),"shape":"BF16 bits by layer and span position"})


def first_change(curve,band):
    offset=curve-curve[0]
    signs=np.where((offset>=.01)&(band[0]>0),1,np.where((offset<=-.01)&(band[1]<0),-1,0))
    where=np.flatnonzero((signs[1:-1]==signs[2:])&(signs[1:-1]!=0))
    return int(where[0]+1) if len(where) else None


def measure(delta,within,other,mask):
    n=delta.shape[-1]
    masked=delta*mask
    curve=masked.mean(0).sum(axis=(1,2))/mask.sum()
    rng=np.random.default_rng(SEED)
    w=rng.multinomial(n,np.full(n,1/n),size=BOOT)
    denom=np.einsum("bi,ij,bj->b",w,mask.astype(float),w,optimize=True)
    keep=denom>0
    curves=np.einsum("bi,lij,bj->bl",w[keep],masked.mean(0),w[keep],optimize=True)/denom[keep,None]
    offsets=curve-curve[0]
    simultaneous=np.quantile(np.max(np.abs(curves-curves[:,:1]-offsets),axis=1),.95)
    band=np.stack([offsets-simultaneous,offsets+simultaneous])
    return {"gap":curve.tolist(),"within":((within.mean(0)*mask).sum(axis=(1,2))/mask.sum()).tolist(),
            "between":((other.mean(0)*mask).sum(axis=(1,2))/mask.sum()).tolist(),
            "frames":(masked.sum(axis=(2,3))/mask.sum()).tolist(),
            "shift_band95":band.tolist(),"first_stable_shift":first_change(curve,band),"matched_families":n}


def score(data,out):
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    heights=read(out/"span-index.json")
    report,cases={},[]
    for lang,families in data["languages"].items():
        n=len(families)
        group=len(families[0]["entries"])
        terms=[f["entries"][0]["word"] for f in families]
        flat=[r for f in families for r in f["entries"]]
        tags=[[set(r["frames"][f]["ids"][p] for p in r["frames"][f]["word_positions"]) for r in flat[::group]] for f in range(3)]
        mask=np.ones((n,n),dtype=bool)^np.eye(n,dtype=bool)
        morphology=mask.copy()
        if lang=="zh":
            for i,j in zip(*np.where(mask)):
                if set(terms[i])&set(terms[j]) or any(x[i]&x[j] for x in tags):
                    morphology[i,j]=False
        index=np.asarray(heights[lang])
        shapes=(3,LAYERS,n,n)
        maps={key:np.empty((2,*shapes)) for key in ("raw","centered","mean_span")}
        print(f"Scoring all layers · {lang}",flush=True)
        with np.load(out/f"native-{lang}.npz",allow_pickle=False) as native:
            for layer in range(LAYERS):
                bits=native[f"l{layer:02d}"]
                vectors=(bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
                endings=vectors[index[1:]-1].reshape(3,n,group,WIDTH)
                means=(np.add.reduceat(vectors,index[:-1],axis=0)/np.diff(index)[:,None]).reshape(endings.shape)
                centered=endings-endings[:,:,1:,:].mean(axis=(1,2),keepdims=True)
                for key,value in (("raw",endings),("centered",centered),("mean_span",means)):
                    v=unit(value)
                    target=v[:,:,0]
                    control=v[:,:,1:].mean(axis=2)
                    maps[key][0,:,layer]=target@target.swapaxes(-1,-2)
                    maps[key][1,:,layer]=target@control.swapaxes(-1,-2)
        report[lang]={}
        for key in ("core","all"):
            use_idx=[i for i,entry in enumerate(families) if key=="all" or entry["core"]]
            report[lang][key]={}
            for variant,m in maps.items():
                within,other=np.take(np.take(m,use_idx,axis=-1),use_idx,axis=-2)
                selected=mask[np.ix_(use_idx,use_idx)]
                stats=measure(within-other,within,other,selected)
                report[lang][key][variant]=stats
                if variant=="raw":
                    for frame in range(3):
                        for j,t in enumerate(use_idx):
                            excluded=np.arange(len(use_idx))!=j
                            cases.append({"case_id":f"{lang}:{key}:{frame}:{terms[t]}","family_id":terms[t],
                                          "input":families[t]["entries"][0]["frames"][frame],
                                          "controls":[r["word"] for r in families[t]["entries"][1:]],
                                          "gaps":(within[frame,:,j]-other[frame,:,j])[:,excluded].mean(axis=1).tolist()})
            if lang=="zh":
                w,c=np.take(np.take(maps["raw"],use_idx,axis=-1),use_idx,axis=-2)
                report[lang][key]["without_shared_form"]=measure(w-c,w,c,morphology[np.ix_(use_idx,use_idx)])
    fig,axes=plt.subplots(2,2,figsize=(10.6,6.4),sharex=True,layout="constrained")
    for ax,(lang,subset) in zip(axes.flat,((l,s) for l in ("en","zh") for s in ("core","all"))):
        data_s=report[lang][subset]
        for key,label,c in (("raw","Raw cosine gap","#286a80"),("centered","Control-centered gap","#a26c28")):
            row=data_s[key]
            ax.plot(row["gap"],label=label,color=c)
            if row["first_stable_shift"] is not None:
                ax.axvline(row["first_stable_shift"],color=c,alpha=.45,ls="--")
        ax.axhline(0,color="#a1a9b1",lw=.7)
        ax.set(title=f'{lang.upper()} / {subset} (n={data_s["raw"]["matched_families"]})',ylabel="Mean cosine gap")
    axes[0,0].legend(frameon=False)
    for ax in axes[-1]:ax.set_xlabel("HiddenState layer (0 = input embedding)")
    fig.suptitle("Qwen3-14B · color words vs. frequency/length/token-matched controls")
    fig.savefig(check_write(out/"layer-gaps.png",2**20),dpi=165)
    plt.close(fig)
    saveto=check_write(out/"case_results.jsonl",len(cases)*1600)
    saveto.write_bytes(b"".join(canonical(row)+b"\n" for row in cases))
    save(out/"layer-curves.json",report)
    summary={lang:{subset:{"raw_first_shift":row["raw"]["first_stable_shift"],
                                 "centered_first_shift":row["centered"]["first_stable_shift"],
                                 "raw_gap_L0":row["raw"]["gap"][0],"raw_gap_L40":row["raw"]["gap"][-1],
                                 "n":row["raw"]["matched_families"]} for subset,row in subsets.items()}
             for lang,subsets in report.items()}
    save(out/"conclusion.json",{"snapshot":SNAPSHOT,"summary":summary,"boundary":"L0 embedding; L1–L40 B0–B39 outputs, pre final RMSNorm",
                                "decoding_steps":0,"native":read(out/"capture-audit.json")})
    save(out/"artifacts.json",{"schema":"research_test_files.v1","files":[
        *[{"path":f"native-{lang}.npz","role":"native_field","retention":"important",
           "use":"BF16 bits for 41 layers and all positions of the matched word spans"} for lang in ("en","zh")],
        *[{"path":name,"role":"reproducibility","retention":"core"} for name in ("span-index.json","capture-audit.json","layer-curves.json")],
        {"path":"layer-gaps.png","role":"derived","retention":"core"}]})


def run():
    out=checked_dir(os.environ["AI2050_TEST_WORK_DIR"],int(2.5*2**30))
    source=Path(os.environ["AI2050_TEST_QUESTIONS"])
    plan=read(out.parent.parent/"routine"/out.name/"protocol.json")
    if file_sha(source)!=plan["acquisition"]["inputs_sha256"]:
        raise ValueError("Frozen material hash mismatch")
    for name,expected in plan["analysis"]["selection"]["dependencies"].items():
        if file_sha(ROOT/name)!=expected:
            raise ValueError(f"Frozen binding changed: {name}")
    data=read(source)
    os.environ["MPLCONFIGDIR"]=str(checked_dir(out/"tmp"))
    collection(data,out)
    score(data,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    prepare() if parser.parse_args().prepare else run()
