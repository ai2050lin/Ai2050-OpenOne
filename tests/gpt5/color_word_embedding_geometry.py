"""Compare native Qwen3-14B input-embedding geometry for frozen English word sets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from tokenizers import Tokenizer
from wordfreq import top_n_list, zipf_frequency

ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent/"deploy/storage_policy.json").is_file() and (parent/"AGENTS.md").is_file())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"tests/gpt5"))
from deploy.storage_policy import check_write, checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha
from c022_bounded_bf16_reader import bf16_range

MODEL = ROOT/"models/hf/Qwen3-14B"
SOURCE_IDENTITY = ROOT/"tests/glm5/result/b36_composition14_20261113_v3/model-identity.json"
TENSOR = "model.embed_tokens.weight"
SNAPSHOT = "1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce"
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
SEED = 371001
CONTROL_COUNT = 8
PERMUTATIONS = 9999
BOOTSTRAPS = 3999
BACKGROUND = 768

CORE = "red orange yellow green blue purple pink brown black white gray".split()
EXTENDED = (
    "amber amethyst apricot aquamarine azure beige bronze burgundy carmine celadon cerise cerulean charcoal "
    "chartreuse cobalt copper coral cream crimson cyan ecru emerald fuchsia garnet gold graphite indigo ivory jade "
    "khaki lavender lemon lilac magenta maroon mauve mint navy ochre olive peach periwinkle plum raspberry rose ruby "
    "saffron salmon sand sapphire scarlet seafoam sepia sienna silver slate tan taupe teal turquoise ultramarine "
    "umber vermilion violet wine"
).split()
PROPERTIES = {
    "shape": "round flat square oval curved straight triangular circular rectangular spherical angular cylindrical spiral hollow solid concave convex jagged asymmetrical symmetrical".split(),
    "texture": "rough smooth coarse fine silky velvety sandy gritty sticky waxy glossy matte shiny dull fuzzy hairy grainy bumpy leathery rubbery".split(),
    "size": "tiny small large huge giant tall short wide narrow thick thin deep shallow immense massive miniature broad slender bulky lengthy".split(),
}
OTHER_COLOR_TERMS = set((
    "grey color colour colors colours shade shades hue hues colored coloured pigment pigments dye dyes tint tints tone tones "
    "redder blacker whiter bluer greener browner grayish greyish reddish bluish greenish pinkish purplish yellowish "
    "orangeish brownish whitish blackish golden silvery multicolor multicolored multicolour multicoloured pastel pastels "
    "bluetooth reddishness whiteness blackness creaminess"
).split())


def read(path):
    return json.loads(Path(path).read_bytes())


def shard_path():
    index = read(MODEL/"model.safetensors.index.json")
    return MODEL/index["weight_map"][TENSOR]


def prepare(out):
    # Only tokenizer and previously frozen identity files are read during material preparation.
    identity = read(SOURCE_IDENTITY)
    tokenizer = MODEL/"tokenizer.json"
    assert identity["model_snapshot"] == SNAPSHOT and file_sha(tokenizer) == TOKENIZER_SHA
    tok = Tokenizer.from_file(str(tokenizer))
    pool = top_n_list("en", 80000)
    banned = set(CORE+EXTENDED) | OTHER_COLOR_TERMS | set(sum(PROPERTIES.values(), []))
    shards = {row["path"]:{"bytes":row["bytes"],"sha256":row["sha256"]} for row in identity["files"]}
    questions = {"snapshot":SNAPSHOT,"tokenizer":TOKENIZER_SHA,"tensor":TENSOR,
                 "identity_source_sha256":file_sha(SOURCE_IDENTITY),"shard":shards[shard_path().name],
                 "formats":{}}
    for format_name, prefix in [("leading_space"," "),("bare","")]:
        def encode(word):
            return tok.encode(prefix+word,add_special_tokens=False).ids

        def record(word, ids=None):
            return {"word":word,"text":prefix+word,"ids":ids if ids is not None else encode(word),
                    "zipf":zipf_frequency(word,"en")}

        groups = {name:[record(word) for word in words if len(encode(word))==1] for name,words in PROPERTIES.items()}
        candidates = {}
        for word in pool:
            if word in banned or not re.fullmatch("[a-z]{2,21}",word):
                continue
            ids = encode(word)
            if len(ids)==1 and tok.decode(ids,skip_special_tokens=False)==prefix+word:
                candidates[word] = record(word,ids)
        colors, excluded = [], []
        for word in CORE+EXTENDED:
            item = record(word)
            if len(item["ids"])!=1 or item["zipf"]<=0:
                excluded.append({**item,"reason":"single native token and nonzero corpus frequency required"})
                continue
            possible = [row for row in candidates.values() if abs(len(row["word"])-len(word))<=1
                        and abs(row["zipf"]-item["zipf"])<=0.35]
            possible.sort(key=lambda x:(len(x["word"])!=len(word),abs(x["zipf"]-item["zipf"]),x["word"]))
            colors.append((item,possible))
        selected, occupied = {}, set()
        for item,possible in sorted(colors,key=lambda x:(len(x[1]),x[0]["word"])):
            matched = [row for row in possible if row["word"] not in occupied][:CONTROL_COUNT]
            if len(matched)!=CONTROL_COUNT:
                excluded.append({**item,"reason":"fewer than eight disjoint frequency and length controls"})
                continue
            occupied.update(row["word"] for row in matched)
            selected[item["word"]] = {**item,"core":item["word"] in CORE,"controls":matched}
        bg_pool = [row for row in candidates.values() if row["word"] not in occupied]
        bg_sample = np.random.default_rng(SEED).choice(len(bg_pool),BACKGROUND,replace=False)
        questions["formats"][format_name] = {
            "targets":[selected[word] for word in CORE+EXTENDED if word in selected],
            "excluded":excluded,"properties":groups,"background":[bg_pool[i] for i in bg_sample],
        }

    out = checked_dir(out,8*2**20,operation="冻结颜色词比较材料")
    subject = out/"color_words.json"
    save(subject,questions)
    inputs, code = file_sha(subject), file_sha(Path(__file__))
    plan = {
        "schema":"research_test_plan.v1","kind":"real",
        "title":"Qwen3-14B 原生词嵌入的英语色词组内与对照余弦",
        "objective":"测量基本及扩展英文颜色词是否较频率和词长匹配的其他词更相似，并核对形状、质地、大小对照。",
        "principle":"只读本地模型输入 BF16 权重的指定 token 行，逐行 FP64 归一化后计算余弦，无模型前向。",
        "hypothesis":"首要空格条件下，颜色—颜色平均余弦大于颜色—非颜色。",
        "alternatives":"词频、词长、空格版分词、词类与拼写结构、静态多义、背景方向及共同训练语境。",
        "criteria":"基本和扩展（含基本）两个首要比较，按词匹配组内部置换 9999 次。分别要求差值>0、p≤0.025、95%词组重复采样区间下限>0。报告去均值、无空格、形状/质地/大小和反例。词汇表为公开发现材料。",
        "domains":["KN"],"family_ids":["color-word-lexical-geometry","static-input-embedding"],
        "entrypoint_sha256":code,"execution_args":[],
        "dataset":{"id":"english-color-lexicon-frequency-matched","revision":"v1","content_sha256":inputs,
                   "questions_file_sha256":inputs,"split_manifest_sha256":digest(questions["formats"]),
                   "case_count":sum(len(x["targets"]) for x in questions["formats"].values()),
                   "exposure":"manual English names and public wordfreq snapshot; no blind or independent corpus"},
        "acquisition":{"model_id":"Qwen3-14B","model_snapshot":SNAPSHOT,"tokenizer_sha256":TOKENIZER_SHA,
                       "inputs_sha256":inputs,"questions_file_sha256":inputs,"code_sha256":code,"entrypoint_sha256":code,
                       "environment_sha256":digest(runtime_identity()),"precision":"BF16 raw bits; FP64 CPU",
                       "seed":SEED,"generation":{"mode":"static input weight lookup","steps":0,"script_args":[]},
                       "capture":{"layers":[0],"readouts":["frozen single token IDs"],"boundary":TENSOR}},
        "analysis":{"method_version":"qwen14-color-word-embedding-matched.v1","code_sha256":code,"scoring_sha256":code,
                    "selection":{"leading_space":"primary","bare":"sensitivity","control_count":CONTROL_COUNT,
                                 "zipf_caliper":0.35,"length_caliper":1,"row_norm":"cosine",
                                 "permutations":PERMUTATIONS,"bootstraps":BOOTSTRAPS,"center_sample":BACKGROUND},
                    "required_artifact_roles":["results","case_results","native_field","reproducibility"]},
    }
    save(out/"plan.json",plan)
    print({k:{"colors":len(x["targets"]), "core":sum(r["core"] for r in x["targets"]),
              "properties":{p:len(words) for p,words in x["properties"].items()}}
           for k,x in questions["formats"].items()},flush=True)


def weight_rows(path, inds):
    shape,offset = bf16_range(path,TENSOR)
    width=shape[1]
    assert shape==(151936,5120) and all(0<=idx<shape[0] for idx in inds)
    result=np.empty((len(inds),width),dtype="<u2")
    with path.open("rb",buffering=0) as stream:
        for row,idx in enumerate(inds):
            stream.seek(offset+idx*width*2)
            if stream.readinto(result[row])!=width*2:
                raise OSError(f"incomplete input embedding row {idx}")
    return result


def unit(v):
    length = np.linalg.norm(v,axis=-1,keepdims=True)
    if np.any(length<=0) or not np.isfinite(length).all():
        raise ValueError("invalid native embedding")
    return v/length


def summary(vectors, seed):
    n,width,d = vectors.shape
    rnd=np.random.default_rng(seed)
    flat=vectors.reshape(n*width,d)
    gram=flat@flat.T
    averaged=gram.reshape(n*width,n,width).mean(axis=2)
    ids=np.arange(n)*width
    across=gram[np.ix_(ids,ids)]
    vs_other=gram[ids].reshape(n,n,width)[:,:,1:].mean(axis=2)
    mask=~np.eye(n,dtype=bool)
    diff=np.where(mask,across-vs_other,0)
    observed=diff[mask].mean()
    higher=0
    for start in range(0,PERMUTATIONS,192):
        batch=min(192,PERMUTATIONS-start)
        idx=ids+rnd.integers(width,size=(batch,n))
        delta=gram[idx[:,:,None],idx[:,None,:]]-averaged[idx]
        stats=delta[:,mask].mean(axis=1)*width/(width-1)
        higher+=int(np.count_nonzero(stats>=observed))
    counts=rnd.multinomial(n,np.full(n,1/n),size=BOOTSTRAPS)
    denom=n*n-(counts*counts).sum(axis=1)
    valid=denom>0
    interval=np.quantile(np.einsum("bi,ij,bj->b",counts[valid],diff,counts[valid],optimize=True)/denom[valid],[.025,.975])
    row_a=np.where(mask,across,0).sum(axis=1)/(n-1)
    row_b=np.where(mask,vs_other,0).sum(axis=1)/(n-1)
    return {"n":n,"pairs_within":n*(n-1)//2,"controls_per_word":width-1,"matched_other_pair_count":n*(n-1)*(width-1),
            "color_color":float(across[mask].mean()),"color_control":float(vs_other[mask].mean()),
            "difference":float(observed),"bootstrap95":interval.tolist(),"matched_p":(higher+1)/(PERMUTATIONS+1),
            "positive_anchors":int(np.count_nonzero(row_a>row_b))}, across, row_a, row_b


def render(out, cores, result):
    os.environ["MPLCONFIGDIR"]=str(checked_dir(out/"tmp",operation="绘图缓存"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(ax,comparison)=plt.subplots(1,2,figsize=(10.6,5.1),layout="constrained",
                                     gridspec_kw={"width_ratios":[1.15,1]})
    terms,matrix=cores
    matrix=matrix.copy()
    np.fill_diagonal(matrix,np.nan)
    img=ax.imshow(matrix,vmin=-.1,vmax=max(.55,float(np.nanmax(matrix))),cmap="RdBu_r")
    ax.set(xticks=range(len(terms)),yticks=range(len(terms)),xticklabels=terms,yticklabels=terms,
           title="Basic colors · pairwise cosine")
    ax.tick_params(axis="x",rotation=45)
    fig.colorbar(img,ax=ax,shrink=.78,label="Cosine similarity")
    x=np.arange(2); w=.31
    rows=[result["leading_space"][name]["raw"] for name in ("core","all")]
    comparison.bar(x-w/2,[row["color_color"] for row in rows],w,label="Color–color",color="#217178")
    comparison.bar(x+w/2,[row["color_control"] for row in rows],w,label="Color–matched control",color="#8065a2")
    comparison.set(xticks=x,xticklabels=[f"Basic ({rows[0]['n']})",f"Expanded ({rows[1]['n']})"],ylabel="Mean cosine",title="Frequency and length matched")
    comparison.legend(frameon=False,loc="best")
    comparison.spines[["top","right"]].set_visible(False)
    fig.suptitle("Qwen3-14B input embeddings · English, leading-space tokens",fontsize=13)
    fig.savefig(check_write(out/"cosine.png",2**20,operation="写入词嵌入相似度图"),dpi=160)
    plt.close(fig)


def run():
    out=checked_dir(os.environ["AI2050_TEST_WORK_DIR"],96*2**20,operation="词嵌入实验工作目录")
    plan=read(out.parent.parent/"routine"/out.name/"protocol.json")
    source=Path(os.environ["AI2050_TEST_QUESTIONS"])
    if file_sha(source)!=plan["acquisition"]["inputs_sha256"]:
        raise ValueError("frozen input file has changed")
    questions=read(source)
    assert questions["snapshot"]==SNAPSHOT and file_sha(MODEL/"tokenizer.json")==questions["tokenizer"]
    path=shard_path()
    print("Step 1/3 · verifying the exact embedding shard",flush=True)
    if path.stat().st_size!=questions["shard"]["bytes"] or file_sha(path)!=questions["shard"]["sha256"]:
        raise ValueError("embedding shard differs from the registered checkpoint")

    def all_rows(form):
        for target in form["targets"]:
            yield target
            yield from target["controls"]
        for words in form["properties"].values():
            yield from words
        yield from form["background"]

    ids=sorted({r["ids"][0] for form in questions["formats"].values() for r in all_rows(form)})
    bits=weight_rows(path,ids)
    save_path=check_write(out/"input_embeddings_bf16.npz",bits.nbytes+2**20,operation="保存读取的原生词嵌入")
    np.savez(save_path, ids=np.array(ids,dtype=np.int32), bf16=bits)
    matrix=(bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
    index_by_id={idx:i for i,idx in enumerate(ids)}
    def get(rows):
        return matrix[[index_by_id[row["ids"][0]] for row in rows]]
    results, cases = {}, []
    for format_name,form in questions["formats"].items():
        print(f"Step 2/3 · {format_name} · {len(form['targets'])} frozen color words",flush=True)
        results[format_name]={}
        center=get(form["background"]).mean(axis=0)
        for scope in ("core","all"):
            targets=[o for o in form["targets"] if scope=="all" or o["core"]]
            terms=[row["word"] for row in targets]
            if len(terms)<(8 if scope=="core" else 24):
                raise ValueError(f"too few single token entries for {format_name} {scope}")
            vectors=np.stack([get([row]+row["controls"]) for row in targets])
            raw, gram, a, b=summary(unit(vectors),SEED)
            centered,*_=summary(unit(vectors-center),SEED)
            properties={}
            for group,rows in form["properties"].items():
                color_sim=unit(vectors[:,0])@unit(get(rows)).T
                properties[group]={"n":len(rows),"cosine":float(color_sim.mean()),
                                   "gap_vs_color_color":raw["color_color"]-float(color_sim.mean())}
            results[format_name][scope]={"raw":raw,"centered":centered,"property_controls":properties,
                                         "scope_words":terms,
                                         "passed":raw["difference"]>0 and raw["matched_p"]<=.025 and raw["bootstrap95"][0]>0}
            for j,row in enumerate(targets):
                cases.append({"case_id":f"{format_name}:{scope}:{row['word']}","family_id":row["word"],
                              "actual_input":row["text"],"token_id":row["ids"][0],"expected":"within minus matched > 0",
                              "color_color":float(a[j]),"color_control":float(b[j]),"delta":float(a[j]-b[j]),
                              "most_similar_other_color":terms[int(np.argmax(np.where(np.arange(len(terms))==j,-np.inf,gram[j])))],
                              "control_words":[c["word"] for c in row["controls"]],
                              "passed":bool(a[j]>b[j])})
            if format_name=="leading_space" and scope=="core":
                cores=(terms,gram)
    print("Step 3/3 · saving exact outcomes and figure",flush=True)
    case_path=check_write(out/"case_results.jsonl",len(cases)*1024,operation="保存词嵌入逐词结果")
    case_path.write_bytes(b"".join(canonical(row)+b"\n" for row in cases))
    render(out,cores,results)
    save(out/"conclusion.json",{"snapshot":SNAPSHOT,"native_tensor":TENSOR,"scope":"English lexical types, single-token cases only",
        "model_forwards":0,"gpu_seconds":0,"native_rows":len(ids),"shard_sha256":questions["shard"]["sha256"],
        "results":results,"limits":["wordfreq is a proxy for model training frequency","word sense, POS, co-occurrence and morphology not fully controlled",
                                    "fixed English lexicon; no causal, Chinese or other-model claims"]})
    save(out/"artifacts.json",{"schema":"research_test_files.v1","files":[
        {"path":"cosine.png","role":"derived","retention":"core","use":"basic-colors heatmap and matched comparison"},
        {"path":"input_embeddings_bf16.npz","role":"native_field","retention":"important",
         "use":"exact frozen token rows; array ids and little-endian BF16 bit words"}]})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",type=Path)
    args=parser.parse_args()
    prepare(args.prepare) if args.prepare else run()
