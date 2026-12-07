import { useEffect, useState } from 'react';
import { authJson, getSession, useApi } from '../app/rdc_fusion/api.js';
import { useAuth } from '../app/rdc_fusion/authContext.js';
import { nativeAddress } from './workspaceRecordReplay.js';

const base = '/api/research/workspace';

function usePrivate(path) {
  const {user} = useAuth();
  const [result,setResult] = useState(null);
  const [revision,setRevision] = useState(0);
  const account = user?.role==='admin' ? getSession() : '';
  useEffect(()=>{
    if(!path||!account)return undefined;
    let current=true;
    authJson(base+'/private'+path,{redirect:'error'}).then(data=>{
      if(current)setResult({path,account,data});
    }).catch(error=>{if(current)setResult({path,account,error:error.message});});
    return ()=>{current=false;};
  },[path,account,revision]);
  return {...(account&&result?.path===path&&result.account===account?result:null),reload:()=>setRevision(value=>value+1)};
}

export function useWorkspaceCatalog() {
  const publicIndex = useApi(base+'/catalog');
  const privateIndex = usePrivate('/catalog');
  const catalog = publicIndex.data?.schema==='workspace_catalog.v1' ? publicIndex.data : null;
  return {...publicIndex,catalog,archives:[...(catalog?.archives||[]),...(privateIndex.data?.archives||[])],
    reload:()=>{publicIndex.reload();privateIndex.reload();}};
}

export function useWorkspaceResource(id) {
  return useApi(id ? base+'/resources/'+encodeURIComponent(id) : null);
}

export function sameObservationLocation(a,b) {
  return Boolean(a&&b&&a.layer===b.layer&&a.module===b.module&&a.index===b.index);
}

export function validObservationLocation(location,model) {
  if(!location||!model)return false;
  const {layer,module,index}=location;
  const width={attn:model.n_heads,mlp:model.d_ff,hs:model.d_model}[module];
  return Number.isInteger(layer)&&layer>=(module==='hs'?0:1)&&layer<=model.n_layers&&
    Number.isInteger(width)&&Number.isInteger(index)&&index>=0&&index<width;
}

export function archiveCoversLocation(entry,location) {
  if(!entry||!location)return false;
  const block=location.layer-1;
  return sameObservationLocation(entry.location,location)||
    (entry.shortcuts||[]).some(item=>sameObservationLocation(item,location))||
    (entry.nativeCoverage||[]).some(range=>range.module===location.module&&block>=range.firstBlock&&
      block<=range.lastBlock&&location.index>=range.firstIndex&&location.index<=range.lastIndex);
}

export function archiveShortcuts(archives,model) {
  return archives.filter(entry=>entry.snapshot===model?.model_snapshot)
    .flatMap(entry=>(entry.shortcuts||[entry.location]).filter(location=>validObservationLocation(location,model))
      .map(location=>({archive:entry,label:nativeAddress(location),location})));
}

export function observationRow(data,key) {
  return data.rows?.find(item=>item.key===key) ?? data.rows?.find(item=>item.key===data.defaultRow) ??
    data.rows?.[0] ?? null;
}

export function colorPairAligned(active, other) {
  const a=active.data, b=other.data;
  return Boolean(a?.comparison && b?.comparison && a.run===b.run && a.snapshot===b.snapshot &&
    a.generationStep===b.generationStep && a.receiptSha256 && a.receiptSha256===b.receiptSha256 &&
    a.comparison.family===b.comparison.family && a.comparison.target===b.comparison.target &&
    a.comparison.partner===b.id && b.comparison.partner===a.id &&
    a.comparison.partnerCaseId===b.caseId && b.comparison.partnerCaseId===a.caseId && a.caseId!==b.caseId &&
    active.row?.key===other.row?.key && active.row?.position===other.row?.position);
}

export function useObservation(entry,key,block,caseId='') {
  const endpoint = entry ? '/archives/'+encodeURIComponent(entry.id) : null;
  const isPrivate = entry?.visibility==='private';
  const args=new URLSearchParams();
  if(entry?.revision)args.set('revision',entry.revision);
  if(caseId&&entry?.presentation==='native_study')args.set('case',caseId);
  const metaEndpoint=endpoint+(args.size?'?'+args:'');
  const publicMeta = useApi(endpoint&&!isPrivate ? base+metaEndpoint : null);
  const privateMeta = usePrivate(isPrivate ? metaEndpoint : null);
  const meta = isPrivate ? privateMeta : publicMeta;
  const doc = meta.data;
  const matches = doc?.schema==='workspace_observation.v1'&&doc.kind==='real'&&doc.id===entry?.id&&
    doc.snapshot===entry.snapshot&&doc.run===entry.run&&(!args.has('case')||doc.caseId===caseId);
  const row = matches ? observationRow(doc,key) : null;
  if(row)args.set('row',row.key);
  const fieldEndpoint = row?.blocks?.[block] ? endpoint+'/blocks/'+block+'?'+args : null;
  const publicField = useApi(fieldEndpoint&&!isPrivate ? base+fieldEndpoint : null);
  const privateField = usePrivate(isPrivate ? fieldEndpoint : null);
  const field = isPrivate ? privateField : publicField;
  const values = field.data;
  const bound = values?.schema==='workspace_observation_block.v1'&&values.kind==='real'&&values.id===doc?.id&&
    values.snapshot===doc.snapshot&&values.run===doc.run&&values.row===row?.key&&values.block===block&&
    values.position===row.position&&values.tokenId===row.tokenId&&(!doc.study||values.caseId===doc.caseId);
  return {data:matches?doc:null,row,field:bound?values:null,
    error:meta.error||(doc&&!matches?'归档运行或模型快照不符。':''),
    fieldError:field.error||(values&&!bound?'原场回执与当前模型、对象或 token 不符。':''),
    pending:Boolean(fieldEndpoint&&!values&&!field.error),local:meta.local||field.local,
    reload:()=>{meta.reload();field.reload();}};
}

function decodeBase64(bits) {
  try {return atob(bits);} catch {return null;}
}

function decodeBf16(bits,offset,count) {
  const raw = decodeBase64(bits);
  if(raw==null || raw.length%2 || (offset+count)*2>raw.length)return null;
  const values = new Float32Array(count), words = new Uint32Array(values.buffer);
  for(let i=0;i<count;i++){
    const byte=(offset+i)*2;
    words[i]=(raw.charCodeAt(byte) | raw.charCodeAt(byte+1)<<8)<<16;
  }
  return values;
}

function decodeFloat32(bits,offset,count) {
  const text=decodeBase64(bits);
  if(text==null)return null;
  const raw=Uint8Array.from(text,byte=>byte.charCodeAt(0));
  if(raw.length%4||(offset+count)*4>raw.length)return null;
  const view=new DataView(raw.buffer);
  return Float32Array.from({length:count},(_,i)=>view.getFloat32((offset+i)*4,true));
}

export function readObservationArchive({data,row,field,fieldError,pending,measure,head,headCount,kvHeadCount,headWidth,size,wholeHeads}) {
  if(!row)return {missing:'归档没有可用的读出位置。'};
  const source = [data.run,row.doc||row.caseId||data.caseId||row.key,'token '+row.position+'（ID '+row.tokenId+'）'].join(' · ');
  if(fieldError||pending)return {source,missing:fieldError||'正在从中心读取此块的原场…'};
  const bits=field?.fields?.[measure];
  if(typeof bits!=='string'||!bits)return {source,missing:'此块或测量量未随该归档发布。'};
  const partial=field.partialHead;
  if(partial!=null){
    const missing='本题只保存 H'+partial+' 的 Z，其余 Head 未采集。';
    if(!Number.isInteger(partial)||partial<0||partial>=headCount||(!wholeHeads&&head!==partial)||
       bits.length!==4*Math.ceil(headWidth*2/3))return {source,missing};
    return {source,values:decodeBf16(bits,0,headWidth),partialHead:partial,missing,sha:field.sha256};
  }
  if(measure.startsWith('mlp_')&&field.mlpIndices){
    const indices=field.mlpIndices;
    const missing='仅保存标记单元的实测值，灰格为缺测。';
    if(!Array.isArray(indices)||!indices.length||new Set(indices).size!==indices.length||
       indices.some(i=>!Number.isInteger(i)||i<0||i>=size)||field.dtypes?.[measure]!=='float32'||
       bits.length!==4*Math.ceil(indices.length*4/3))return {source,missing:'原生单元索引或编码不匹配。'};
    const captured=decodeFloat32(bits,0,indices.length);
    if(!captured?.every(Number.isFinite))return {source,missing:'原场含无效数值。'};
    const values=new Float32Array(size).fill(NaN);
    indices.forEach((index,i)=>{values[index]=captured[i];});
    return {source,values,sparse:true,missing,sha:field.sha256};
  }
  const shared=measure==='head_k'||measure==='head_v';
  const group=shared?Math.floor(head/(headCount/kvHeadCount)):head;
  const isHead=measure.startsWith('head_');
  const fieldWidth=isHead?headWidth*(shared?kvHeadCount:headCount):size;
  const offset=isHead&&!wholeHeads?group*headWidth:0;
  const stored=field.dtypes?.[measure]||'bf16';
  const bytes=stored==='float32'?4:stored==='bf16'?2:0;
  const values=bytes&&bits.length===4*Math.ceil(fieldWidth*bytes/3)?
    (stored==='float32'?decodeFloat32:decodeBf16)(bits,offset,size):null;
  return {source:source+(shared?' · 共享 KV 头 '+group+' · 来源位置':''),values,
    missing:values?null:'原生读数的维度或编码与当前对象不匹配。',sha:field.sha256};
}
