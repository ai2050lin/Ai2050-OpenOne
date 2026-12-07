import {useState} from 'react';
import {useApi} from '../app/rdc_fusion/api.js';

export const metrics = {
  std:'激活标准差', mean:'平均激活', max:'最大激活', min:'最小激活',
};

export function useMlpAtlas({active, snapshot, block, width, unit}) {
  const [metric, setMetric] = useState('std');
  const [preferred, setPreferred] = useState('');
  const [pole, setPole] = useState(null);
  const root = snapshot && (active || pole?.snapshot===snapshot) ?
    '/api/research/workspace/models/'+encodeURIComponent(snapshot)+'/mlp-atlas' : null;
  const catalog = useApi(root);
  const known = catalog.data?.schema==='workspace_mlp_atlas.v1' && catalog.data.snapshot===snapshot &&
    Array.isArray(catalog.data.runs);
  const runs = known ? catalog.data.runs.filter(run=>run.width===width) : [];
  const inBlock = runs.filter(run=>run.blocks.includes(block));
  const run = inBlock.find(item=>item.run===preferred) || inBlock[0];
  const identity = run ? [snapshot, block, run.run, run.revision].join(':') : '';
  const query = run ? '?run='+encodeURIComponent(run.run)+'&revision='+encodeURIComponent(run.revision) : '';
  const layer = useApi(run ? root+'/'+block+query+'&metric='+metric : null);
  const card = useApi(run && Number.isInteger(unit) ? root+'/'+block+'/units/'+unit+query : null);
  const showPole = pole && pole.identity===identity;
  const field = useApi(showPole ? root+'/'+block+'/field'+query+'&sample='+pole.sample : null);
  const match = (data,schema) => run && data?.schema===schema && data.snapshot===snapshot && data.block===block &&
    data.run===run.run && data.revision===run.revision && data.width===width;
  const layerMatches = match(layer.data,'workspace_mlp_layer.v1') && layer.data.metric===metric;
  const fieldMatches = match(field.data,'workspace_mlp_field.v1') && showPole && field.data.sample===pole.sample &&
    field.data.document===pole.document && field.data.position===pole.position && field.data.token_id===pole.token_id;
  const vector = showPole ? (fieldMatches ? field.data.values : null) : (layerMatches ? layer.data.values : null);
  const values = vector?.length===width && vector.every(Number.isFinite) ? vector : null;
  const title = showPole ? '门控后激活 A' : metrics[metric];
  const source = showPole ? pole.document+' · token '+pole.position+'（ID '+pole.token_id+'）' : '自然语料固定读出';
  const vectorError = showPole ? field.error : layer.error;
  const vectorLoading = showPole ? field.loading : layer.loading;
  const missingArchive = !known ? '正在读取 MLP 普查目录…' : !catalog.data.runs.length ?
    '当前中心未提供此模型快照的 Goodfire 普查档案。导入原生档案后可重新读取。' : !runs.length ?
    '当前中心的普查档案与模型的 MLP 单元数不匹配。' : Number.isInteger(block)&&block>=0 ?
    `第 ${block+1} 层（B${block}）没有可读取的 Goodfire 普查档案。` : '选择已归档的模型层查看整层普查。';
  return {active:Boolean(root),run,inBlock, known, catalog, vectorError, vectorLoading,
    blocks:[...new Set(runs.flatMap(item=>item.blocks))].sort((a,b)=>a-b),
    values,title,source,metric,signed:showPole||metric!=='std', identity,
    isPole:Boolean(showPole), selectedPole:showPole?pole:null, local:catalog.local||layer.local||card.local||field.local,
    missing:catalog.error||(!run ? missingArchive :
      vectorError||(!values ? vectorLoading ? '正在读取整层数据…' : '读数与当前档案身份或维度不一致。' : '')),
    selectMetric:value=>{setMetric(value);setPole(null);},
    selectRun:value=>{setPreferred(value);setPole(null);},
    selectPole:sample=>setPole({...sample,identity,snapshot}),
    card:match(card.data,'workspace_mlp_unit.v1')&&card.data.unit===unit ? card.data : null,
    cardError:card.error||(card.data&&(!match(card.data,'workspace_mlp_unit.v1')||card.data.unit!==unit)?'单元报告与当前档案身份不一致。':''),
    cardLoading:card.loading,
    reload:()=>{catalog.reload();layer.reload();card.reload();field.reload();},
  };
}
