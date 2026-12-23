import {useEffect,useRef,useState} from 'react'
import {useScenePointer,SCENE_MOUSE_HINT} from '../../scenePointer.js'

import {paint,contains,colors} from './surface.js'
const initial={yaw:-.31,pitch:.91,x:0,y:0,zoom:1}
export default function RouteSurface({mat,selection,pick,flat,mode,side}){
  const ref=useRef(null),hits=useRef([]),[view,set]=useState(initial)
  const values=cell=>mode==='reuse'?cell.v:side==='delta'?cell.delta:side==='a'?cell.x:cell.y
  const max=Math.max(...mat.flatMap(row=>row.groups.map(x=>mode==='reuse'?x.v:side==='delta'?x.delta:Math.max(x.x,x.y))))
  const scale=max||1
  const hit=e=>{
    const r=ref.current.getBoundingClientRect()
    return hits.current.find(({faces})=>faces.some(poly=>contains(poly,e.clientX-r.left,e.clientY-r.top)))?.cell
  }
  const pointer=useScenePointer({
    onPan:(x,y)=>set(v=>({...v,x:v.x+x,y:v.y+y})),
    onRotate:(x,y)=>!flat&&set(v=>({...v,yaw:v.yaw+x*.01,pitch:Math.max(.22,Math.min(1.52,v.pitch+y*.01))})),
    onPick:e=>{
      const p=hit(e)
      if(!p)return
      if(mode==='reuse'){pick(p.l,p.unit);return}
      const {A,B}=mat[p.l-mat[0].groups[0].l]
      const value=i=>Math.abs(side==='delta'?A[i]-B[i]:side==='a'?A[i]:B[i])
      let unit=p.start
      for(let i=unit+1;i<p.start+p.width;i++)if(value(i)>value(unit))unit=i
      pick(p.l,unit)
    },
  })
  useEffect(()=>{
    const cv=ref.current
    function render(){hits.current=paint(cv,mat,selection,view,flat,cell=>mode==='reuse'?cell.v:side==='delta'?cell.delta:side==='a'?cell.x:cell.y,scale,mode==='hidden')}
    const obs=new ResizeObserver(render);obs.observe(cv);render()
    function zoom(e){e.preventDefault();set(v=>({...v,zoom:Math.max(.5,Math.min(9,v.zoom*Math.exp(-e.deltaY*.001)))}))}
    cv.addEventListener('wheel',zoom,{passive:false})
    return ()=>{obs.disconnect();cv.removeEventListener('wheel',zoom)}
  },[mat,selection,view,flat,scale,mode,side])
  const cell=mat[selection.l-mat[0].groups[0].l].groups.find(x=>selection.unit>=x.start&&selection.unit<x.start+x.width)
  return <div className="ca-figure">
    <canvas ref={ref} {...pointer} aria-label={'颜色知识图谱 '+(flat?'二维热力图':'三维热力图')} role="img" />
    <div className="ca-reset"><button type="button" onClick={()=>set(initial)}>复位视角</button></div>
    <div className="ca-key">{max?<><span>0</span><i style={{background:'linear-gradient(to right,'+colors.join(',')+')'}}/><span>{scale.toPrecision(3)}</span> 对数色阶 · 高度同色阶</>:'当前读数全部为零'}</div>
    <div className="ca-caption"><span>{flat?'二维俯视 · 左键平移 · 滚轮缩放':SCENE_MOUSE_HINT}</span><span>橙框 {mode==='hidden'?'L':'B'}{selection.l} / {cell.start}{cell.width>1?'–'+(cell.start+cell.width-1):''} {values(cell)?.toPrecision(4)??'无'}</span></div>
  </div>
}
