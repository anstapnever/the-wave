import { SHOTS } from '../src/timeline.js'; import * as SH from '../src/shots.js'; globalThis.createImageBitmap = async () => ({ width: 1, height: 1 }); globalThis.fetch = async () => ({ blob: async () => null, json: async () => ({}), arrayBuffer: async () => new ArrayBuffer(8) }); const A = await import('../src/act.js');
const D=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]); const N=SHOTS.length;
const V = SH.view || SH.cams || SH.CAM || SH.cam;
const spikes=(L)=>{const v=[];for(let i=1;i<L.length;i++)v.push(D(L[i],L[i-1]));const o=[];for(let i=1;i<v.length-1;i++){const m=Math.max(v[i-1],v[i+1],.004);if(v[i]>3*m&&v[i]>.03)o.push([i+1,+v[i].toFixed(3),+m.toFixed(3)])}return [Math.max(...v),o]};
for(const s of SHOTS){ const T=[];for(let t=s.a+1e-4;t<s.b-1e-4;t+=1/24)T.push(t); let out=s.id.padEnd(8);
  try{const P=T.map(t=>{const u=t-s.a,c=(SH.viewRide[s.id]||SH.view[s.id]||SH.view)(u,t);return c});const p=spikes(P.map(c=>c.pos)),l=spikes(P.map(c=>{const d=c.look.map((x,i)=>x-c.pos[i]),n=Math.hypot(...d);return d.map(x=>x/n*10)}));out+=` cam max ${p[0].toFixed(2)} m/f ${JSON.stringify(p[1].slice(0,4))} dir ${l[0].toFixed(2)} ${JSON.stringify(l[1].slice(0,4))}`}catch(e){out+=' cam? '+e.message}
  for(const w of ['hero','friend','robot']){let f;try{f=A.who(s.id,w)}catch{}if(!f)continue;try{const L=T.map(t=>f(t-s.a).pos);const r=spikes(L);out+=` | ${w} max ${r[0].toFixed(2)} ${JSON.stringify(r[1].slice(0,4))}`}catch(e){out+=` | ${w}? ${e.message.slice(0,50)}`}}
  console.log(out)}
