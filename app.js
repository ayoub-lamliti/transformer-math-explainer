'use strict';
const THEMES={
  light:{'--background':'#ffffff','--card':'#ffffff','--foreground':'#0f172a','--muted-foreground':'#64748b','--border':'#cbd5e1','--card-border':'#e2e8f0','--primary':'#4f46e5','--primary-foreground':'#ffffff','--code-foreground':'#0f172a'},
  dark:{'--background':'#0f172a','--card':'#1e293b','--foreground':'#f1f5f9','--muted-foreground':'#94a3b8','--border':'#334155','--card-border':'#334155','--primary':'#3b82f6','--primary-foreground':'#ffffff','--code-foreground':'#e2e8f0'}
};
function isLightBg(){
  if(document.documentElement.classList.contains('light'))return true;
  const bg=getComputedStyle(document.body).backgroundColor.match(/\d+/g);
  return bg?(+bg[0]*0.299 + +bg[1]*0.587 + +bg[2]*0.114)>140:true;
}
function applyThemeMode(mode){
  const t=THEMES[mode];if(!t)return;
  for(const[k,v]of Object.entries(t))document.documentElement.style.setProperty(k,v);
  document.documentElement.classList.toggle('light',mode==='light');
}
/* standalone browser fallback: only runs if opened locally outside Antigravity */
if(!getComputedStyle(document.documentElement).getPropertyValue('--background').trim()){
  applyThemeMode('light');
}
/* ================= config ================= */
const D=768,H=6,DH=128,DFF=3072,HKV_GQA=2,GS=H/HKV_GQA,NB=6,MAXT=14,SQ=Math.sqrt(DH);
const C3={Q:'59,130,246',K:'239,68,68',V:'16,185,129',H:['245,158,11','20,184,166','139,92,246','236,72,153','14,165,233','132,204,22'],M:'234,88,12',POS:'234,88,12',NEG:'37,99,235',G:'100,116,139'};
const EXAMPLES=['Data visualization empowers users to','Artificial intelligence is transforming the','The students opened their','Moroccan mint tea is','The GPU computes every matrix'];
const SPLITS={empowers:['em','powers'],transforming:['transform','ing'],moroccan:['Moroc','can']};
const CAND_W=['visualize','create','see','make','easily','quickly','explore','find','understand','build','better','identify','take','visually','analyze','discover','design','get','view','compare','use','generate','the','a','data','insights','and','with','their','patterns','learn','models','world','in','of','information','complex','books','stories','charts','new','more','share','sweet','hot','delicious','fast','multiplication'];

/* ================= utils ================= */
const $=s=>document.querySelector(s);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const f=(v,d=3)=>{if(v===-Infinity)return '−∞';if(v===Infinity)return '∞';if(Number.isNaN(v))return '—';const s=Math.abs(v).toFixed(d);return (v<0&&+s!==0?'−':'')+s;};
const fp=(v,d=3)=>{const s=f(v,d);return s.startsWith('−')?`(${s})`:s;};
const sh=(a,b)=>`(${a}, ${b})`;
function el(tag,cls,html){const e=document.createElement(tag);if(cls)e.className=cls;if(html!=null)e.innerHTML=html;return e;}
const samp=(N,n,off=0)=>Array.from({length:Math.min(n,N)},(_,i)=>off+Math.floor((i+.5)*N/Math.min(n,N)));
function hashStr(s){let h=2166136261;for(let i=0;i<s.length;i++){h^=s.charCodeAt(i);h=Math.imul(h,16777619);}return h>>>0;}
const seed=n=>hashStr(n)|0;
const tokId=w=>200+hashStr(w.toLowerCase())%50000;
function h32(i,s){let t=((i^s)+0x6D2B79F5)|0;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);t=(t^(t>>>14));t=Math.imul(t^s,0x85EBCA6B);t^=t>>>13;t=Math.imul(t,0xC2B2AE35);t^=t>>>16;return (t>>>0)/4294967296;}
const R3=1.7320508075688772;
const wv=(s,i,std)=>Math.fround((h32(i,s)*2-1)*R3*std);   // random-access weight (uniform, given std)
// block weights come from a pre-generated pool of 4M uniform(std=1) numbers, addressed by a seed-dependent permutation (fast + random access)
const PM=(1<<22)-1,POOL=new Float32Array(PM+1);for(let i=0;i<=PM;i++)POOL[i]=(h32(i,0x5eed)*2-1)*R3;
const pidx=(s,i)=>(((i^(s&PM))+((s>>>10)&PM))&PM);
const pw=(s,i,std)=>Math.fround(POOL[pidx(s,i)]*std);

const SE=seed('wte'),SP=seed('wpe'),SU=seed('lm_head');
const STD={E:1,P:.5,qkv:1/28,o:1/28,f1:1/28,f2:1/56,b:.02,U:3/28};
const CANDS=CAND_W.map(w=>({w,id:tokId(w)}));
function tokenize(text){const out=[];text.trim().split(/\s+/).filter(Boolean).forEach(w=>{const parts=SPLITS[w.toLowerCase()]||[w];parts.forEach(p=>out.push({text:p,id:tokId(p)}));});return out.slice(0,MAXT);}
function rms(a){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*a[i];return Math.sqrt(s/a.length)||1;}

/* ================= model (real forward pass, full sizes) ================= */
const ROW=new Float32Array(DFF);
// C = A @ W + bias, W (K,N) generated row by row (each W row is built once and reused for all T tokens: cache friendly)
function matmulW(A,T,K,N,s,std,bias){const C=new Float32Array(T*N),xm=s&PM,off=(s>>>10)&PM;
  if(bias)for(let t=0;t<T;t++)C.set(bias,t*N);
  for(let k=0;k<K;k++){const base=k*N;for(let j=0;j<N;j++)ROW[j]=POOL[(((base+j)^xm)+off)&PM]*std;
    for(let t=0;t<T;t++){const a=A[t*K+k],co=t*N;for(let j=0;j<N;j++)C[co+j]+=a*ROW[j];}}
  return C;}
function biasArr(s,n){const b=new Float32Array(n);for(let i=0;i<n;i++)b[i]=wv(s,i,STD.b);return b;}
function layerNorm(x,T,N){const y=new Float32Array(T*N),mean=[],std=[];for(let t=0;t<T;t++){let m=0;for(let j=0;j<N;j++)m+=x[t*N+j];m/=N;let v=0;for(let j=0;j<N;j++){const d=x[t*N+j]-m;v+=d*d;}v/=N;const sd=Math.sqrt(v+1e-5);for(let j=0;j<N;j++)y[t*N+j]=(x[t*N+j]-m)/sd;mean.push(m);std.push(sd);}return {y,mean,std};}
const gelu=x=>0.5*x*(1+Math.tanh(0.7978845608*(x+0.044715*x*x*x)));
function seedsOf(b){const p='b'+b+'.',o={};['q','k','v','o','f1','f2','bq','bk','bv','bo','b1','b2'].forEach(n=>o[n]=seed(p+n));return o;}
function addArr(a,b){const c=new Float32Array(a.length);for(let i=0;i<a.length;i++)c[i]=a[i]+b[i];return c;}
function cat(a,b){if(!a)return b;const c=new Float32Array(a.length+b.length);c.set(a);c.set(b,a.length);return c;}
// P = trace of the same block for the first P.T tokens (causal ⇒ old rows never change, like a KV cache): only new rows are computed
function runBlock(x,T,b,P,mode){
  const gqa=mode==='gqa',nkv=gqa?HKV_GQA:H,kvDim=nkv*DH;
  const T0=P?P.T:0,Tn=T-T0,s=seedsOf(b),xn=x.subarray(T0*D);
  const Ln=layerNorm(xn,Tn,D),L1={y:cat(P&&P.L1.y,Ln.y),mean:(P?P.L1.mean:[]).concat(Ln.mean),std:(P?P.L1.std:[]).concat(Ln.std)};
  const bq=P?P.bq:biasArr(s.bq,D),bk=P?P.bk:biasArr(s.bk,kvDim),bv=P?P.bv:biasArr(s.bv,kvDim),bo=P?P.bo:biasArr(s.bo,D),b1=P?P.b1:biasArr(s.b1,DFF),b2=P?P.b2:biasArr(s.b2,D);
  const Q=cat(P&&P.Q,matmulW(Ln.y,Tn,D,D,s.q,STD.qkv,bq)),K=cat(P&&P.K,matmulW(Ln.y,Tn,D,kvDim,s.k,STD.qkv,bk)),V=cat(P&&P.V,matmulW(Ln.y,Tn,D,kvDim,s.v,STD.qkv,bv));
  const scores=[],A=[],out=new Float32Array(T*D);if(P)out.set(P.out.subarray(0,T0*D));
  for(let h=0;h<H;h++){
    const S0=new Float64Array(T*T),Aw=new Float64Array(T*T),o=h*DH,kvh=gqa?Math.floor(h/GS):h,ko=kvh*DH;
    for(let i=0;i<T;i++)for(let j=0;j<T;j++){if(i<T0&&j<T0){S0[i*T+j]=P.scores[h][i*T0+j];continue;}let d=0;for(let k=0;k<DH;k++)d+=Q[i*D+o+k]*K[j*kvDim+ko+k];S0[i*T+j]=d;}
    for(let i=0;i<T;i++){if(i<T0){for(let j=0;j<T0;j++)Aw[i*T+j]=P.A[h][i*T0+j];continue;}let m=-Infinity;for(let j=0;j<=i;j++)m=Math.max(m,S0[i*T+j]/SQ);let z=0;for(let j=0;j<=i;j++){const e=Math.exp(S0[i*T+j]/SQ-m);Aw[i*T+j]=e;z+=e;}for(let j=0;j<=i;j++)Aw[i*T+j]/=z;}
    for(let i=T0;i<T;i++)for(let k=0;k<DH;k++){let acc=0;for(let j=0;j<=i;j++)acc+=Aw[i*T+j]*V[j*kvDim+ko+k];out[i*D+o+k]=acc;}
    scores.push(S0);A.push(Aw);
  }
  const attnN=matmulW(out.subarray(T0*D),Tn,D,D,s.o,STD.o,bo),midN=addArr(xn,attnN);
  const L2n=layerNorm(midN,Tn,D),L2={y:cat(P&&P.L2.y,L2n.y),mean:(P?P.L2.mean:[]).concat(L2n.mean),std:(P?P.L2.std:[]).concat(L2n.std)};
  const hidN=matmulW(L2n.y,Tn,D,DFF,s.f1,STD.f1,b1),actN=new Float32Array(hidN.length);for(let i=0;i<hidN.length;i++)actN[i]=gelu(hidN[i]);
  const mlpN=matmulW(actN,Tn,DFF,D,s.f2,STD.f2,b2),yN=addArr(midN,mlpN);
  return {T,mode,nkv,kvDim,x,L1,Q,K,V,bq,bk,bv,scores,A,out,bo,attn:cat(P&&P.attn,attnN),mid:cat(P&&P.mid,midN),L2,b1,hid:cat(P&&P.hid,hidN),act:cat(P&&P.act,actN),b2,mlp:cat(P&&P.mlp,mlpN),y:cat(P&&P.y,yN),s};
}
const S={text:EXAMPLES[0],tokens:[],blocks:null,emb:null,final:null,block:0,head:0,mode:'mha',temp:.8,sampMode:'k',k:5,p:.9,tie:false,attn4d:false,lang:'en',zoom:1,zoomSet:false,gen:0,lastGen:-1,modal:null};
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function compute(){
  const my=++S.gen;$('#busy').style.display='block';$('#busy').textContent='computing…';await sleep(20);
  const t0=performance.now(),toks=S.tokens,T=toks.length;
  const x=new Float32Array(T*D);
  for(let t=0;t<T;t++)for(let j=0;j<D;j++)x[t*D+j]=wv(SE,toks[t].id*D+j,STD.E)+wv(SP,t*D+j,STD.P);
  const blocks=[];let cur=x;
  const inc=S.blocks&&S.blocks[0].mode===S.mode&&S.prevIds&&T>S.prevIds.length&&S.prevIds.every((id,i)=>id===toks[i].id);
  for(let b=0;b<NB;b++){$('#busy').textContent=`computing block ${b+1}/${NB}${inc?' (new token only — cached rows reused)':''}…`;await sleep(0);if(my!==S.gen)return;const tr=runBlock(cur,T,b,inc?S.blocks[b]:null,S.mode);blocks.push(tr);cur=tr.y;}
  const last=cur.slice((T-1)*D,T*D),LF=layerNorm(last,1,D);
  const logitsSep=CANDS.map(c=>{let z=0;for(let j=0;j<D;j++)z+=LF.y[j]*wv(SU,c.id*D+j,STD.U);return z;});
  const logitsTie=CANDS.map(c=>{let z=0;for(let j=0;j<D;j++)z+=LF.y[j]*wv(SE,c.id*D+j,STD.E);return z;});
  if(my!==S.gen)return;
  S.emb={x};S.blocks=blocks;S.prevIds=toks.map(t=>t.id);S.inc=inc;S.final={last,LF,logitsSep,logitsTie,logits:S.tie?logitsTie:logitsSep};S.ms=performance.now()-t0;
  updateProbs();$('#busy').style.display='none';
  $('#status').textContent=`real forward pass (${S.mode.toUpperCase()}): ${T} tokens × 6 blocks in ${Math.round(S.ms)} ms${inc?' (only the new token computed: causal ⇒ old rows are cached)':''}`;
  render();if(S.modal)renderModal();
}
function updateProbs(){
  const F=S.final;if(!F)return;
  F.logits=S.tie?F.logitsTie:F.logitsSep;
  const z=F.logits.map(v=>v/S.temp);
  const order=[...z.keys()].sort((a,b)=>z[b]-z[a]);
  const m=z[order[0]];
  const rawE=z.map(v=>Math.exp(v-m));
  const rawSum=rawE.reduce((a,b)=>a+b,0);
  const rawP=rawE.map(v=>v/rawSum);
  const keep=new Set();
  if(S.sampMode==='k'){
    order.slice(0,S.k).forEach(i=>keep.add(i));
  }else{
    let cum=0;
    for(const i of order){keep.add(i);cum+=rawP[i];if(cum>=S.p)break;}
  }
  const e=rawE.map((v,i)=>keep.has(i)?v:0);
  const sum=e.reduce((a,b)=>a+b,0);
  F.z=z;F.order=order;F.keep=keep;F.rawP=rawP;F.e=e;F.sum=sum;F.probs=e.map(v=>v/sum);
}

/* ================= colors ================= */
const DIV=n=>{if(!isFinite(n))return 'rgba(100,116,139,.18)';const a=Math.min(1,Math.abs(n));return n>=0?`rgba(${C3.POS},${a.toFixed(3)})`:`rgba(${C3.NEG},${a.toFixed(3)})`;};
const HUE=rgb=>n=>`rgba(${rgb},${(0.1+0.9*Math.min(1,Math.abs(n))).toFixed(3)})`;
const SEQ=rgb=>n=>`rgba(${rgb},${clamp(n,0,1).toFixed(3)})`;

/* ================= texts (EN / Darija) ================= */
const EXP={
emb:{en:"Every token → an ID → the ID selects ONE row of the embedding table E (50257, 768). Then the position row P[pos] is added (GPT-2 style, not RoPE). Result: X, one row of 768 numbers per token.",ar:"كل token كيولي ID، والـ ID كيختار سطر واحد من جدول E (50257, 768). من بعد كنزيدو سطر البلاصة P[pos] (بحال GPT-2، ماشي RoPE). النتيجة X: كل token عندو سطر فيه 768 رقم."},
embB:{en:"Blocks 2…6 don't look at the embedding again: their input is simply the output of the previous block, same shape (T, 768), but with different weights.",ar:"البلوكات 2…6 ما كيرجعوش للـ embedding: الدخلة ديالهم هي الخرجة ديال البلوك اللي قبل، نفس الشكل (T, 768)، ولكن بأوزان أخرين."},
ln:{en:"LayerNorm works on each row (token) alone: subtract its mean μ, divide by its std σ → the 768 numbers get mean 0 and std 1 (then ×γ + β; at init γ=1, β=0). original_x is saved BEFORE this, for the residual.",ar:"LayerNorm كتخدم على كل سطر (token) بوحدو: كتنقص المتوسط μ وكتقسم على σ → الـ 768 رقم كيوليو متوسطهم 0 وانحرافهم 1 (ومن بعد ×γ + β؛ فالبداية γ=1 و β=0). original_x كنحتافظو بيه قبل هادشي باش نديرو بيه الـ residual."},
qkv:{en:"The projection happens OUTSIDE the heads, on the full 768. Fused version: one matrix W_qkv (768, 2304) = [W_Q | W_K | W_V]. Each output cell = one row of X (768 numbers) · one column of W (768 numbers) = 768 multiplications added together. Hover any cell of the result.",ar:"الـ projection كتوقع برا الـ heads، على 768 كاملين. النسخة Fused: مصفوفة وحدة W_qkv (768, 2304) = [W_Q | W_K | W_V]. كل خانة فالنتيجة = سطر من X (768 رقم) · عمود من W (768 رقم) = 768 ضربة ومن بعد كنجمعوهم. دوز الفأرة على أي خانة فالنتيجة."},
qkv_gqa:{en:"GQA projection: Q keeps 6 heads = 768 columns, while K and V only compute 2 KV heads = 256 columns each! So fused W_qkv is (768, 1280) instead of (768, 2304) — cutting K/V weights and KV cache by 67%.",ar:"الـ projection فـ GQA: ‏Q كيبقاو فيه 6 heads = 768 عمود، أما K و V كيتحسبو غير بـ 2 KV heads = 256 عمود لكل واحد! إذن W_qkv كيولي (768, 1280) بلاصة (768, 2304) — وكنقصو 67% من الكاش ديال K/V."},
qkvW:{en:"Same thing, unfused: X (T,768) @ W (768,768) + b = (T,768). The fused result is exactly Q, K and V glued side by side.",ar:"نفس الحاجة بلا fused: X (T,768) @ W (768,768) + b = (T,768). النتيجة ديال fused هي Q و K و V لاصقين جنب لجنب."},
qkvW_gqa:{en:"Unfused in GQA: Q still uses (768, 768) → (T, 768), while K and V use smaller (768, 256) weights → (T, 256) = 2 KV heads shared across the 6 Q heads (3 Q per KV).",ar:"بلا fused فـ GQA: ‏Q كيبقى يضرب فـ (768, 768) → (T, 768)، أما K و V كيضربو غير فـ (768, 256) → (T, 256) = 2 KV heads مشتركين بين الـ 6 Q heads (كل 3 Q على KV واحد)."},
split:{en:"Split by COLUMNS into 6 heads of 128 columns each (0…127, 128…255, …, 640…767). Normal MHA: each of the 6 heads gets its OWN Q, K and V (n_kv_heads = n_heads = 6).",ar:"كنقسمو بالأعمدة لـ 6 heads، كل واحد فيه 128 عمود (0…127, 128…255, …, 640…767). MHA عادي: كل head عندو Q و K و V ديالو (n_kv_heads = n_heads = 6)."},
split_gqa:{en:"GQA mode: Q splits into 6 heads of 128 cols, while K (T, 256) and V (T, 256) split into 2 KV groups! Group 1 (Heads 1–3) shares KV[:, 0:128], and Group 2 (Heads 4–6) shares KV[:, 128:256].",ar:"فـ GQA: ‏Q كيتقسم لـ 6 heads من 128 عمود، أما K (T, 256) و V (T, 256) كيتقسمو غير لـ 2 KV groups! الـ Group 1 (Heads 1–3) كيشاركو KV[:, 0:128]، و Group 2 (Heads 4–6) كيشاركو KV[:, 128:256]."},
a0:{en:"Inside the head there is no 768 anymore, only 128. Q_h (T,128) @ K_hᵀ (128,T) = S (T,T). .T flips K_h: rows ↔ columns. Cell [i,j] = row i of Q_h · row j of K_h = 128 multiplications → how much token i 'matches' token j.",ar:"داخل الـ head ماكاينش 768، غير 128. Q_h (T,128) @ K_hᵀ (128,T) = S (T,T). ‎.T كتقلب K_h: السطور ↔ الأعمدة. الخانة [i,j] = سطر i من Q_h · سطر j من K_h = 128 ضربة → شحال token i كيتوافق مع token j."},
a0_4d:{en:"In batched 4D tensors (B, 6, T, 128), .T would flip ALL 4 axes into (128, T, 6, B) — wrong! Instead we use .mT (swapaxes -1, -2) to transpose only the last two dims → (B, 6, 128, T), so one @ runs all 6 heads in parallel.",ar:"فـ 4D tensors (B, 6, T, 128)، ‎.T كتقلب الأبعاد بربعة لـ (128, T, 6, B) — غلط! داكشي علاش كنستعملو ‎.mT (swapaxes -1, -2) اللي كتقلب غير آخر جوج أبعاد → (B, 6, 128, T)، وهكا @ وحدة كتحسب الـ 6 heads كاملين فدقة واحدة."},
a0_4d_gqa:{en:"In GQA 4D tensors: Q has 6 heads (B, 6, T, 128), while K has 2 KV heads (B, 2, T, 128). We repeat each KV head ×3 along the head axis → (B, 6, T, 128), then .mT swaps the last two dims → (B, 6, 128, T).",ar:"فـ GQA 4D: ‏Q عندو 6 heads ‏(B, 6, T, 128)، أما K عندو 2 KV heads ‏(B, 2, T, 128). كنعاودو كل KV head 3 مرات (repeat ×3) → (B, 6, T, 128)، ومن بعد ‎.mT كتقلب آخر جوج أبعاد → (B, 6, 128, T)."},
a1:{en:"Divide every score by √128 ≈ 11.31 so the numbers stay small; otherwise softmax becomes almost one-hot.",ar:"كنقسمو كل score على √128 ≈ 11.31 باش الأرقام يبقاو صغار، وإلا softmax غادي يعطي تقريبا 1 لوحدة و 0 للباقي."},
a2:{en:"Causal mask: token i may only look at itself and the tokens before it. Everything above the diagonal (j > i = the future) becomes −∞.",ar:"Causal mask: token i يقدر يشوف غير راسو واللي قبلو. كلشي فوق القطر (j > i = المستقبل) كيولي −∞."},
a3:{en:"Softmax on each ROW: p = e^(s − max) / Σ e^(s − max). e^−∞ = 0, so the future gets weight 0. Every row sums to 1. Hover a row to see its calculation.",ar:"Softmax على كل سطر: p = e^(s − max) / Σ e^(s − max). ‏e^−∞ = 0 إذن المستقبل كياخد 0. مجموع كل سطر = 1. دوز الفأرة على سطر باش تشوف الحساب ديالو."},
a4:{en:"A (T,T) @ V_h (T,128) = out_h (T,128). Row i of the output = Σ_j A[i,j] · V_h[j] — a weighted mix of the value rows of the tokens that token i looks at.",ar:"A (T,T) @ V_h (T,128) = out_h (T,128). السطر i فالخرجة = Σ_j A[i,j] · V_h[j] — خليط موزون ديال سطور V ديال الـ tokens اللي token i كيشوف فيهم."},
cat0:{en:"CONCATENATE the 6 heads side by side (do NOT add them): [out_1 | … | out_6] = (T, 6×128) = (T, 768). Each head owns 128 columns.",ar:"كنلصقو الـ 6 heads جنب لجنب (ماشي كنجمعوهم!): [out_1 | … | out_6] = (T, 6×128) = (T, 768). كل head عندو 128 عمود."},
cat1:{en:"W_O (768, 768) = the output weights. Each output cell = a full concat row (768 numbers, all 6 heads) · one column of W_O (768) → this is where the 6 heads get MIXED together.",ar:"W_O (768, 768) = الأوزان ديال الخرجة. كل خانة = سطر concat كامل (768 رقم، الـ 6 heads كاملين) · عمود من W_O (768) → هنا فين كيتخلطو الـ 6 heads مع بعضياتهم."},
res1:{en:"Residual: mid_x = original_x + attention_out, cell by cell (same shape (T,768)). The original information flows around the attention.",ar:"Residual: mid_x = original_x + attention_out خانة بخانة (نفس الشكل (T,768)). المعلومة الأصلية كتدوز من جنب الـ attention."},
res2:{en:"Second residual: out = mid_x + MLP_out. This (T,768) is the output of the block = the input of the next block.",ar:"الـ residual التاني: out = mid_x + MLP_out. هاد (T,768) هي الخرجة ديال البلوك = الدخلة ديال البلوك اللي من بعد."},
m1:{en:"Expand: (T,768) @ W1 (768, 3072) + b1 = (T, 3072). Every token gets 4× more numbers. Each token is processed alone here (no mixing between tokens).",ar:"التكبير: (T,768) @ W1 (768, 3072) + b1 = (T, 3072). كل token كياخد 4 مرات أرقام كثر. هنا كل token كيتعالج بوحدو (ما كاينش خلط بين الـ tokens)."},
m2:{en:"GELU is applied to each of the T×3072 numbers alone: negatives are squashed toward 0, positives pass almost unchanged.",ar:"GELU كتطبق على كل رقم من T×3072 بوحدو: السالبين كيتزيرو قريب من 0، والموجبين كيدوزو تقريبا كيف ما هوما."},
m3:{en:"Contract back: (T,3072) @ W2 (3072, 768) + b2 = (T,768). Here each cell is a dot product of 3072 numbers.",ar:"كنرجعو نصغرو: (T,3072) @ W2 (3072, 768) + b2 = (T,768). هنا كل خانة هي dot product ديال 3072 رقم."},
o0:{en:"After the last block: a final LayerNorm, then only the LAST token's row (1, 768) is used to predict the next token.",ar:"من بعد آخر بلوك: LayerNorm أخير، ومن بعد كناخدو غير السطر ديال آخر token (1, 768) باش نتوقعو الكلمة الجاية."},
o1:{en:"LM head: (1,768) @ W_U (768, 50257) = logits (1, 50257): one score per vocabulary word. Here 48 candidate columns are shown. You can toggle Separate W_U vs GPT-2 Weight Tying (W_U = Eᵀ).",ar:"LM head: ‏(1,768) @ W_U (768, 50257) = logits (1, 50257): score لكل كلمة فالـ vocabulary. هنا كنوريو 48 عمود. تقدر تبدل بين W_U بوحدها و Weight Tying ديال GPT-2 (W_U = Eᵀ)."},
o1_tie:{en:"Weight Tying ON (W_U = Eᵀ): the LM head reuses the SAME embedding matrix E transposed! With untrained random weights, h still correlates with the last token's embedding row; in a trained GPT-2 it shares word geometry and saves 38.6M parameters.",ar:"Weight Tying خدام (W_U = Eᵀ): LM head كيعاود يستعمل نفس مصفوفة الـ embedding E مقلوبة! بأوزان عشوائية غير متعلمة، h كيبقى قريب من آخر token؛ فـ GPT-2 متعلم هادشي كيشارك الهندسة ديال الكلمات وكينقص 38.6M باراميتر."},
o2:{en:"Divide the logits by the temperature, apply Top-k (keep k highest) or Top-p (keep smallest set with cumulative prob ≥ p), re-normalize → sample one word. Generate appends it and runs again.",ar:"كنقسمو الـ logits على temperature، كنطبقو Top-k (أعلى k كلمات) أو Top-p (أصغر مجموعة مجموع احتمالاتها ≥ p)، كنعاودو التطبيع → وكنختارو كلمة. Generate كيزيدها ويعاود الحساب."},
gpu:{en:"On a GPU this whole matmul is ONE GEMM: all the dot products are computed at the same time (Tensor Cores) — no Python loop.",ar:"فالـ GPU هاد الضرب كامل هو GEMM واحد: كاع الـ dot products كيتحسبو فنفس الوقت (Tensor Cores) — بلا loop."},
gpuModal:{en:"In X(T,768) @ W(768,768), a CPU loops cell-by-cell and can branch (if/switch). A GPU does NO if/switch inside GEMM: every Tensor Core executes the exact same multiply-accumulate (a·b + c) on matrix tiles simultaneously. Tensor Cores were introduced in NVIDIA Volta (2017) for AI matrix math, building on GPU parallel cores originally made for 3D graphics.",ar:"فـ X(T,768) @ W(768,768)، الـ CPU كيدور خانة بخانة ويقدر يدير switch/if. الـ GPU ما كيديرش switch فـ GEMM: كاع الـ Tensor Cores كينفدو نفس العملية (a·b + c) على مربعات المصفوفة فدقة واحدة! الـ Tensor Cores تزادو فـ 2017 (NVIDIA Volta) للـ AI، فوق معمارية التوازي اللي كانت أصلا ديال الغرافيك 3D."},
rand:{en:"Weights are random (seeded), not trained — so the predicted words are meaningless, but every number is the real result of the NumPy math shown. Click any part of the diagram to open its math.",ar:"الأوزان عشوائية (seed)، ماشي متعلمة — داكشي علاش الكلمات المتوقعة ما عندهاش معنى، ولكن كل رقم هو النتيجة الحقيقية ديال الحساب. كليكي على أي جزء فالرسم باش يتحل الحساب ديالو."}
};
const tx=k=>EXP[k][S.lang];
function expl(k){const d=el('div','expl text-sm',esc(tx(k)));if(S.lang==='ar')d.dir='rtl';return d;}
function code(s){return el('pre','code',esc(s));}
const op=s=>el('div','op',esc(s));

/* ================= heatmap component ================= */
function Heat(o){
  const R=o.R,C=o.C,cw=o.cw,ch=o.ch,vals=new Float64Array(R*C);
  for(let r=0;r<R;r++)for(let c=0;c<C;c++)vals[r*C+c]=o.get(r,c);
  let sc=o.scale;if(!sc){const a=Array.from(vals,Math.abs).filter(isFinite).sort((x,y)=>x-y);sc=a.length?(a[Math.floor((a.length-1)*.97)]||a[a.length-1]||1):1;}
  const wrap=el('div','flex flex-col items-center gap-1 shrink-0');
  if(o.title)wrap.append(el('div','text-xs font-semibold whitespace-nowrap',o.title));
  const row=el('div','flex items-start gap-1');
  if(o.labels){const lab=el('div','flex flex-col items-end');o.labels.forEach(t=>{const d=el('div','text-xs muted whitespace-nowrap',esc(t.length>13?t.slice(0,12)+'…':t));d.style.height=ch+'px';d.style.lineHeight=ch+'px';lab.append(d);});row.append(lab);}
  const box=el('div','relative'),cv=document.createElement('canvas');cv.className='hm';box.append(cv);
  const hr=el('div','hlb'),hc=el('div','hlb'),hx=el('div','hlb');box.append(hr,hc,hx);
  const dpr=window.devicePixelRatio||1;cv.width=C*cw*dpr;cv.height=R*ch*dpr;cv.style.width=C*cw+'px';cv.style.height=R*ch+'px';
  const g=cv.getContext('2d');g.scale(dpr,dpr);
  for(let r=0;r<R;r++)for(let c=0;c<C;c++){const v=vals[r*C+c];g.fillStyle=(o.color||DIV)(v/sc,r,c);g.fillRect(c*cw,r*ch,cw,ch);if(v===-Infinity){g.fillStyle='rgba(100,116,139,.55)';g.fillRect(c*cw+cw/2-1,r*ch+ch/2-1,2,2);}}
  row.append(box);wrap.append(row);
  if(o.shape)wrap.append(el('div','text-xs font-mono muted whitespace-nowrap',o.shape));
  const api={wrap,onHover:null,hl(r,c){[hr,hc,hx].forEach(d=>d.style.display='none');
    if(r!=null&&c!=null){Object.assign(hx.style,{display:'block',left:c*cw-1+'px',top:r*ch-1+'px',width:cw+2+'px',height:ch+2+'px'});}
    else if(r!=null){Object.assign(hr.style,{display:'block',left:'-1px',top:r*ch-1+'px',width:C*cw+2+'px',height:ch+2+'px'});}
    else if(c!=null){Object.assign(hc.style,{display:'block',left:c*cw-1+'px',top:'-1px',width:cw+2+'px',height:R*ch+2+'px'});}}};
  cv.addEventListener('mousemove',e=>{const b=cv.getBoundingClientRect();const c=clamp(Math.floor((e.clientX-b.left)/cw),0,C-1),r=clamp(Math.floor((e.clientY-b.top)/ch),0,R-1);api.onHover&&api.onHover(r,c);});
  return api;
}

/* ================= matmul explorer: row × column ================= */
function MatMul(o){
  const R=o.A.R,K=o.K,kIdx=o.kIdx,nIdx=o.nIdx,kd=kIdx.length,nd=nIdx.length,N=o.N;
  const s=clamp(Math.floor(200/kd),3,24),bw=clamp(Math.floor(330/nd),3,24),rh=R<=8?16:13;
  const A=Heat({R,C:kd,get:(r,c)=>o.A.get(r,kIdx[c]),cw:s,ch:rh,color:o.A.color,labels:o.A.labels,title:o.A.title,shape:o.A.shape});
  const B=Heat({R:kd,C:nd,get:(r,c)=>o.B.get(kIdx[r],nIdx[c]),cw:bw,ch:s,color:o.B.color,title:o.B.title,shape:o.B.shape});
  const Bi=o.bias?Heat({R:1,C:nd,get:(r,c)=>o.bias.get(nIdx[c]),cw:bw,ch:12,color:o.bias.color,title:o.bias.title,shape:o.bias.shape}):null;
  const Cc=Heat({R,C:nd,get:(r,c)=>o.C.get(r,nIdx[c]),cw:bw,ch:rh,color:o.C.color,labels:o.A.labels,title:o.C.title,shape:o.C.shape});
  const box=el('div','space-y-2'),row=el('div','flex flex-wrap items-center gap-3');
  row.append(A.wrap,op('×'),B.wrap);if(Bi)row.append(op('+'),Bi.wrap);row.append(op('='),Cc.wrap);
  const note=el('div','text-xs muted',`Drawn: ${kd===K?'all '+K:kd+' of '+K} inner dims${nd===N?'':' · '+nd+' of '+N+' columns'} (sampled for display) — the calculation below always uses all ${K}. Hover a cell of <b>${esc(o.C.sym)}</b>, a row of <b>${esc(o.A.sym)}</b> or a column of <b>${esc(o.B.sym)}</b>.`);
  const calc=el('div','calc'),sp=el('div','flex flex-wrap items-center gap-3'),cv=document.createElement('canvas');
  sp.append(cv,el('div','text-xs muted',`<span style="color:rgb(${C3.POS})">■</span>/<span style="color:rgb(${C3.NEG})">■</span> each bar = one product a·b (${K} bars) &nbsp; — line = running sum`));
  box.append(row,note,calc,sp);
  let cur=[0,0];
  function sel(r,c){cur=[r,c];A.hl(r,null);B.hl(null,c);Cc.hl(r,c);if(Bi)Bi.hl(null,c);
    const j=nIdx[c],P=new Float64Array(K);let sum=0;for(let k=0;k<K;k++){P[k]=o.A.get(r,k)*o.B.get(k,j);sum+=P[k];}
    const all=K<=14,ks=all?[...Array(K).keys()]:[0,1,2];
    let terms=ks.map(k=>`(${f(o.A.get(r,k))}×${f(o.B.get(k,j))})`).join(' + ');if(!all)terms+=` + … + (${f(o.A.get(r,K-1))}×${f(o.B.get(K-1,j))})`;
    const bv=o.bias?o.bias.get(j):0,rn=o.A.labels?o.A.labels[r]:r,cn=o.colName?o.colName(j):'#'+j;
    const desc=S.lang==='ar'?`<div dir="rtl" style="font-family:inherit">السطر <b>"${esc(rn)}"</b> من ${esc(o.A.sym)} (${K} رقم) × العمود <b>${esc(cn)}</b> من ${esc(o.B.sym)} (${K} رقم) → ${K} ضربة، ومن بعد مجموع واحد.</div>`:`<div>row <b>"${esc(rn)}"</b> of ${esc(o.A.sym)} (${K} numbers) × column <b>${esc(cn)}</b> of ${esc(o.B.sym)} (${K} numbers) → ${K} multiplications, then one sum.</div>`;
    calc.innerHTML=desc+`<div><b>${esc(o.C.sym)}[${r}, ${j}]</b> = Σ<sub>k=0</sub><sup>${K-1}</sup> ${esc(o.A.sym)}[${r},k] · ${esc(o.B.sym)}[k,${j}]${o.bias?' + b['+j+']':''}</div><div>= ${terms}</div><div>= ${f(sum,4)}${o.bias?` + ${fp(bv,4)} = <b>${f(sum+bv,4)}</b>`:''} &nbsp;<span class="muted">✓ stored value ${f(o.C.get(r,j),4)}</span></div>`;
    drawSpark(cv,P);}
  A.onHover=r=>sel(r,cur[1]);B.onHover=(r,c)=>sel(cur[0],c);if(Bi)Bi.onHover=(r,c)=>sel(cur[0],c);Cc.onHover=(r,c)=>sel(r,c);
  sel(0,0);return box;
}
function drawSpark(cv,P){const w=620,h=64,dpr=window.devicePixelRatio||1;cv.width=w*dpr;cv.height=h*dpr;cv.style.width=w+'px';cv.style.height=h+'px';cv.style.maxWidth='100%';
  const g=cv.getContext('2d');g.scale(dpr,dpr);const K=P.length,mid=h/2;let mx=0;for(const v of P)mx=Math.max(mx,Math.abs(v));mx=mx||1;
  g.fillStyle='rgba(100,116,139,.25)';g.fillRect(0,mid,w,1);
  const bar=(x,bw,v)=>{g.fillStyle=v>=0?`rgba(${C3.POS},.85)`:`rgba(${C3.NEG},.85)`;const hh=Math.abs(v)/mx*(mid-3);g.fillRect(x,v>=0?mid-hh:mid,bw,Math.max(.5,hh));};
  if(K<=w){const bw=w/K;for(let k=0;k<K;k++)bar(k*bw,Math.max(1,bw-1),P[k]);}
  else{const per=K/w;for(let x=0;x<w;x++){let best=0;for(let k=Math.floor(x*per);k<Math.floor((x+1)*per);k++)if(Math.abs(P[k])>Math.abs(best))best=P[k];bar(x,1,best);}}
  let cs=0,cm=0;const cum=[];for(let k=0;k<K;k++){cs+=P[k];cum.push(cs);cm=Math.max(cm,Math.abs(cs));}cm=cm||1;
  g.strokeStyle=getComputedStyle(document.body).color;g.lineWidth=1.6;g.beginPath();cum.forEach((v,k)=>{const x=(k+.5)/K*w,y=mid-v/cm*(mid-3);k?g.lineTo(x,y):g.moveTo(x,y);});g.stroke();}

/* ================= element-wise explorer ================= */
function Elem(o){
  const cw=clamp(Math.floor(300/o.cIdx.length),3,12),rh=o.R<=8?16:13;
  const hs=o.mats.map((m,mi)=>Heat({R:o.R,C:o.cIdx.length,get:(r,c)=>m.get(r,o.cIdx[c]),cw,ch:rh,color:m.color,labels:mi===0?o.labels:null,title:m.title,shape:m.shape}));
  const box=el('div','space-y-2'),row=el('div','flex flex-wrap items-center gap-3');
  hs.forEach((h,i)=>{row.append(h.wrap);if(o.ops[i])row.append(op(o.ops[i]));});
  const calc=el('div','calc');box.append(row,el('div','text-xs muted',`Showing ${o.cIdx.length} of ${o.N} columns. Hover any cell — the same position is used in every matrix.`),calc);
  const sel=(r,c)=>{hs.forEach(h=>h.hl(r,c));calc.innerHTML=o.line(r,o.cIdx[c]);};
  hs.forEach(h=>h.onHover=sel);sel(o.R-1,0);return box;
}
function MatTable(o){
  const t=el('table','mx');let hh='<tr><th></th>'+o.cl.map(c=>`<th title="${esc(c)}">${esc(c)}</th>`).join('')+(o.extra?`<th>${esc(o.extra.title)}</th>`:'')+'</tr>';
  for(let r=0;r<o.R;r++){hh+=`<tr data-r="${r}"><th style="text-align:right" title="${esc(o.rl[r])}">${esc(o.rl[r])}</th>`;for(let c=0;c<o.C;c++){const v=o.get(r,c);hh+=`<td class="c" style="background:${o.color(v,r,c)}">${o.fmt(v)}</td>`;}if(o.extra)hh+=`<td>${o.extra.get(r)}</td>`;hh+='</tr>';}
  t.innerHTML=hh;if(o.onRow)t.querySelectorAll('tr[data-r]').forEach(tr=>tr.addEventListener('mouseenter',()=>o.onRow(+tr.dataset.r)));
  const w=el('div','overflow-x-auto');w.append(t);return w;
}
function drawGelu(cv,xv){const w=260,h=150,dpr=window.devicePixelRatio||1;cv.width=w*dpr;cv.height=h*dpr;cv.style.width=w+'px';cv.style.height=h+'px';const g=cv.getContext('2d');g.scale(dpr,dpr);
  const X0=-4,X1=4,Y0=-1,Y1=4,px=x=>(x-X0)/(X1-X0)*w,py=y=>h-(y-Y0)/(Y1-Y0)*h;const fg=getComputedStyle(document.body).color;
  g.strokeStyle='rgba(100,116,139,.4)';g.lineWidth=1;g.beginPath();g.moveTo(0,py(0));g.lineTo(w,py(0));g.moveTo(px(0),0);g.lineTo(px(0),h);g.stroke();
  g.strokeStyle=`rgb(${C3.M})`;g.lineWidth=2;g.beginPath();for(let i=0;i<=w;i++){const x=X0+i/w*(X1-X0);i?g.lineTo(i,py(gelu(x))):g.moveTo(i,py(gelu(x)));}g.stroke();
  const xc=clamp(xv,X0,X1);g.fillStyle=fg;g.beginPath();g.arc(px(xc),py(gelu(xc)),4.5,0,7);g.fill();g.font='12px sans-serif';g.fillText('GELU(x)',8,16);}

/* ================= diagram ================= */
const TIPS=[];const tipA=html=>{TIPS.push(html);return `data-t="${TIPS.length-1}"`;};
function hstrip(x,y,w,h,arr,off,len,col,sc,n){n=n||10;const cw=w/n;let s='';for(let k=0;k<n;k++){const v=arr[off+Math.floor((k+.5)*len/n)];s+=`<rect x="${(x+k*cw).toFixed(1)}" y="${y.toFixed(1)}" width="${(cw+.4).toFixed(1)}" height="${h.toFixed(1)}" fill="${col(v/sc)}"/>`;}return s+`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" fill="none" stroke="var(--border)"/>`;}
function vstrip(x,y,w,h,arr,off,len,col,sc,n){n=n||8;const chh=h/n;let s='';for(let k=0;k<n;k++){const v=arr[off+Math.floor((k+.5)*len/n)];s+=`<rect x="${x.toFixed(1)}" y="${(y+k*chh).toFixed(1)}" width="${w.toFixed(1)}" height="${(chh+.4).toFixed(1)}" fill="${col(v/sc)}"/>`;}return s+`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" fill="none" stroke="var(--border)"/>`;}
const T_=(x,y,t,cls='',ex='')=>`<text x="${x.toFixed?x.toFixed(1):x}" y="${y.toFixed?y.toFixed(1):y}" class="${cls}" ${ex}>${esc(t)}</text>`;
const curve=(x1,y1,x2,y2)=>{const m=(x1+x2)/2;return `M${x1.toFixed(1)},${y1.toFixed(1)} C${m.toFixed(1)},${y1.toFixed(1)} ${m.toFixed(1)},${y2.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`;};
let LAYOUT=null;

function render(){
  if(!S.blocks)return;TIPS.length=0;
  const T=S.tokens.length,b=S.block,h=S.head,tr=S.blocks[b],toks=S.tokens.map(t=>t.text),F=S.final;
  const gqa=tr.mode==='gqa',kvDim=tr.kvDim,kvh=gqa?Math.floor(h/GS):h,ko=kvh*DH,qkvOut=D+2*kvDim;
  const rowH=T<=7?40:T<=10?32:27,shh=Math.min(rowH-14,22),top=186;
  const Y=i=>top+i*rowH+rowH/2,bottom=top+T*rowH,gw=T*rowH;
  const EW=44,QW=16,QCW=36,CW=72,WOW=40,MW=30,HW=84,SKW=96,LMW=74,X={};
  X.tok=104;X.emb=112;X.ln1=X.emb+EW+24;X.qkv=X.ln1+36;X.qkvE=X.qkv+3*QW+6;
  X.hp=X.qkvE+74;X.qc=X.hp+22;X.grid=X.qc+QCW+40;X.vc=X.grid+gw+36;X.out=X.vc+EW+32;X.hpE=X.out+EW+22;
  X.cat=X.hpE+40;X.wo=X.cat+CW+22;X.att=X.wo+WOW+22;X.r1=X.att+EW+34;X.ln2=X.r1+28;X.m0=X.ln2+30;X.mh=X.m0+MW+70;X.m1=X.mh+HW+70;X.r2=X.m1+MW+34;X.bo=X.r2+26;
  X.stk=X.bo+EW+46;X.fin=X.stk+SKW+40;X.lm=X.fin+EW+34;X.pr=X.lm+LMW+130;
  const Wd=X.pr+175,busY=j=>bottom+18+j*4,hpTop=80,hpBot=busY(T)+40,NP=14,py=j=>96+j*24;
  const Ht=Math.max(hpBot+42,py(NP)+20);
  const sc={x:2.2*rms(tr.x),q:2*rms(tr.Q),k:2*rms(tr.K),v:2*rms(tr.V),o:2*rms(tr.out),a:2.2*rms(tr.attn),l2:2.2,act:2*rms(tr.act),m:2.2*rms(tr.mlp),y:2.2*rms(tr.y),f:2.2};
  const G=`rgba(${C3.G},`;let s='';
  // block background
  s+=`<rect x="${X.ln1-16}" y="40" width="${X.bo+EW+16-(X.ln1-16)}" height="${Ht-48}" rx="16" fill="${G}.05)" stroke="var(--border)" stroke-dasharray="4 4"/>`;
  s+=T_(X.ln1-4,Ht-14,`Transformer Block ${b+1} of ${NB}  ·  ${gqa?`GQA: ${H} Q heads × ${DH}, ${HKV_GQA} shared KV groups (${GS} Q/group, 67% less KV)`:`normal MHA: ${H} heads × ${DH} (each head has own Q, K, V)`}`,'m');
  // headers (clearly clickable)
  s+=`<g class="click" data-open="emb">${T_(X.emb-60,28,(b===0?'Embedding':'Block '+(b+1)+' input')+' 🔍','hdr')}</g>`;
  s+=`<g class="click" data-open="qkv">${T_(X.ln1,28,(gqa?'Grouped-Query Self Attention':'Multi-head Self Attention')+' 🔍','hdr')}</g>`;
  s+=`<g class="click" data-open="mlp">${T_(X.ln2,28,'MLP 🔍','hdr')}</g>`;
  s+=`<g class="click" data-open="out">${T_(X.pr-110,28,'Probabilities 🔍','hdr')}</g>`;
  // row ribbons
  for(let i=0;i<T;i++)s+=`<path data-row="${i}" d="M${X.emb+EW},${Y(i)} H${X.bo}" stroke="var(--border)" stroke-width="${shh+8}" opacity=".35" fill="none"/>`;
  // residual arcs
  const arcY=58;
  s+=`<g class="click" data-open="res1" ${tipA(`<b>Residual 1</b><br>original_x is carried around the attention and added back:<br>mid_x = original_x + attention_out`)}><path d="M${X.emb+EW/2},${top-4} C${X.emb+EW/2},${arcY} ${X.emb+EW/2+30},${arcY} ${X.emb+EW/2+60},${arcY} H${X.r1-50} C${X.r1},${arcY} ${X.r1},${arcY} ${X.r1},${top-4}" stroke="var(--border)" stroke-width="9" fill="none" opacity=".9"/>${T_((X.emb+X.r1)/2-120,arcY-8,`Residual · original_x (T,${D})`,'m')}</g>`;
  s+=`<g class="click" data-open="res2" ${tipA('<b>Residual 2</b><br>out = mid_x + MLP_out')}><path d="M${X.r1},${top-4} C${X.r1},${arcY} ${X.r1+30},${arcY} ${X.r1+60},${arcY} H${X.r2-50} C${X.r2},${arcY} ${X.r2},${arcY} ${X.r2},${top-4}" stroke="var(--border)" stroke-width="9" fill="none" opacity=".9"/>${T_((X.r1+X.r2)/2-60,arcY-8,`Residual · mid_x (T,${D})`,'m')}</g>`;
  // tokens + embedding
  let g='';
  for(let i=0;i<T;i++){const isNew=i===S.lastGen;g+=`<g data-hl="${i}" ${tipA(`<b>"${esc(toks[i])}"</b> · token id ${S.tokens[i].id} · position ${i}<br>row of X: (1, ${D})`)}>${T_(X.tok,Y(i)+4,toks[i].length>12?toks[i].slice(0,11)+'…':toks[i],'',`text-anchor="end" style="font-size:13px;${isNew?'fill:var(--primary);font-weight:600':''}"`)}${hstrip(X.emb,Y(i)-shh/2,EW,shh,tr.x,i*D,D,DIV,sc.x,10)}</g>`;}
  s+=`<g class="click" data-open="emb">${g}${T_(X.emb+EW/2,bottom+18,`(${T}, ${D})`,'m','text-anchor="middle"')}</g>`;
  // LN1
  s+=`<g class="click" data-open="ln1" ${tipA('<b>LayerNorm 1</b> — each row: (x − μ)/σ')}><rect x="${X.ln1}" y="${top}" width="10" height="${gw}" rx="3" fill="${G}.3)"/>${T_(X.ln1-2,top-8,'LN','m')}</g>`;
  // QKV strips
  g='';for(let i=0;i<T;i++){g+=hstrip(X.qkv,Y(i)-shh/2,QW,shh,tr.Q,i*D,D,HUE(C3.Q),sc.q,4)+hstrip(X.qkv+QW+3,Y(i)-shh/2,QW,shh,tr.K,i*kvDim,kvDim,HUE(C3.K),sc.k,4)+hstrip(X.qkv+2*QW+6,Y(i)-shh/2,QW,shh,tr.V,i*kvDim,kvDim,HUE(C3.V),sc.v,4);}
  s+=`<g class="click" data-open="qkv" ${tipA(`<b>Q · K · V projection</b> (${gqa?'GQA':'MHA'})<br>X (T,${D}) @ W_qkv (${D},${qkvOut}) + b → (T,${qkvOut})<br>Q (T,${D}), K (T,${kvDim}), V (T,${kvDim})`)}>${g}${T_(X.qkv+1,top-8,'Q','',`style="fill:rgb(${C3.Q});font-weight:600"`)}${T_(X.qkv+QW+4,top-8,'K','',`style="fill:rgb(${C3.K});font-weight:600"`)}${T_(X.qkv+2*QW+7,top-8,'V','',`style="fill:rgb(${C3.V});font-weight:600"`)}${T_(X.qkv+(3*QW+6)/2,top-23,`(${T}, ${qkvOut})`,'m','text-anchor="middle"')}</g>`;
  s+=T_(X.qkvE+36,top-8,gqa?`Q: ${H}×${DH}`:`split ${H}×${DH}`,'m','text-anchor="middle"')+T_(X.qkvE+36,top+6,gqa?`KV: ${HKV_GQA}×${DH} grp`:`Q·K·V (${DH})`,'m','text-anchor="middle"');
  // head panel
  const hc=C3.H[h];
  s+=`<rect x="${X.hp+8}" y="${hpTop+8}" width="${X.hpE-X.hp}" height="${hpBot-hpTop}" rx="12" fill="var(--card)" stroke="var(--border)"/>`;
  s+=`<rect x="${X.hp}" y="${hpTop}" width="${X.hpE-X.hp}" height="${hpBot-hpTop}" rx="12" fill="var(--card)" stroke="rgb(${hc})" stroke-width="1.5"/>`;
  s+=T_(X.hp+12,hpTop+20,gqa?`Head ${h+1}/${H} · Q ${h*DH}…${h*DH+DH-1} · KV grp ${kvh+1}/${HKV_GQA} (${ko}…${ko+DH-1})`:`Head ${h+1}/${H} · cols ${h*DH}…${h*DH+DH-1} (${DH})`,'',`style="font-weight:600;fill:rgb(${hc})"`);
  // flows into head (drawn first)
  let fl='';
  for(let i=0;i<T;i++){fl+=`<path data-row="${i}" d="M${X.qkv+QW/2},${Y(i)} H${X.qc}" stroke="rgba(${C3.Q},.45)" stroke-width="1.5" fill="none"/>`;}
  const kw=Math.min(rowH-12,16);
  for(let j=0;j<T;j++){const gx=X.grid+j*rowH+rowH/2;fl+=`<path data-row="${j}" d="M${X.qkv+QW*1.5+3},${Y(j)-shh/2} C${X.qkv+QW*1.5+3},${top-30} ${gx},${top-110} ${gx},${top-58}" stroke="rgba(${C3.K},.4)" stroke-width="1.4" fill="none"/>`;}
  for(let j=0;j<T;j++){const x0=X.qkvE,xa=X.qkv+2.5*QW+6;fl+=`<path data-row="${j}" d="M${xa},${Y(j)+shh/2} C${xa},${busY(j)} ${xa+20},${busY(j)} ${xa+40},${busY(j)} H${X.vc-40} C${X.vc-12},${busY(j)} ${X.vc-12},${Y(j)} ${X.vc},${Y(j)}" stroke="rgba(${C3.V},.4)" stroke-width="1.4" fill="none"/>`;}
  s+=fl;
  // Q column
  g='';for(let i=0;i<T;i++)g+=`<g data-row="${i}">${hstrip(X.qc,Y(i)-shh/2,QCW,shh,tr.Q,i*D+h*DH,DH,HUE(C3.Q),sc.q,6)}<path d="M${X.qc+QCW},${Y(i)} H${X.grid}" stroke="rgba(${C3.Q},.35)" stroke-width="1.2"/></g>`;
  s+=`<g class="click" data-open="attn" data-step="0" ${tipA(`<b>Query of head ${h+1}</b><br>Q_h = Q[:, ${h*DH}:${h*DH+DH}] → (T, ${DH})`)}>${g}${T_(X.qc,top-8,'Query','',`style="fill:rgb(${C3.Q})"`)}${T_(X.qc,top-22,`(${T},${DH})`,'m')}</g>`;
  // K strips at top
  g='';for(let j=0;j<T;j++){const gx=X.grid+j*rowH+rowH/2;g+=`<g data-row="${j}">${vstrip(gx-kw/2,top-58,kw,40,tr.K,j*kvDim+ko,DH,HUE(C3.K),sc.k,6)}<path d="M${gx},${top-18} V${top}" stroke="rgba(${C3.K},.35)"/></g>`;}
  s+=`<g class="click" data-open="attn" data-step="0" ${tipA(`<b>Key of head ${h+1}</b>${gqa?` (shared KV grp ${kvh+1})`:''}<br>K_h = K[:, ${ko}:${ko+DH}] → (T, ${DH}), used as K_hᵀ (${DH}, T)`)}>${g}${T_(X.grid+gw/2,top-64,`Keyᵀ (${DH}, ${T})`,'','text-anchor="middle" style="fill:rgb('+C3.K+')"')}</g>`;
  // attention grid
  g=`<rect x="${X.grid}" y="${top}" width="${gw}" height="${gw}" fill="${G}.05)" stroke="var(--border)"/>`;
  const Aw=tr.A[h],Sc=tr.scores[h];
  for(let i=0;i<T;i++)for(let j=0;j<T;j++){const cx=X.grid+j*rowH+rowH/2,cy=Y(i);
    if(j>i){g+=`<circle data-row="${i}" cx="${cx}" cy="${cy}" r="1.6" fill="${G}.45)" ${tipA(`"${esc(toks[i])}" → "${esc(toks[j])}"<br>masked (future) → −∞ → weight 0`)}/>`;continue;}
    const w=Aw[i*T+j],r=Math.max(1.8,rowH*.44*Math.sqrt(w));
    g+=`<circle data-row="${i}" cx="${cx}" cy="${cy}" r="${r.toFixed(1)}" fill="rgba(${hc},${(.3+.7*w).toFixed(2)})" ${tipA(`Query <b>"${esc(toks[i])}"</b> → Key <b>"${esc(toks[j])}"</b><br>q·k = ${f(Sc[i*T+j])}<br>÷ √${DH} = ${f(Sc[i*T+j]/SQ)}<br>softmax weight = <b>${f(w)}</b>`)}/>`;}
  s+=`<g class="click" data-open="attn" data-step="3">${g}</g>`;
  // × V = Out
  s+=T_(X.grid+gw+12,Y((T-1)/2)+5,'×','m','style="font-size:16px"');
  g='';for(let i=0;i<T;i++)g+=`<g data-row="${i}">${hstrip(X.vc,Y(i)-shh/2,EW,shh,tr.V,i*kvDim+ko,DH,HUE(C3.V),sc.v,8)}</g>`;
  s+=`<g class="click" data-open="attn" data-step="4" ${tipA(`<b>Value of head ${h+1}</b>${gqa?` (shared KV grp ${kvh+1})`:''}<br>V_h = V[:, ${ko}:${ko+DH}] → (T, ${DH})`)}>${g}${T_(X.vc,top-8,'Value','',`style="fill:rgb(${C3.V})"`)}${T_(X.vc,top-22,`(${T},${DH})`,'m')}</g>`;
  s+=T_(X.vc+EW+10,Y((T-1)/2)+5,'=','m','style="font-size:16px"');
  g='';for(let i=0;i<T;i++)g+=`<g data-row="${i}">${hstrip(X.out,Y(i)-shh/2,EW,shh,tr.out,i*D+h*DH,DH,HUE(hc),sc.o,8)}</g>`;
  s+=`<g class="click" data-open="attn" data-step="4" ${tipA(`<b>out_${h+1}</b> = A (T,T) @ V_h (T,${DH}) → (T, ${DH})`)}>${g}${T_(X.out,top-8,'Out','',`style="fill:rgb(${hc})"`)}${T_(X.out,bottom+18,`(${T}, ${DH})`,'m')}</g>`;
  s+=T_(X.grid,busY(T)+16,`A (${T}×${T}) softmax · dot = weight`,'m');
  // head pager
  const pgx=X.hpE-12,pgy=hpBot-14;
  s+=T_(pgx-58,pgy+4,`Head ${h+1} of ${H}`,'m','text-anchor="end"');
  s+=`<g class="click" data-act="hp"><rect x="${pgx-52}" y="${pgy-10}" width="22" height="20" rx="5" fill="var(--card)" stroke="var(--border)"/>${T_(pgx-45,pgy+4,'‹')}</g>`;
  s+=`<g class="click" data-act="hn"><rect x="${pgx-26}" y="${pgy-10}" width="22" height="20" rx="5" fill="var(--card)" stroke="var(--border)"/>${T_(pgx-19,pgy+4,'›')}</g>`;
  // concat
  const cwH=CW/H;
  g='';for(let i=0;i<T;i++){let hs='';for(let hh=0;hh<H;hh++)hs+=hstrip(X.cat+hh*cwH,Y(i)-shh/2,cwH,shh,tr.out,i*D+hh*DH,DH,HUE(C3.H[hh]),sc.o,2);g+=`<g data-row="${i}">${hs}</g>`;}
  s+=`<g class="click" data-open="concat" data-step="0" ${tipA(`<b>Concat</b> (not +)<br>[out_1 | … | out_${H}] → (T, ${H}×${DH}) = (T, ${D})`)}>${g}${T_(X.cat,top-8,'Concat','m')}${T_(X.cat+CW/2,bottom+18,`(${T}, ${D})`,'m','text-anchor="middle"')}</g>`;
  s+=`<g class="click" data-open="concat" data-step="1" ${tipA(`<b>W_O</b> (${D}, ${D})<br>concat (T,${D}) @ W_O + b_O → attention_out (T,${D})<br>this mixes the ${H} heads`)}><rect x="${X.wo}" y="${top}" width="${WOW}" height="${gw}" rx="6" fill="${G}.14)" stroke="var(--border)"/>${T_(X.wo+WOW/2,top+gw/2+4,'W_O','','text-anchor="middle" style="font-weight:600"')}${T_(X.wo-2,top-8,'@','m')}</g>`;
  g='';for(let i=0;i<T;i++)g+=`<g data-row="${i}">${hstrip(X.att,Y(i)-shh/2,EW,shh,tr.attn,i*D,D,DIV,sc.a,8)}</g>`;
  s+=`<g class="click" data-open="concat" data-step="1" ${tipA(`<b>attention_out</b> (T, ${D})`)}>${g}${T_(X.att,top-8,'attn out','m')}${T_(X.att+EW/2,bottom+18,`(${T}, ${D})`,'m','text-anchor="middle"')}</g>`;
  // plus 1
  g=`<path d="M${X.r1},${top-4} V${bottom-rowH/2}" stroke="var(--border)" stroke-width="3"/>`;
  for(let i=0;i<T;i++)g+=`<g data-row="${i}"><circle cx="${X.r1}" cy="${Y(i)}" r="9" fill="var(--card)" stroke="var(--foreground)"/>${T_(X.r1,Y(i)+4,'+','','text-anchor="middle"')}</g>`;
  s+=`<g class="click" data-open="res1" ${tipA('<b>mid_x</b> = original_x + attention_out')}>${g}</g>`;
  // LN2 + MLP
  s+=`<g class="click" data-open="mlp" data-step="0" ${tipA('<b>LayerNorm 2</b>')}><rect x="${X.ln2}" y="${top}" width="10" height="${gw}" rx="3" fill="${G}.3)"/>${T_(X.ln2-2,top-8,'LN','m')}</g>`;
  g=`<path d="M${X.m0+MW},${top} L${X.mh},${top-34} L${X.mh+HW},${top-34} L${X.m1},${top} L${X.m1},${bottom} L${X.mh+HW},${bottom+34} L${X.mh},${bottom+34} L${X.m0+MW},${bottom} Z" fill="rgba(${C3.M},.07)" stroke="rgba(${C3.M},.3)"/>`;
  for(let i=0;i<T;i++)g+=`<g data-row="${i}">${hstrip(X.m0,Y(i)-shh/2,MW,shh,tr.L2.y,i*D,D,DIV,sc.l2,5)}${hstrip(X.mh,Y(i)-shh/2-2,HW,shh+4,tr.act,i*DFF,DFF,HUE(C3.M),sc.act,14)}${hstrip(X.m1,Y(i)-shh/2,MW,shh,tr.mlp,i*D,D,DIV,sc.m,5)}</g>`;
  g+=T_(X.m0+MW/2,bottom+18,`${D}`,'m','text-anchor="middle"')+T_(X.mh+HW/2,bottom+52,`${DFF} · GELU`,'m','text-anchor="middle"')+T_(X.m1+MW/2,bottom+18,`${D}`,'m','text-anchor="middle"');
  g+=T_(X.m0+MW+24,top+gw/2+4,'@W1','m')+T_(X.mh+HW+12,top+gw/2+4,'@W2','m');
  s+=`<g class="click" data-open="mlp" data-step="1" ${tipA(`<b>MLP</b><br>(T,${D}) @ W1 (${D},${DFF}) → GELU → @ W2 (${DFF},${D}) → (T,${D})`)}>${g}</g>`;
  // plus 2
  g=`<path d="M${X.r2},${top-4} V${bottom-rowH/2}" stroke="var(--border)" stroke-width="3"/>`;
  for(let i=0;i<T;i++)g+=`<g data-row="${i}"><circle cx="${X.r2}" cy="${Y(i)}" r="9" fill="var(--card)" stroke="var(--foreground)"/>${T_(X.r2,Y(i)+4,'+','','text-anchor="middle"')}</g>`;
  s+=`<g class="click" data-open="res2" ${tipA('<b>block out</b> = mid_x + MLP_out')}>${g}</g>`;
  g='';for(let i=0;i<T;i++)g+=`<g data-row="${i}">${hstrip(X.bo,Y(i)-shh/2,EW,shh,tr.y,i*D,D,DIV,sc.y,8)}</g>`;
  s+=`<g class="click" data-open="res2" ${tipA(`<b>Block ${b+1} output</b> (T, ${D})${b<NB-1?' → input of block '+(b+2):' → final LayerNorm'}`)}>${g}${T_(X.bo,top-8,'out','m')}${T_(X.bo+EW/2,bottom+18,`(${T}, ${D})`,'m','text-anchor="middle"')}</g>`;
  // stack of more blocks
  const yC=Y((T-1)/2),stH=Math.max(120,gw*.75);
  g='';for(let i=0;i<T;i++)g+=`<path data-row="${i}" d="${curve(X.bo+EW,Y(i),X.stk,yC)}" stroke="var(--border)" stroke-width="2" fill="none"/>`;
  s+=g;
  const more=NB-1-b;
  g='';for(let k=Math.min(3,Math.max(more,1))-1;k>=0;k--)g+=`<rect x="${X.stk+k*7}" y="${yC-stH/2+k*7}" width="${SKW-14}" height="${stH}" rx="10" fill="var(--card)" stroke="var(--border)"/>`;
  const lines=more>0?[`${more} more`,'identical','blocks','(click →)']:['last block','→ final LN'];
  lines.forEach((t,k)=>g+=T_(X.stk+(SKW-14)/2,yC-(lines.length-1)*9+k*18+4,t,k===0?'':'m','text-anchor="middle"'+(k===0?' style="font-weight:600"':'')));
  s+=`<g class="click" data-act="${more>0?'next':'none'}" ${tipA(more>0?`Blocks ${b+2}…${NB}: same shapes, different weights.<br>Click to go to block ${b+2}.`:'This is the last block.')}>${g}</g>`;
  // final
  const yF=yC;
  s+=`<path d="M${X.stk+SKW},${yF} H${X.fin}" stroke="var(--border)" stroke-width="2"/>`;
  s+=`<g class="click" data-open="out" data-step="0" ${tipA(`<b>Final LayerNorm, last token only</b><br>"${esc(toks[T-1])}" → (1, ${D})`)}>${hstrip(X.fin,yF-shh/2,EW,shh,F.LF.y,0,D,DIV,sc.f,8)}${T_(X.fin+EW/2,yF-shh/2-22,'last token','m','text-anchor="middle"')}${T_(X.fin+EW/2,yF-shh/2-8,`(1, ${D})`,'m','text-anchor="middle"')}${T_(X.fin+EW/2,yF+shh/2+16,'"'+(toks[T-1].length>10?toks[T-1].slice(0,9)+'…':toks[T-1])+'"','m','text-anchor="middle"')}</g>`;
  s+=`<path d="M${X.fin+EW},${yF} H${X.lm}" stroke="var(--border)" stroke-width="2"/>`;
  s+=`<g class="click" data-open="out" data-step="1" ${tipA(`<b>LM head</b><br>(1,${D}) @ W_U (${D}, 50257) → logits`)}><rect x="${X.lm}" y="${yF-34}" width="${LMW}" height="68" rx="10" fill="${G}.14)" stroke="var(--border)"/>${T_(X.lm+LMW/2,yF-6,'LM head','','text-anchor="middle" style="font-weight:600"')}${T_(X.lm+LMW/2,yF+11,'@ W_U','m','text-anchor="middle"')}${T_(X.lm+LMW/2,yF+26,`(${D}, 50k)`,'m','text-anchor="middle"')}</g>`;
  // probabilities
  g='';const ord=F.order.slice(0,NP),mlab=S.sampMode==='k'?'top-k':'top-p';
  ord.forEach((ci,j)=>{const p=F.probs[ci],y=py(j),kept=F.keep.has(ci);g+=`<path d="${curve(X.lm+LMW,yF,X.pr-112,y-4)}" stroke="var(--border)" fill="none" opacity="${kept?.9:.35}"/>`;
    g+=`<g ${tipA(`<b>"${esc(CANDS[ci].w)}"</b> · id ${CANDS[ci].id}<br>logit ${f(F.logits[ci])} · ÷T = ${f(F.z[ci])}<br>${kept?'in '+mlab:'outside '+mlab+' → 0'} · p = ${(p*100).toFixed(2)}%`)} opacity="${kept?1:.4}">${T_(X.pr,y,CANDS[ci].w,'',`text-anchor="end"${j===0?' style="font-weight:600;fill:var(--primary)"':''}`)}<rect x="${X.pr+8}" y="${y-9}" width="${Math.max(2,p*120).toFixed(1)}" height="10" rx="2" fill="${j===0?'var(--primary)':G+'.55)'}"/>${T_(X.pr+14+Math.max(2,p*120),y,(p*100).toFixed(2)+'%','m')}</g>`;});
  s+=`<g class="click" data-open="out" data-step="2">${g}</g>`;
  const svg=$('#stage');svg.setAttribute('viewBox',`0 0 ${Wd} ${Ht}`);svg.innerHTML=`<style id="hlst"></style>`+s;LAYOUT={Wd,Ht,stages:{emb:0,ln1:X.ln1-30,qkv:X.qkv-30,attn:X.hp-20,concat:X.cat-30,res1:X.r1-50,mlp:X.ln2-20,res2:X.r2-50,out:X.fin-30}};
  if(!S.zoomSet){S.zoom=clamp(($('#wrap').clientWidth-16)/Wd,.55,1);S.zoomSet=true;}
  applyZoom();
  $('#bn').textContent=b+1;$('#bp').disabled=b===0;$('#bx').disabled=b===NB-1;$('#gen').disabled=T>=MAXT;
}
function applyZoom(){if(!LAYOUT)return;const svg=$('#stage');svg.setAttribute('width',Math.round(LAYOUT.Wd*S.zoom));svg.setAttribute('height',Math.round(LAYOUT.Ht*S.zoom));}

/* diagram interactions */
(function(){const svg=$('#stage'),tip=$('#tip');
  svg.addEventListener('mousemove',e=>{const t=e.target.closest('[data-t]');if(t){tip.innerHTML=TIPS[+t.dataset.t]||'';tip.style.display='block';const x=Math.min(e.clientX+14,innerWidth-370);tip.style.left=x+'px';tip.style.top=Math.min(e.clientY+14,innerHeight-120)+'px';}else tip.style.display='none';
    const r=e.target.closest('[data-hl]'),st=$('#hlst');if(st)st.textContent=r?`#stage [data-row]:not([data-row="${r.dataset.hl}"]){opacity:.15}`:'';});
  svg.addEventListener('mouseleave',()=>{tip.style.display='none';const st=$('#hlst');if(st)st.textContent='';});
  svg.addEventListener('click',e=>{const a=e.target.closest('[data-act]');if(a){act(a.dataset.act);return;}const o=e.target.closest('[data-open]');if(o){tip.style.display='none';openModal(o.dataset.open,+(o.dataset.step||0));}});
})();
function act(a){if(a==='hp'||a==='hn'){S.head=(S.head+(a==='hn'?1:H-1))%H;render();if(S.modal)renderModal();}
  else if(a==='next'&&S.block<NB-1){S.block++;render();}}

/* ================= modals ================= */
function openModal(kind,step){S.modal={kind,step:step||0};renderModal();}
function closeModal(){S.modal=null;$('#modalRoot').innerHTML='';}
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeModal();});
function headToggle(){const d=el('div','flex items-center gap-1');d.append(el('span','text-xs muted me-1','head'));for(let k=0;k<H;k++){const b=el('button','tab'+(S.head===k?' on':''),`Head ${k+1}`);b.onclick=()=>{S.head=k;render();renderModal();};d.append(b);}return d;}
function renderModal(){
  const m=S.modal;if(!m||!S.blocks)return;const def=MODALS[m.kind];const root=$('#modalRoot');
  const prevScroll=root.querySelector('.modal')?.scrollTop||0;root.innerHTML='';
  const bg=el('div','modal-bg');bg.addEventListener('mousedown',e=>{if(e.target===bg)closeModal();});
  const card=el('div','modal'),hd=el('div','mhead');
  hd.append(el('div','font-semibold text-base',esc(def.title())));if(def.shape)hd.append(el('span','pill',esc(def.shape())));
  if(def.head)hd.append(headToggle());
  if(!def.noBlock)hd.append(el('span','pill',`block ${S.block+1}/${NB}`));
  const sp=el('div','ml-auto');hd.append(sp);const x=el('button','btn','✕');x.onclick=closeModal;hd.append(x);
  card.append(hd);
  if(def.steps){const tb=el('div','flex gap-2 px-4 pt-3 overflow-x-auto whitespace-nowrap');def.steps.forEach((t,i)=>{const b=el('button','tab'+(m.step===i?' on':''),esc(t));b.onclick=()=>{m.step=i;renderModal();};tb.append(b);});card.append(tb);}
  const body=el('div','p-4 space-y-3');def.render(body,m.step||0);card.append(body);bg.append(card);root.append(bg);card.scrollTop=prevScroll;
}
const tl=()=>S.tokens.map(t=>t.text);
const TR=()=>S.blocks[S.block];
function lnView(body,src,L,name,srcName){
  const T=S.tokens.length,cIdx=samp(D,64);
  body.append(expl('ln'));
  body.append(Elem({R:T,N:D,cIdx,labels:tl(),mats:[{title:srcName,shape:sh(T,D),get:(r,j)=>src[r*D+j],color:DIV},{title:name,shape:sh(T,D),get:(r,j)=>L.y[r*D+j],color:DIV}],ops:['→'],
    line:(r,j)=>`token <b>"${esc(tl()[r])}"</b>: μ = ${f(L.mean[r],4)}, σ = ${f(L.std[r],4)}<br>${name}[${r},${j}] = (x − μ) / σ = (${f(src[r*D+j])} − ${fp(L.mean[r])}) / ${f(L.std[r])} = <b>${f(L.y[r*D+j])}</b>`}));
  body.append(code(`mean = x.mean(-1, keepdims=True)                # (${T}, 1)  one μ per token
var  = x.var(-1, keepdims=True)                 # (${T}, 1)
x_hat = (x - mean) / np.sqrt(var + 1e-5)        # (${T}, ${D})
x_hat = x_hat * gamma + beta                    # gamma, beta: (${D},)  (at init: 1, 0)`));
}
function elemRes(body,a,bb,c,na,nb,nc,key){
  const T=S.tokens.length;body.append(expl(key));
  body.append(Elem({R:T,N:D,cIdx:samp(D,64),labels:tl(),mats:[{title:na,shape:sh(T,D),get:(r,j)=>a[r*D+j],color:DIV},{title:nb,shape:sh(T,D),get:(r,j)=>bb[r*D+j],color:DIV},{title:nc,shape:sh(T,D),get:(r,j)=>c[r*D+j],color:DIV}],ops:['+','='],
    line:(r,j)=>`${nc}[${r},${j}] = ${na}[${r},${j}] + ${nb}[${r},${j}] = ${f(a[r*D+j])} + ${fp(bb[r*D+j])} = <b>${f(c[r*D+j])}</b>`}));
}
const MODALS={
 emb:{title:()=>S.block===0?'Embedding':`Block ${S.block+1} input`,shape:()=>sh(S.tokens.length,D),render(body){
   const T=S.tokens.length;
   if(S.block===0){
     body.append(expl('emb'));
     const chips=el('div','flex flex-wrap gap-2');S.tokens.forEach((t,i)=>chips.append(el('span','chip',`<b>${esc(t.text)}</b><span class="muted">→ id ${t.id} · pos ${i}</span>`)));body.append(chips);
     body.append(Elem({R:T,N:D,cIdx:samp(D,64),labels:tl(),mats:[{title:'E[ids]  token rows',shape:`${sh(T,D)} ⊂ E (50257, ${D})`,get:(r,j)=>wv(SE,S.tokens[r].id*D+j,STD.E),color:DIV},{title:'P[pos]  position rows',shape:`${sh(T,D)} ⊂ P (1024, ${D})`,get:(r,j)=>wv(SP,r*D+j,STD.P),color:DIV},{title:'X',shape:sh(T,D),get:(r,j)=>S.emb.x[r*D+j],color:DIV}],ops:['+','='],
       line:(r,j)=>`X[${r},${j}] = E[${S.tokens[r].id},${j}] + P[${r},${j}] = ${f(wv(SE,S.tokens[r].id*D+j,STD.E))} + ${fp(wv(SP,r*D+j,STD.P))} = <b>${f(S.emb.x[r*D+j])}</b>`}));
     body.append(code(`ids = np.array([${S.tokens.map(t=>t.id).join(', ')}])   # (${T},)
X = E[ids] + P[np.arange(${T})]     # E: (50257, ${D}), P: (1024, ${D})  →  X: (${T}, ${D})`));
   }else{
     body.append(expl('embB'));const tr=TR();
     body.append(Heat({R:T,C:64,get:(r,c)=>tr.x[r*D+samp(D,64)[c]],cw:6,ch:16,color:DIV,labels:tl(),title:`output of block ${S.block}`,shape:sh(T,D)}).wrap);
     const bt=el('button','btn',`‹ go to block ${S.block}`);bt.onclick=()=>{S.block--;render();renderModal();};body.append(bt);
     body.append(code(`x = block_${S.block}(x)      # (${T}, ${D}) → (${T}, ${D})`));
   }}},
 ln1:{title:()=>'LayerNorm 1',shape:()=>sh(S.tokens.length,D),render(body){const tr=TR();lnView(body,tr.x,tr.L1,'x_hat','x (original_x)');}},
 qkv:{title:()=>'Query · Key · Value',shape:()=>{const tr=TR();return `X ${sh(S.tokens.length,D)} @ W ${sh(D,D+2*tr.kvDim)}`;},steps:['Fused W_qkv','W_Q only','W_K only','W_V only','Split into heads','LayerNorm before'],render(body,st){
   const tr=TR(),T=S.tokens.length,s=tr.s,gqa=tr.mode==='gqa',kvDim=tr.kvDim,qkvOut=D+2*kvDim;
   const parts=[[s.q,tr.Q,tr.bq,C3.Q,'Q',D],[s.k,tr.K,tr.bk,C3.K,'K',kvDim],[s.v,tr.V,tr.bv,C3.V,'V',kvDim]];
   if(st===0){body.append(expl(gqa?'qkv_gqa':'qkv'));
     const kvS=gqa?24:32,nIdx=[...samp(D,32),...samp(kvDim,kvS,D),...samp(kvDim,kvS,D+kvDim)];
     const pc=j=>j<D?[parts[0],j]:j<D+kvDim?[parts[1],j-D]:[parts[2],j-D-kvDim];
     body.append(MatMul({K:D,N:qkvOut,kIdx:samp(D,48),nIdx,
       A:{R:T,get:(r,k)=>tr.L1.y[r*D+k],labels:tl(),title:'Embeddings (after LN)',shape:sh(T,D),sym:'X'},
       B:{get:(k,j)=>{const[p,jj]=pc(j);return pw(p[0],k*p[5]+jj,STD.qkv);},title:'Q·K·V Weights',shape:sh(D,qkvOut),sym:'W_qkv',color:(n,r,c)=>HUE(pc(nIdx[c])[0][3])(n)},
       bias:{get:j=>{const[p,jj]=pc(j);return p[2][jj];},title:'Q·K·V Bias',shape:`(${qkvOut})`,color:(n,r,c)=>HUE(pc(nIdx[c])[0][3])(n)},
       C:{get:(r,j)=>{const[p,jj]=pc(j);return p[1][r*p[5]+jj];},title:'Q·K·V',shape:sh(T,qkvOut),sym:'QKV',color:(n,r,c)=>HUE(pc(nIdx[c])[0][3])(n)},
       colName:j=>{const[p,jj]=pc(j);return `#${j} (${p[4]} column ${jj})`;}}));
     const gr=el('div','flex flex-wrap items-center gap-2');gr.append(expl('gpu'));const gb=el('button','btn','⚡ Open GPU · GEMM simulator ↗');gb.onclick=()=>openModal('gpu',0);gr.append(gb);body.append(gr);
     body.append(code(gqa?`original_x = x                                      # saved for the residual
h = layernorm(x)                                    # (${T}, ${D})
qkv = h @ W_qkv + b_qkv                             # (${T}, ${D}) @ (${D}, ${qkvOut}) → (${T}, ${qkvOut})
q, k, v = qkv[:, :${D}], qkv[:, ${D}:${D+kvDim}], qkv[:, ${D+kvDim}:]   # Q: (${T}, ${D}) · K, V: (${T}, ${kvDim}) (${HKV_GQA} KV groups!)`:`original_x = x                           # saved for the residual
h = layernorm(x)                         # (${T}, ${D})
qkv = h @ W_qkv + b_qkv                  # (${T}, ${D}) @ (${D}, ${qkvOut}) → (${T}, ${qkvOut})
q, k, v = np.split(qkv, 3, axis=-1)      # each (${T}, ${D})`));
   }else if(st<=3){const [sd,M,bias,col,nm,dim]=parts[st-1];body.append(expl(gqa?'qkvW_gqa':'qkvW'));
     body.append(MatMul({K:D,N:dim,kIdx:samp(D,48),nIdx:samp(dim,64),A:{R:T,get:(r,k)=>tr.L1.y[r*D+k],labels:tl(),title:'X (after LN)',shape:sh(T,D),sym:'X'},
       B:{get:(k,j)=>pw(sd,k*dim+j,STD.qkv),title:'W_'+nm,shape:sh(D,dim),sym:'W_'+nm,color:HUE(col)},bias:{get:j=>bias[j],title:'b_'+nm,shape:`(${dim})`,color:HUE(col)},
       C:{get:(r,j)=>M[r*dim+j],title:nm,shape:sh(T,dim),sym:nm,color:HUE(col)}}));
     body.append(code(`${nm.toLowerCase()} = h @ W_${nm} + b_${nm}     # (${T}, ${D}) @ (${D}, ${dim}) → (${T}, ${dim})`));
   }else if(st===4){body.append(expl(gqa?'split_gqa':'split'));
     const grid=el('div','flex flex-wrap gap-6');
     parts.forEach(([sd,M,bias,col,nm,dim])=>{const g=el('div','flex flex-col gap-2');g.append(el('div','text-sm font-semibold',`${nm} ${sh(T,dim)}`));const r=el('div','flex flex-wrap gap-2 items-start');
       if(gqa&&nm!=='Q'){
         for(let kv=0;kv<HKV_GQA;kv++){
           const qFrom=kv*GS+1,qTo=qFrom+GS-1;
           const hm=Heat({R:T,C:16,get:(rr,c)=>M[rr*dim+kv*DH+samp(DH,16)[c]],cw:4,ch:14,color:HUE(col),labels:kv===0?tl():null,title:`KV grp ${kv+1} → H${qFrom}–${qTo}`,shape:sh(T,DH)});
           hm.wrap.style.outline=`2px dashed rgb(${col})`;hm.wrap.style.borderRadius='6px';hm.wrap.style.padding='4px';r.append(hm.wrap);
         }
       }else{
         for(let hh=0;hh<H;hh++){const hm=Heat({R:T,C:16,get:(rr,c)=>M[rr*dim+samp(DH,16,hh*DH)[c]],cw:3,ch:14,color:HUE(col),labels:hh===0?tl():null,title:`H${hh+1}: ${nm}[:,${hh*DH}:${hh*DH+DH}]`,shape:sh(T,DH)});hm.wrap.style.outline=`2px solid rgb(${C3.H[hh]})`;hm.wrap.style.borderRadius='6px';hm.wrap.style.padding='4px';r.append(hm.wrap);}
       }
       g.append(r);grid.append(g);});
     body.append(grid);
     body.append(code(gqa?`Q_heads = q.reshape(${T}, ${H}, ${DH})          # ${H} Query heads: (${T}, ${DH}) each
KV_grps = k.reshape(${T}, ${HKV_GQA}, ${DH})    # ${HKV_GQA} Key/Value groups (${GS} Q heads share each KV!):
# Group 1 (Heads 1, 2, 3) → k[:, 0:${DH}],   v[:, 0:${DH}]
# Group 2 (Heads 4, 5, 6) → k[:, ${DH}:${2*DH}], v[:, ${DH}:${2*DH}]`:`Q_heads = q.reshape(${T}, ${H}, ${DH})   # ${H} Query heads: (${T}, ${DH}) each
K_heads = k.reshape(${T}, ${H}, ${DH})   # ${H} Key heads   (every head has its own K)
V_heads = v.reshape(${T}, ${H}, ${DH})   # ${H} Value heads (every head has its own V)`));
   }else lnView(body,tr.x,tr.L1,'x_hat','x (original_x)');
 }},
 attn:{title:()=>`Attention · head ${S.head+1}`,shape:()=>{const tr=TR(),gqa=tr.mode==='gqa',kvh=gqa?Math.floor(S.head/GS):S.head,ko=kvh*DH;return gqa?`Q cols ${S.head*DH}…${S.head*DH+DH-1} · KV grp ${kvh+1} (${ko}…${ko+DH-1})`:`columns ${S.head*DH}…${S.head*DH+DH-1}`;},head:true,steps:['① Q_h · K_hᵀ',`② ÷ √${DH}`,'③ causal mask','④ softmax','⑤ A · V_h'],render(body,st){
   const tr=TR(),T=S.tokens.length,h=S.head,o=h*DH,gqa=tr.mode==='gqa',kvDim=tr.kvDim,kvh=gqa?Math.floor(h/GS):h,ko=kvh*DH,Sc=tr.scores[h],Aw=tr.A[h],L=tl(),hc=C3.H[h];
   const cl=L.map(t=>t.length>8?t.slice(0,7)+'…':t);
   if(st===0){
     const sw=el('div','flex flex-wrap items-center gap-2');
     const b2=el('button','tab'+(!S.attn4d?' on':''),'2D per-head: Q_h @ K_h.T');b2.onclick=()=>{S.attn4d=false;renderModal();};
     const b4=el('button','tab'+(S.attn4d?' on':''),'4D batched: Q @ K.mT');b4.onclick=()=>{S.attn4d=true;renderModal();};
     sw.append(b2,b4);body.append(sw);
     if(!S.attn4d){
       body.append(expl('a0'));
       body.append(MatMul({K:DH,N:T,kIdx:samp(DH,48),nIdx:[...Array(T).keys()],A:{R:T,get:(r,k)=>tr.Q[r*D+o+k],labels:L,title:`Q_${h+1}`,shape:sh(T,DH),sym:`Q_${h+1}`,color:HUE(C3.Q)},
         B:{get:(k,j)=>tr.K[j*kvDim+ko+k],title:gqa?`K_grp${kvh+1}ᵀ`:`K_${h+1}ᵀ`,shape:sh(DH,T),sym:gqa?`K_grp${kvh+1}ᵀ`:`K_${h+1}ᵀ`,color:HUE(C3.K)},C:{get:(r,j)=>Sc[r*T+j],title:'S = scores',shape:sh(T,T),sym:'S'},colName:j=>`"${L[j]}"`}));
       body.append(code(gqa?`qh = q[:, ${o}:${o+DH}]                      # head ${h+1} Query (${T}, ${DH})
kh = k[:, ${ko}:${ko+DH}]                      # shared KV group ${kvh+1} Key (${T}, ${DH})
scores = qh @ kh.T                      # (${T}, ${DH}) @ (${DH}, ${T}) → (${T}, ${T})`:`qh, kh = q[:, ${o}:${o+DH}], k[:, ${o}:${o+DH}]   # (${T}, ${DH}) each
scores = qh @ kh.T                    # (${T}, ${DH}) @ (${DH}, ${T}) → (${T}, ${T})`));
     }else{
       body.append(expl(gqa?'a0_4d_gqa':'a0_4d'));
       const row=el('div','flex flex-wrap items-center gap-3');
       row.append(el('span','chip',`<b>Q</b> <span class="font-mono">(1, ${H}, ${T}, ${DH})</span>`),op('@'),el('span','chip',`<b>${gqa?`repeat(K,${GS}).mT`:'K.mT'}</b> <span class="font-mono">(1, ${H}, ${DH}, ${T})</span>`),op('='),el('span','chip',`<b>S</b> <span class="font-mono">(1, ${H}, ${T}, ${T})</span>`));
       body.append(row);
       const pair=el('div','flex flex-wrap gap-5');
       for(let hh=0;hh<H;hh++){
         const mx=Math.max(...Array.from(tr.scores[hh],Math.abs))||1;
         const box=el('div','space-y-1');
         const kTag=gqa?` · KV grp ${Math.floor(hh/GS)+1}`:'';
         box.append(el('div','text-xs font-semibold',`S[0, ${hh}] — Head ${hh+1}${kTag} (${T}×${T})`),MatTable({R:T,C:T,get:(a,b)=>tr.scores[hh][a*T+b],fmt:v=>f(v,2),color:v=>DIV(v/mx),rl:L,cl}));
         pair.append(box);
       }
       body.append(pair);
       body.append(code(gqa?`Q4 = Q.reshape(1, ${T}, ${H}, ${DH}).transpose(0, 2, 1, 3)   # (1, ${H}, ${T}, ${DH})
K4 = K.reshape(1, ${T}, ${HKV_GQA}, ${DH}).transpose(0, 2, 1, 3)   # (1, ${HKV_GQA}, ${T}, ${DH}) ← ${HKV_GQA} KV groups
K4 = np.repeat(K4, ${GS}, axis=1)                            # (1, ${H}, ${T}, ${DH})
scores = Q4 @ K4.mT                                      # (1, ${H}, ${T}, ${T})`:`# Reshape & transpose from (${T}, ${D}) → (B=1, H=${H}, ${T}, ${DH}):
Q4 = Q.reshape(1, ${T}, ${H}, ${DH}).transpose(0, 2, 1, 3)   # (1, ${H}, ${T}, ${DH})
K4 = K.reshape(1, ${T}, ${H}, ${DH}).transpose(0, 2, 1, 3)   # (1, ${H}, ${T}, ${DH})
# K4.T  would be (${DH}, ${T}, ${H}, 1)  ← WRONG!
# K4.mT swaps ONLY the last two axes (-1, -2):
scores = Q4 @ K4.mT   # (1, ${H}, ${T}, ${DH}) @ (1, ${H}, ${DH}, ${T}) → (1, ${H}, ${T}, ${T})  (all ${H} heads in 1 op!)`));
     }
   }else if(st===1){body.append(expl('a1'));
     const r=el('div','flex flex-wrap gap-6 items-start');const mx=Math.max(...Array.from(Sc,Math.abs))||1;
     const w1=el('div','space-y-1');w1.append(el('div','text-xs font-semibold','S = Q_h·K_hᵀ'),MatTable({R:T,C:T,get:(a,b)=>Sc[a*T+b],fmt:v=>f(v,2),color:v=>DIV(v/mx),rl:L,cl}));
     const w2=el('div','space-y-1');w2.append(el('div','text-xs font-semibold',`S / √${DH}  (÷ ${SQ.toFixed(3)})`),MatTable({R:T,C:T,get:(a,b)=>Sc[a*T+b]/SQ,fmt:v=>f(v,3),color:v=>DIV(v*SQ/mx),rl:L,cl}));
     r.append(w1,op(`÷ ${SQ.toFixed(2)} →`),w2);body.append(r);
     body.append(code(`scores = scores / np.sqrt(${DH})       # √${DH} = ${SQ.toFixed(3)}`));
   }else if(st===2){body.append(expl('a2'));const mx=Math.max(...Array.from(Sc,Math.abs))/SQ||1;
     body.append(MatTable({R:T,C:T,get:(a,b)=>b>a?-Infinity:Sc[a*T+b]/SQ,fmt:v=>f(v,3),color:v=>v===-Infinity?'rgba(100,116,139,.18)':DIV(v/mx),rl:L,cl}));
     body.append(code(`mask = np.triu(np.ones((${T}, ${T}), dtype=bool), k=1)   # True above the diagonal
scores[mask] = -np.inf`));
   }else if(st===3){body.append(expl('a3'));
     const det=el('div','calc');
     const show=i=>{const row=[];let m=-Infinity;for(let j=0;j<=i;j++)m=Math.max(m,Sc[i*T+j]/SQ);let z=0;for(let j=0;j<=i;j++){const e=Math.exp(Sc[i*T+j]/SQ-m);row.push(e);z+=e;}
       det.innerHTML=`row <b>"${esc(L[i])}"</b>: max = ${f(m)}<br>`+row.map((e,j)=>`e^(${f(Sc[i*T+j]/SQ)} − ${fp(m)}) = ${f(e,4)}`).join(' · ')+(i<T-1?` · masked → e^−∞ = 0 (×${T-1-i})`:'')+`<br>Σ = ${f(z,4)}<br>p = `+row.map((e,j)=>`"${esc(L[j])}": ${f(e,4)}/${f(z,4)} = <b>${f(e/z)}</b>`).join(' · ');};
     body.append(MatTable({R:T,C:T,get:(a,b)=>b>a?0:Aw[a*T+b],fmt:v=>v===0?'0':f(v,3),color:v=>SEQ(hc)(v),rl:L,cl,extra:{title:'Σ row',get:a=>{let z=0;for(let b=0;b<T;b++)z+=Aw[a*T+b];return f(z,3);}},onRow:show}));
     body.append(det);show(T-1);
     body.append(code(`A = np.exp(scores - scores.max(-1, keepdims=True))
A = A / A.sum(-1, keepdims=True)      # (${T}, ${T}); every row sums to 1`));
   }else{body.append(expl('a4'));
     body.append(MatMul({K:T,N:DH,kIdx:[...Array(T).keys()],nIdx:samp(DH,64),A:{R:T,get:(r,k)=>k>r?0:Aw[r*T+k],labels:L,title:'A (attention weights)',shape:sh(T,T),sym:'A',color:SEQ(hc),scale:1},
       B:{get:(k,j)=>tr.V[k*kvDim+ko+j],title:gqa?`V_grp${kvh+1}`:`V_${h+1}`,shape:sh(T,DH),sym:gqa?`V_grp${kvh+1}`:`V_${h+1}`,color:HUE(C3.V)},C:{get:(r,j)=>tr.out[r*D+o+j],title:`out_${h+1}`,shape:sh(T,DH),sym:'out_h',color:HUE(hc)}}));
     body.append(code(gqa?`vh = v[:, ${ko}:${ko+DH}]                  # shared KV group ${kvh+1} Value (${T}, ${DH})
out_${h+1} = A @ vh                         # (${T}, ${T}) @ (${T}, ${DH}) → (${T}, ${DH})`:`vh = v[:, ${o}:${o+DH}]                  # (${T}, ${DH})
out_${h+1} = A @ vh                     # (${T}, ${T}) @ (${T}, ${DH}) → (${T}, ${DH})`));
   }}},
 concat:{title:()=>'Concat heads · W_O',shape:()=>`${sh(S.tokens.length,D)} @ ${sh(D,D)}`,steps:['① Concat (not +)','② @ W_O (mix heads)'],render(body,st){
   const tr=TR(),T=S.tokens.length,L=tl();
   if(st===0){body.append(expl('cat0'));
     const r=el('div','flex flex-wrap items-center gap-2');
     const ci=[];
     for(let hh=0;hh<H;hh++){
       const hhm=Heat({R:T,C:14,get:(a,c)=>tr.out[a*D+hh*DH+samp(DH,14)[c]],cw:3,ch:16,color:HUE(C3.H[hh]),labels:hh===0?L:null,title:`out_${hh+1}`,shape:sh(T,DH)});
       r.append(hhm.wrap);
       if(hh<H-1)r.append(op('|'));
       ci.push(...samp(DH,12,hh*DH));
     }
     const hCat=Heat({R:T,C:ci.length,get:(a,c)=>tr.out[a*D+ci[c]],cw:3,ch:16,color:(n,a,c)=>HUE(C3.H[Math.floor(c/12)])(n),labels:null,title:`concat = [out_1 | … | out_${H}]`,shape:sh(T,D)});
     r.append(op('→'),hCat.wrap);body.append(r);
     body.append(code(`concat = np.concatenate([out_1, ..., out_${H}], axis=-1)   # (${T}, ${D})   ← NOT sum (that would stay (${T}, ${DH}))`));
   }else{body.append(expl('cat1'));const kIdx=[];for(let hh=0;hh<H;hh++)kIdx.push(...samp(DH,10,hh*DH));
     body.append(MatMul({K:D,N:D,kIdx,nIdx:samp(D,64),A:{R:T,get:(r,k)=>tr.out[r*D+k],labels:L,title:'concat',shape:sh(T,D),sym:'concat',color:(n,r,c)=>HUE(C3.H[Math.floor(kIdx[c]/DH)])(n)},
       B:{get:(k,j)=>pw(tr.s.o,k*D+j,STD.o),title:'W_O',shape:sh(D,D),sym:'W_O'},bias:{get:j=>tr.bo[j],title:'b_O',shape:`(${D})`},C:{get:(r,j)=>tr.attn[r*D+j],title:'attention_out',shape:sh(T,D),sym:'attn_out'}}));
     body.append(code(`attention_out = concat @ W_O + b_O     # (${T}, ${D}) @ (${D}, ${D}) → (${T}, ${D})`));
   }}},
 res1:{title:()=>'Residual 1',shape:()=>sh(S.tokens.length,D),render(body){const tr=TR();elemRes(body,tr.x,tr.attn,tr.mid,'original_x','attention_out','mid_x','res1');body.append(code('mid_x = original_x + attention_out     # element-wise, shapes stay ('+S.tokens.length+', '+D+')'));}},
 res2:{title:()=>'Residual 2 · block output',shape:()=>sh(S.tokens.length,D),render(body){const tr=TR();elemRes(body,tr.mid,tr.mlp,tr.y,'mid_x','mlp_out','out','res2');body.append(code(`out = mid_x + mlp_out     # (${S.tokens.length}, ${D}) → input of ${S.block<NB-1?'block '+(S.block+2):'the final LayerNorm'}`));}},
 mlp:{title:()=>'MLP (feed-forward)',shape:()=>`${D} → ${DFF} → ${D}`,steps:['LayerNorm 2','① @ W1 (expand)','② GELU','③ @ W2 (contract)','④ + residual'],render(body,st){
   const tr=TR(),T=S.tokens.length,L=tl();
   if(st===0)lnView(body,tr.mid,tr.L2,'h','mid_x');
   else if(st===1){body.append(expl('m1'));
     body.append(MatMul({K:D,N:DFF,kIdx:samp(D,48),nIdx:samp(DFF,96),A:{R:T,get:(r,k)=>tr.L2.y[r*D+k],labels:L,title:'h = LN(mid_x)',shape:sh(T,D),sym:'h'},
       B:{get:(k,j)=>pw(tr.s.f1,k*DFF+j,STD.f1),title:'W1',shape:sh(D,DFF),sym:'W1'},bias:{get:j=>tr.b1[j],title:'b1',shape:`(${DFF})`},C:{get:(r,j)=>tr.hid[r*DFF+j],title:'up',shape:sh(T,DFF),sym:'up'}}));
     body.append(code(`up = h @ W1 + b1          # (${T}, ${D}) @ (${D}, ${DFF}) → (${T}, ${DFF})`));
   }else if(st===2){body.append(expl('m2'));
     const cv=document.createElement('canvas');const wrap=el('div','flex flex-wrap gap-4 items-start');
     const e=Elem({R:T,N:DFF,cIdx:samp(DFF,64),labels:L,mats:[{title:'up',shape:sh(T,DFF),get:(r,j)=>tr.hid[r*DFF+j],color:DIV},{title:'GELU(up)',shape:sh(T,DFF),get:(r,j)=>tr.act[r*DFF+j],color:HUE(C3.M)}],ops:['GELU →'],
       line:(r,j)=>{const v=tr.hid[r*DFF+j];drawGelu(cv,v);return `GELU(${f(v)}) = 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³))) = <b>${f(tr.act[r*DFF+j])}</b>`;}});
     wrap.append(e,cv);body.append(wrap);
     body.append(code(`act = 0.5 * up * (1 + np.tanh(np.sqrt(2/np.pi) * (up + 0.044715 * up**3)))   # (${T}, ${DFF})`));
   }else if(st===3){body.append(expl('m3'));
     body.append(MatMul({K:DFF,N:D,kIdx:samp(DFF,64),nIdx:samp(D,64),A:{R:T,get:(r,k)=>tr.act[r*DFF+k],labels:L,title:'act',shape:sh(T,DFF),sym:'act',color:HUE(C3.M)},
       B:{get:(k,j)=>pw(tr.s.f2,k*D+j,STD.f2),title:'W2',shape:sh(DFF,D),sym:'W2'},bias:{get:j=>tr.b2[j],title:'b2',shape:`(${D})`},C:{get:(r,j)=>tr.mlp[r*D+j],title:'mlp_out',shape:sh(T,D),sym:'mlp_out'}}));
     body.append(code(`mlp_out = act @ W2 + b2   # (${T}, ${DFF}) @ (${DFF}, ${D}) → (${T}, ${D})`));
   }else{elemRes(body,tr.mid,tr.mlp,tr.y,'mid_x','mlp_out','out','res2');body.append(code(`out = mid_x + mlp_out     # (${T}, ${D})`));}
 }},
 out:{title:()=>'Output · next-token probabilities',shape:()=>`(1, ${D}) @ (${D}, 50257)`,steps:['① final LN · last token','② @ W_U → logits','③ temperature · sampling · softmax'],render(body,st){
   const F=S.final,T=S.tokens.length,L=tl(),lastB=S.blocks[NB-1];
   if(st===0){body.append(expl('o0'));
     const r=el('div','flex flex-wrap gap-4 items-center');
     const hA=Heat({R:T,C:64,get:(a,c)=>lastB.y[a*D+samp(D,64)[c]],cw:5,ch:16,color:DIV,labels:L,title:`block ${NB} output`,shape:sh(T,D)});hA.hl(T-1,null);
     const hB=Heat({R:1,C:64,get:(a,c)=>F.LF.y[samp(D,64)[c]],cw:5,ch:16,color:DIV,labels:[L[T-1]],title:'LN_f(x)[-1]',shape:`(1, ${D})`});
     r.append(hA.wrap,op('take last row → LN →'),hB.wrap);body.append(r);
     body.append(el('div','calc',`μ = ${f(F.LF.mean[0],4)} · σ = ${f(F.LF.std[0],4)}`));
     body.append(code(`h = layernorm_f(x)[-1:]      # (${T}, ${D}) → last token (1, ${D})`));
   }else if(st===1){
     const sw=el('div','flex flex-wrap items-center gap-2');
     const bS=el('button','tab'+(!S.tie?' on':''),'Separate W_U (demo)');bS.onclick=()=>setTie(false);
     const bT=el('button','tab'+(S.tie?' on':''),'W_U = E.T (GPT-2 weight tying)');bT.onclick=()=>setTie(true);
     sw.append(bS,bT);body.append(sw);
     body.append(expl(S.tie?'o1_tie':'o1'));
     body.append(MatMul({K:D,N:CANDS.length,kIdx:samp(D,48),nIdx:[...CANDS.keys()],A:{R:1,get:(r,k)=>F.LF.y[k],labels:[L[T-1]],title:'h (last token)',shape:`(1, ${D})`,sym:'h'},
       B:{get:(k,j)=>S.tie?wv(SE,CANDS[j].id*D+k,STD.E):wv(SU,CANDS[j].id*D+k,STD.U),title:(S.tie?'E.T':'W_U')+' (48 of 50257 cols)',shape:`(${D}, 50257)`,sym:S.tie?'E.T':'W_U'},
       C:{get:(r,j)=>F.logits[j],title:'logits',shape:'(1, 50257)',sym:'logits'},colName:j=>`"${CANDS[j].w}" (id ${CANDS[j].id})`}));
     body.append(code(S.tie?`logits = h @ E.T            # (1, ${D}) @ (${D}, 50257) → (1, 50257)  (shared with Embedding E!)`:`logits = h @ W_U            # (1, ${D}) @ (${D}, 50257) → (1, 50257)\n# GPT-2 uses W_U = E.T (toggle above to compare)`));
   }else{body.append(expl('o2'));
     const ctl=el('div','flex flex-wrap gap-4 items-center text-xs');
     const isK=S.sampMode==='k';
     ctl.innerHTML=`<label class="flex items-center gap-2">Temperature <input type="range" min="0.1" max="2" step="0.1" value="${S.temp}" class="accent-[var(--primary)]" id="mT"><b class="font-mono">${S.temp.toFixed(1)}</b></label>
       <span class="flex items-center gap-2"><label class="flex items-center gap-1 cursor-pointer"><input type="radio" name="mSM" value="k" ${isK?'checked':''} class="accent-[var(--primary)]"> Top-k</label><label class="flex items-center gap-1 cursor-pointer"><input type="radio" name="mSM" value="p" ${!isK?'checked':''} class="accent-[var(--primary)]"> Top-p</label></span>
       <label class="flex items-center gap-2"><input type="range" min="${isK?1:0.1}" max="${isK?20:1}" step="${isK?1:0.05}" value="${isK?S.k:S.p}" class="accent-[var(--primary)]" id="mS"><b class="font-mono">${isK?'k='+S.k:'p='+S.p.toFixed(2)}</b></label>`;
     body.append(ctl);
     const mT=ctl.querySelector('#mT'),mS=ctl.querySelector('#mS');
     ctl.querySelectorAll('input[name="mSM"]').forEach(r=>r.onchange=()=>{setSampMode(r.value);});
     mT.oninput=()=>{mT.nextElementSibling.textContent=(+mT.value).toFixed(1);};
     mS.oninput=()=>{mS.nextElementSibling.textContent=isK?'k='+mS.value:'p='+(+mS.value).toFixed(2);};
     mT.onchange=()=>setTemp(+mT.value);mS.onchange=()=>setSampVal(+mS.value);
     const t=el('table','mx');let hh=`<tr><th style="text-align:left">word</th><th>logit</th><th>÷ T</th><th>raw p</th><th>cum p</th><th>${isK?'top-k?':'top-p?'}</th><th>e^(z − max)</th><th>final p</th></tr>`;
     let cum=0;
     F.order.slice(0,20).forEach(ci=>{const k=F.keep.has(ci),rp=F.rawP[ci],p=F.probs[ci];cum+=rp;
       hh+=`<tr style="opacity:${k?1:.45}"><th style="text-align:left">${esc(CANDS[ci].w)}</th><td>${f(F.logits[ci])}</td><td>${f(F.z[ci])}</td><td>${(rp*100).toFixed(1)}%</td><td>${(cum*100).toFixed(1)}%</td><td>${k?'✓':'✗'}</td><td>${k?f(F.e[ci],4):'0'}</td><td class="c" style="background:${SEQ('59,130,246')(p)}">${(p*100).toFixed(2)}%</td></tr>`;});
     t.innerHTML=hh;const w=el('div','overflow-x-auto');w.append(t);body.append(w);
     body.append(el('div','calc',`Σ e (${isK?'top-'+S.k:'top-p='+S.p.toFixed(2)+', kept '+F.keep.size+' words'}) = ${f(F.sum,4)} → final p = e / Σ`));
     body.append(code(isK?`z = logits[0] / ${S.temp.toFixed(1)}                 # temperature
top = np.argsort(z)[-${S.k}:]                     # keep top-${S.k}
p = np.exp(z[top] - z[top].max()); p /= p.sum()
next_id = np.random.choice(top, p=p)`:`z = logits[0] / ${S.temp.toFixed(1)}                 # temperature
order = np.argsort(z)[::-1]
probs = np.exp(z[order] - z[order[0]]); probs /= probs.sum()
keep = np.cumsum(probs) - probs < ${S.p.toFixed(2)}      # keep smallest set with Σp >= ${S.p.toFixed(2)}
p = probs[keep] / probs[keep].sum()
next_id = np.random.choice(order[keep], p=p)`));
   }}},
 gpu:{title:()=>'GPU · GEMM & Tensor Cores (no loops)',shape:()=>`X ${sh(S.tokens.length,D)} @ W_Q ${sh(D,D)}`,noBlock:true,render(body){
   const T=S.tokens.length,tr=TR();
   body.append(expl('gpuModal'));
   const box=el('div','space-y-3');
   const bar=el('div','flex flex-wrap items-center gap-2 text-xs');
   let mode='gpu',step=0;const cols=16,rows=T,totalCells=rows*cols;
   const bCpu=el('button','tab','CPU loop (1 cell / step, branches possible)');
   const bGpu=el('button','tab on','GPU GEMM · Tensor Cores (all in parallel, 0 switches)');
   const bStep=el('button','btn','Step →'),bAll=el('button','btn pri','Run all'),bRst=el('button','btn','Reset');
   bar.append(bCpu,bGpu,bStep,bAll,bRst);box.append(bar);
   const nIdx=samp(D,cols),kIdx=samp(D,24);
   const hA=Heat({R:T,C:kIdx.length,get:(r,c)=>tr.L1.y[r*D+kIdx[c]],cw:6,ch:16,color:DIV,labels:tl(),title:'X (after LN)',shape:sh(T,D)});
   const hB=Heat({R:kIdx.length,C:cols,get:(r,c)=>pw(tr.s.q,kIdx[r]*D+nIdx[c],STD.qkv),cw:10,ch:6,color:HUE(C3.Q),title:'W_Q',shape:sh(D,D)});
   const hC=Heat({R:T,C:cols,get:(r,c)=>tr.Q[r*D+nIdx[c]],cw:10,ch:16,color:HUE(C3.Q),labels:tl(),title:'Q = X @ W_Q',shape:sh(T,D)});
   const row=el('div','flex flex-wrap items-center gap-3');row.append(hA.wrap,op('×'),hB.wrap,op('='),hC.wrap);
   const overlay=el('div','calc'),stats=el('div','text-xs muted');
   box.append(row,overlay,stats);body.append(box);
   function paint(){
     bCpu.classList.toggle('on',mode==='cpu');bGpu.classList.toggle('on',mode==='gpu');
     if(mode==='cpu'){
       const cur=clamp(step,0,totalCells-1),r=Math.floor(cur/cols),c=cur%cols;
       hA.hl(r,null);hB.hl(null,c);hC.hl(r,c);
       const done=Math.min(step+1,totalCells),pct=(done/totalCells*100).toFixed(0);
       overlay.innerHTML=S.lang==='ar'?`<div dir="rtl" style="font-family:inherit"><b>CPU (تسلسلي):</b> دابا كيحسب الخانة [${r}, ${c}] بوحدها (السطر "${esc(tl()[r])}" × العمود #${nIdx[c]} = ${D} ضربة). باقي ${totalCells-done} خانة فهاد النموذج المصغّر (وفالحقيقة ${T}×${D} = ${T*D} خانة × ${D} ضربة = ${(T*D*D).toLocaleString()} ضربة).</div>`:`<b>CPU (sequential):</b> computing cell [${r}, ${c}] alone (row "${esc(tl()[r])}" × col #${nIdx[c]} = ${D} MACs). Progress: ${done}/${totalCells} preview cells (${pct}%). Full matrix has ${T*D} cells = ${(T*D*D).toLocaleString()} multiply-adds!`;
     }else{
       const wave=step>0;
       hA.hl(wave?null:0,null);hB.hl(null,null);hC.hl(null,null);
       overlay.innerHTML=S.lang==='ar'?`<div dir="rtl" style="font-family:inherit"><b>GPU (GEMM + Tensor Cores):</b> ${wave?'✅ كلشي تحسب فدقة واحدة!':'كليكي Step أو Run all:'} بلا loop وبلا switch/if — الـ GPU كيقسم المصفوفة لمربعات (tiles) بحال 16×16 وكل Tensor Core كيدير <code>D = A × B + C</code> فنفس الوقت لجميع الـ ${T} tokens والـ ${D} أعمدة.</div>`:`<b>GPU (GEMM + Tensor Cores):</b> ${wave?'✅ All cells computed in parallel waves!':'Click Step or Run all:'} zero Python loops, zero <code>if/switch</code> branches — the GPU tiles X and W into blocks (e.g. 16×16 MMA) and every Tensor Core computes <code>D = A × B + C</code> simultaneously across all ${T} tokens and ${D} columns.`;
     }
     stats.textContent=`Total work for (${T}, ${D}) @ (${D}, ${D}): ${T} × ${D} × ${D} = ${(T*D*D).toLocaleString()} multiply-adds (MACs) · Tensor Cores added in NVIDIA Volta V100 (2017) atop 3D graphics parallel cores.`;
   }
   bCpu.onclick=()=>{mode='cpu';step=0;paint();};bGpu.onclick=()=>{mode='gpu';step=0;paint();};
   bStep.onclick=()=>{step=mode==='cpu'?Math.min(step+1,totalCells-1):1;paint();};
   bAll.onclick=()=>{step=mode==='cpu'?totalCells-1:1;paint();};
   bRst.onclick=()=>{step=0;paint();};
   paint();
   body.append(code(`# NumPy / PyTorch on CPU or GPU — ONE matrix multiply (GEMM), no Python loop:
Q = X @ W_Q              # (${T}, ${D}) @ (${D}, ${D}) → (${T}, ${D})
# Under the hood on GPU (cuBLAS / Tensor Cores):
#   every 16×16 tile runs:  D = A @ B + C   (same instruction, no branching/switch)`));
 }}
};

/* ================= controls ================= */
function syncSampUI(){
  const isK=S.sampMode==='k',sv=$('#sampV'),lbl=$('#sampLbl');
  $('#smK').checked=isK;$('#smP').checked=!isK;
  if(isK){sv.min=1;sv.max=20;sv.step=1;sv.value=S.k;lbl.textContent='k='+S.k;}
  else{sv.min=0.1;sv.max=1;sv.step=0.05;sv.value=S.p;lbl.textContent='p='+S.p.toFixed(2);}
}
function setTemp(v){S.temp=v;$('#temp').value=v;$('#tempV').textContent=v.toFixed(1);updateProbs();render();if(S.modal&&S.modal.kind==='out')renderModal();}
function setSampMode(m){S.sampMode=m;syncSampUI();updateProbs();render();if(S.modal&&S.modal.kind==='out')renderModal();}
function setSampVal(v){if(S.sampMode==='k')S.k=Math.round(v);else S.p=v;syncSampUI();updateProbs();render();if(S.modal&&S.modal.kind==='out')renderModal();}
function setTie(t){S.tie=t;updateProbs();render();if(S.modal&&S.modal.kind==='out')renderModal();}
function setText(t){S.text=t;$('#txt').value=t;S.lastGen=-1;S.tokens=tokenize(t);if(!S.tokens.length){S.text='Hello';$('#txt').value='Hello';S.tokens=tokenize('Hello');}compute();}
function renderGuide(){
  const ar=S.lang==='ar',gqa=S.mode==='gqa',qkvDim=D+2*(gqa?HKV_GQA*DH:D);
  $('#subTitle').textContent=(gqa?'GQA':'MHA')+' · NumPy math';
  $('#archDesc').textContent=gqa
    ?`d_model = ${D} · ${H} Q heads × ${DH}, ${HKV_GQA} shared KV groups (${GS} Q/group, 67% less KV) · MLP ${D}→${DFF}→${D} · ${NB} blocks`
    :`d_model = ${D} · ${H} heads × ${DH} (MHA: every head has its own Q, K, V) · MLP ${D}→${DFF}→${D} · ${NB} blocks`;
  const steps=[
    ['emb',0,ar?`① Embedding (T,${D})`:`① Embed (T,${D})`],
    ['ln1',0,ar?'② LN1':'② LN1'],
    ['qkv',0,ar?`③ Q·K·V (T,${qkvDim})`:`③ Q·K·V (T,${qkvDim})`],
    ['attn',0,ar?`④ Attention (T,${DH})`:`④ ${H} Heads (T,${DH})`],
    ['concat',0,ar?'⑤ Concat + W_O':'⑤ Concat + W_O'],
    ['res1',0,ar?'⑥ + Residual':'⑥ + Residual'],
    ['mlp',1,ar?`⑦ MLP ${D}→${DFF}→${D}`:`⑦ MLP ${D}→${DFF}→${D}`],
    ['res2',0,ar?'⑧ + Residual':'⑧ + Residual'],
    ['out',1,ar?'⑨ التوقع (LM Head)':'⑨ Next Word']
  ];
  const nav=$('#navStrip');nav.innerHTML='';nav.dir=ar?'rtl':'ltr';
  steps.forEach(([k,st,label],idx)=>{
    const b=el('button','step-chip',esc(label));
    b.onclick=()=>{if(LAYOUT&&LAYOUT.stages&&LAYOUT.stages[k]!=null)$('#wrap').scrollTo({left:Math.max(0,LAYOUT.stages[k]*S.zoom-40),behavior:'smooth'});openModal(k,st);};
    nav.append(b);
    if(idx<steps.length-1)nav.append(el('span','muted text-xs',ar?'←':'→'));
  });
  const leg=$('#legend');leg.dir=ar?'rtl':'ltr';
  leg.innerHTML=[
    [`rgb(${C3.POS})`,ar?'موجب (+)':'+ pos'],
    [`rgb(${C3.NEG})`,ar?'سالب (−)':'− neg'],
    [`rgb(${C3.Q})`,'Q'],
    [`rgb(${C3.K})`,'K'],
    [`rgb(${C3.V})`,'V'],
    ...C3.H.map((c,i)=>[`rgb(${c})`,`H${i+1}`]),
    [`rgb(${C3.M})`,'MLP']
  ].map(([c,l])=>`<span class="inline-flex items-center gap-1"><i class="dot" style="background:${c}"></i>${esc(l)}</span>`).join('')
  +`<span class="inline-flex items-center gap-1">● ${esc(ar?'حجم النقطة = الوزن':'dot = weight')}</span>`;
}
function setMode(m){if(S.mode===m)return;S.mode=m;$('#mMHA').classList.toggle('on',m==='mha');$('#mGQA').classList.toggle('on',m==='gqa');renderGuide();compute();}
function setLang(l){S.lang=l;$('#lEN').classList.toggle('on',l==='en');$('#lAR').classList.toggle('on',l==='ar');const hn=$('#hint');hn.textContent=tx('rand');hn.dir=l==='ar'?'rtl':'ltr';renderGuide();if(S.modal)renderModal();}
function syncThemeUI(){const l=isLightBg();$('#tLight').classList.toggle('on',l);$('#tDark').classList.toggle('on',!l);}
function setThemeMode(m){applyThemeMode(m);syncThemeUI();render();if(S.modal)renderModal();}
$('#ex').innerHTML=EXAMPLES.map((e,i)=>`<option value="${i}">${esc(e)}</option>`).join('');
$('#ex').onchange=e=>setText(EXAMPLES[+e.target.value]);
$('#txt').value=S.text;$('#txt').addEventListener('change',e=>setText(e.target.value));
$('#temp').oninput=e=>setTemp(+e.target.value);
$('#smK').onchange=()=>setSampMode('k');$('#smP').onchange=()=>setSampMode('p');
$('#sampV').oninput=e=>setSampVal(+e.target.value);
$('#openGpu').onclick=()=>openModal('gpu',0);
$('#mMHA').onclick=()=>setMode('mha');$('#mGQA').onclick=()=>setMode('gqa');
$('#tLight').onclick=()=>setThemeMode('light');$('#tDark').onclick=()=>setThemeMode('dark');
$('#lEN').onclick=()=>setLang('en');$('#lAR').onclick=()=>setLang('ar');
$('#bp').onclick=()=>{if(S.block>0){S.block--;render();if(S.modal)renderModal();}};
$('#bx').onclick=()=>{if(S.block<NB-1){S.block++;render();if(S.modal)renderModal();}};
$('#zo').onclick=()=>{S.zoom=clamp(S.zoom/1.15,.35,2);applyZoom();};$('#zi').onclick=()=>{S.zoom=clamp(S.zoom*1.15,.35,2);applyZoom();};
$('#zf').onclick=()=>{if(LAYOUT){S.zoom=clamp(($('#wrap').clientWidth-16)/LAYOUT.Wd,.35,2);applyZoom();}};
$('#gen').onclick=()=>{const F=S.final;if(!F||S.tokens.length>=MAXT)return;let r=Math.random(),idx=F.order[0];for(let i=0;i<F.probs.length;i++){r-=F.probs[i];if(r<=0&&F.probs[i]>0){idx=i;break;}}
  S.text=S.text.trim()+' '+CANDS[idx].w;$('#txt').value=S.text;S.tokens=tokenize(S.text);S.lastGen=S.tokens.length-1;compute();};
window.addEventListener('themechange',()=>{syncThemeUI();render();if(S.modal)renderModal();});
syncThemeUI();syncSampUI();setLang('en');S.tokens=tokenize(S.text);compute();
