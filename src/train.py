import paths
import collections,concurrent.futures,sys,os,json,time,math,random,threading,queue,argparse,copy
import numpy as np,torch,torch.nn.functional as F,torchaudio
from model import Net
R=paths.R; ap=argparse.ArgumentParser()
for k,v in dict(run='tmp',train='aishell1,aishell3',d=176,L=8,e=2,p=.1,steps=60000,bsec=1600.,lr=2e-3,warm=2000,seed=1,ev=2500,limit=0,noise=1,babble=.0,stop=0,resume=0,lab='',init='',rpt='').items(): ap.add_argument('--'+k,type=type(v),default=v)
A=ap.parse_args(); torch.manual_seed(A.seed); random.seed(A.seed); np.random.seed(A.seed)
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.benchmark=False; dev='cuda'
VOC=[];ID={};EX={}
PHN='AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split()
DBL='ll ss ee oo tt ff rr nn pp cc mm dd gg bb zz'.split(); AZ='abcdefghijklmnopqrstuvwxyz'
def setlab(m):
    """英文标签: ph=ARPAbet 音素; sp=字母拼写(_x 词首字母, +x 词中字母, 连写字母单独一个符号)。jsonl 里英文词写成 @word"""
    VOC[:]=[l.strip() for l in open(R+'src/vocab.txt')]+{'':[],'ph':PHN,'sp':['_'+c for c in AZ]+['+'+c for c in list(AZ)+DBL]}[m]; ID.clear(); ID.update({v:i+1 for i,v in enumerate(VOC)}); EX.clear()
    if not m: return
    for w,p in json.load(open(R+'src/words.json')).items():
        l=w.lower(); o=['_'+l[0]]; i=1
        if w.isupper(): o=['_'+c for c in l]; i=len(l)
        while i<len(l): k=2 if l[i:i+2] in DBL else 1; o.append('+'+l[i:i+k]); i+=k
        EX['@'+w]=p.split() if m=='ph' else o
setlab(A.lab)
def exp(y): return y if not EX else [t for s in y for t in EX.get(s,(s,))]
class DS:
    def __init__(s,name,split,mx=20):
        s.rp=1
        s.b=np.memmap(R+f'data/{name}.bin','<i2','r'); s.f=os.open(R+f'data/{name}.bin',os.O_RDONLY); s.x=[d for d in map(json.loads,open(R+f'data/{name}.jsonl')) if d['split']==split and .5<d['n']/16000<mx]
        for d in s.x: d['syl']=exp(d['syl'])
        k=len(s.x); s.x=[d for d in s.x if len(d['syl'])+sum(a==b for a,b in zip(d['syl'],d['syl'][1:]))<=d['n']/640*.8]; print(name,split,len(s.x),'太密丢弃',k-len(s.x),flush=True)
    def rd(s,d): return np.frombuffer(os.pread(s.f,d['n']*2,d['off']*2),'<i2')      # pread 放开 GIL, 可多线程读
def batches(ds,bsec,rng):
    """按时长分桶, 每批补齐后总时长<=bsec"""
    it=[(d['n']*rng.uniform(.95,1.05),k,i) for k,D in enumerate(ds) for i,d in enumerate(D.x) for _ in range(D.rp)]; it.sort(); o=[];c=[];
    for n,k,i in it:
        L=max(ds[k].x[i]['n'],max((ds[a].x[b]['n'] for a,b in c),default=0))/16000
        if c and L*(len(c)+1)>bsec: o.append(c);c=[]
        c.append((k,i))
    if c:o.append(c)
    rng.shuffle(o); return o
def collate(ds,c):
    X=[ds[k].x[i] for k,i in c]; T=max(d['n'] for d in X); w=np.zeros((len(X),T),'<i2')
    for r,((k,i),d) in enumerate(zip(c,X)): w[r,:d['n']]=ds[k].rd(d)
    y=[[ID[s] for s in d['syl']] for d in X]
    return torch.from_numpy(w).pin_memory(),torch.tensor([d['n'] for d in X]),torch.tensor(sum(y,[])),torch.tensor([len(t) for t in y])
def loader(ds):
    q=queue.Queue(24); 
    def go():
        ep=0; rng=random.Random(A.seed); ex=concurrent.futures.ThreadPoolExecutor(8)
        while 1:
            fs=collections.deque()
            for c in batches(ds,A.bsec,rng):
                fs.append(ex.submit(collate,ds,c))
                if len(fs)>16: q.put((ep,*fs.popleft().result()))
            while fs: q.put((ep,*fs.popleft().result()))
            ep+=1
    threading.Thread(target=go,daemon=True).start(); return q
MEL=torchaudio.transforms.MelSpectrogram(16000,512,400,160,f_min=20,f_max=7600,n_mels=80,power=2,center=True).to(dev)
def feat(w,n):
    with torch.autocast('cuda',enabled=False):
        x=(MEL(w.float())+1e-6).log(); n=n//160+1
        m=torch.arange(x.shape[2],device=dev)[None]<n[:,None]; mu=(x*m[:,None]).sum((1,2))/(m.sum(1)*80); sd=(((x-mu[:,None,None])**2*m[:,None]).sum((1,2))/(m.sum(1)*80)).sqrt()
        return ((x-mu[:,None,None])/(sd[:,None,None]+1e-3)*m[:,None]).transpose(1,2),n      # 整句能量归一
NZ=None
def noisebank():
    global NZ
    f=R+'data/musan.bin'
    if A.noise and os.path.exists(f): NZ=torch.from_numpy(np.fromfile(f,'<i2')).to(dev)       # 全部 17h, int16 约 2GB 显存
torch.backends.cuda.cufft_plan_cache.max_size=8      # 变长批次每个长度一份计划(~15MB, 不归 torch 管), 默认上限 4096 会占满显存
def fconv(w,h): N=-(-(w.shape[1]+h.shape[1])//8000)*8000; return torch.fft.irfft(torch.fft.rfft(w,N)*torch.fft.rfft(h,N),N)[:,:w.shape[1]]
def aug(w,n):
    B=w.shape[0]; r=random.choice((9,10,10,11))
    if r!=10: w=torchaudio.functional.resample(w,r,10) ; n=torch.div(n*10+r-1,r,rounding_mode='floor').clamp(max=w.shape[1])
    T=w.shape[1]
    if random.random()<.4:            # 合成混响: 指数衰减噪声, RT60 0.15-0.8s
        L=8000; t=torch.arange(L,device=dev)/16000; rt=torch.rand(B,1,device=dev)*.65+.15; h=torch.randn(B,L,device=dev)*torch.exp(-6.9*t/rt)
        h[:,:40]=0; h=h/h.norm(dim=1,keepdim=True)*(torch.rand(B,1,device=dev)*1.2); h[:,0]=1; w=fconv(w,h)
    if NZ is not None:
        on=(torch.rand(B,device=dev)<.5).float()[:,None]; o=torch.randint(0,NZ.numel()-T,(B,),device=dev); z=NZ[o[:,None]+torch.arange(T,device=dev)[None]].float()/32768
        snr=torch.rand(B,1,device=dev)*20; g=(w.pow(2).mean(1,keepdim=True)/(z.pow(2).mean(1,keepdim=True)+1e-8)/10**(snr/10)).sqrt(); w=w+on*g.clamp(max=50)*z
    if A.babble and B>8:              # 人声嘈杂: 同批 3-6 个别的句子叠加, 5-20dB; 不用 1-2 人, 免得分不清谁是主讲
        on=(torch.rand(B,device=dev)<A.babble).float()[:,None]; z=torch.zeros_like(w); u=w/(w.pow(2).mean(1,keepdim=True).sqrt()+1e-6)
        for sh in random.sample(range(1,B),random.randint(3,6)): z+=u.roll(sh,0).roll(random.randrange(T),1)
        snr=torch.rand(B,1,device=dev)*15+5; g=(w.pow(2).mean(1,keepdim=True)/(z.pow(2).mean(1,keepdim=True)+1e-8)/10**(snr/10)).sqrt(); w=w+on*g*z
    return w,n
def spec(x,n):
    B,T,M=x.shape; x=x.clone()
    for _ in range(2):
        f=torch.randint(0,28,(B,1),device=dev); a=(torch.rand(B,1,device=dev)*(M-f)).long(); i=torch.arange(M,device=dev)[None]; x.masked_fill_(((i>=a)&(i<a+f))[:,None],0)
    for _ in range(8):
        t=(torch.rand(B,1,device=dev)*.05*n[:,None]).long(); a=(torch.rand(B,1,device=dev)*(n[:,None]-t)).long(); i=torch.arange(T,device=dev)[None]; x.masked_fill_(((i>=a)&(i<a+t))[...,None],0)
    return x
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
@torch.no_grad()
def evaluate(net,D,out=None,mx=None):
    net.eval(); xs=sorted(range(len(D.x)),key=lambda i:D.x[i]['n']); 
    if mx: xs=xs[::max(1,len(xs)//mx)]
    e=t=0;H=[];c=[]
    def flush():
        nonlocal e,t
        w,n,y,yl=collate([D],[(0,i) for i in c]); 
        with torch.autocast('cuda',torch.bfloat16): x,fn=feat(w.to(dev).float()/32768,n.to(dev)); lo,_,ln=net(x,fn)
        g=lo.argmax(-1).cpu().tolist()
        for r,i in enumerate(c):
            q=g[r][:ln[r]]; h=[VOC[a-1] for a,b in zip(q,[0]+q) if a and a!=b]; ref=D.x[i]['syl']; e+=ed(ref,h); t+=len(ref); H.append(dict(id=D.x[i]['id'],ref=ref,hyp=h,text=D.x[i]['text']))
    for i in xs:
        if c and D.x[i]['n']/16000*(len(c)+1)>1500: flush(); c=[]
        c.append(i)
    flush(); net.train()
    if out: open(out,'w').write('\n'.join(json.dumps(h,ensure_ascii=False) for h in H))
    return 100*e/t
if __name__=='__main__':
    out=R+'runs/'+A.run; os.makedirs(out,exist_ok=True); tr=[DS(x,'train') for x in A.train.split(',')]
    for x in filter(None,A.rpt.split(',')): i,k=x.split(':'); tr[int(i)].rp=int(k)
    if A.limit: tr=[tr[0]]; tr[0].x=random.Random(0).sample(tr[0].x,A.limit)
    dv=tr[0] if A.limit else DS('aishell1','dev'); hrs=sum(d['n']*D.rp for D in tr for d in D.x)/57.6e6; print('每轮小时',[round(sum(d['n']*D.rp for d in D.x)/57.6e6,1) for D in tr])
    net=Net(len(VOC),A.d,A.L,e=A.e,p=A.p).to(dev)
    if A.init:                        # 从已有模型接着训, 输出层按词表扩大
        c=torch.load(R+f'runs/{A.init}/last.pt',map_location=dev)['ema']; o=net.state_dict()
        for k in('hd.weight','hd.bias'): z=o[k].clone()*(.1 if k=='hd.weight' else 0)-(3 if k=='hd.bias' else 0); z[:len(c[k])]=c[k]; c[k]=z
        net.load_state_dict(c)
    P=sum(p.numel() for p in net.parameters()); ema=copy.deepcopy(net).eval()
    dec=[p for p in net.parameters() if p.ndim>1]; nod=[p for p in net.parameters() if p.ndim<=1]
    opt=torch.optim.AdamW([dict(params=dec,weight_decay=.01),dict(params=nod,weight_decay=0)],lr=A.lr,betas=(.9,.98),fused=True)
    noisebank(); q=loader(tr); log=open(out+'/log.jsonl','a'); st=0
    if A.resume and os.path.exists(out+'/last.pt'): c=torch.load(out+'/last.pt'); net.load_state_dict(c['net']); ema.load_state_dict(c['ema']); opt.load_state_dict(c['opt']); st=c['step']
    print(f'参数 {P/1e6:.2f}M 训练 {hrs:.1f}h 噪声库 {NZ is not None} 起点 {st}',flush=True); t0=time.time(); sec=0; wait=0; L=[]
    for st in range(st+1,A.steps+1):
        a=time.time(); ep,w,n,y,yl=q.get(); wait+=time.time()-a; sec+=float(n.sum())/16000
        for g in opt.param_groups: g['lr']=A.lr*min(st/A.warm,.5*(1+math.cos(math.pi*max(0,st-A.warm)/(A.steps-A.warm)))+.01)
        w=w.to(dev,non_blocking=True).float()/32768; n=n.to(dev); y=y.to(dev); yl=yl.to(dev)
        with torch.no_grad():
            if not A.limit: w,n=aug(w,n)
            x,fn=feat(w,n); 
            if not A.limit: x=spec(x,fn)
        with torch.autocast('cuda',torch.bfloat16): lo,it,ln=net(x,fn)
        f=lambda z:F.ctc_loss(z.float().log_softmax(-1).transpose(0,1),y,ln,yl,reduction='sum',zero_infinity=True)/yl.sum()
        l=.7*f(lo)+.3*f(it); opt.zero_grad(set_to_none=True); l.backward(); gn=torch.nn.utils.clip_grad_norm_(net.parameters(),5.); opt.step()
        with torch.no_grad():
            k=min(.9995,(1+st)/(10+st)); pe=[p.data for p in ema.parameters()]; torch._foreach_mul_(pe,k); torch._foreach_add_(pe,[p.data for p in net.parameters()],alpha=1-k)
            for b,c in zip(ema.buffers(),net.buffers()): b.copy_(c)
        L.append(l.detach())
        if st%100==0:
            v=torch.stack(L).mean().item(); L=[]; dt=time.time()-t0; r=dict(step=st,ep=ep,loss=round(v,4),gn=round(float(gn),2),sps=round(100/dt,2),xrt=round(sec/dt),wait=round(wait/dt,3),mem=round(torch.cuda.max_memory_allocated()/2**30,1),card=round((lambda f,t:t-f)(*torch.cuda.mem_get_info())/2**30,1))
            print(json.dumps(r),flush=True); log.write(json.dumps(r)+'\n'); log.flush(); t0=time.time(); sec=wait=0
            if not math.isfinite(v): sys.exit('loss 非有限, 停止')
        if st%A.ev==0 or st==A.steps:
            a=time.time(); s=evaluate(ema,dv,mx=2000); r=dict(step=st,dev_ser=round(s,2),sec=round(time.time()-a,1)); print(json.dumps(r),flush=True); log.write(json.dumps(r)+'\n'); log.flush()
            torch.save(dict(net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),step=st,args=vars(A)),out+'/last.tmp'); os.replace(out+'/last.tmp',out+'/last.pt'); t0=time.time(); sec=wait=0
        if A.stop and st>=A.stop: break
