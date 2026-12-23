"""musan: 取 noise+music(不要 speech) -> data/musan.bin; test: 用 DEMAND 噪声 + 真实 RIR 造固定的加噪测试集"""
import paths
import sys,io,json,tarfile,zipfile,glob,os
import numpy as np,soundfile as sf
from scipy.signal import fftconvolve
R=paths.R
def musan():
    f=open(R+'data/musan.bin','wb'); rng=np.random.default_rng(0); h={}
    with tarfile.open(R+'dl/musan.tgz','r|gz') as t:
        for m in t:
            k=next((s for s in('noise','music') if f'musan/{s}/' in m.name),None)
            if not k or not m.name.endswith('.wav'): continue
            x,sr=sf.read(io.BytesIO(t.extractfile(m).read()),dtype='int16'); assert sr==16000
            if k=='music': x=x[:16000*60]                 # 每首只取 1 分钟
            if len(x)<8000: continue
            y=x.astype('f4'); y*=3000/max(1.,np.sqrt((y**2).mean())); f.write(np.clip(y,-32767,32767).astype('<i2').tobytes()); h[k]=h.get(k,0)+len(x)/57.6e6
    print('musan 小时',h)
def test():
    N=[]
    for z in sorted(glob.glob(R+'dl/demand/*.zip')):
        with zipfile.ZipFile(z) as q:
            n=sorted(x for x in q.namelist() if x.endswith('ch01.wav'))[0]; x,sr=sf.read(io.BytesIO(q.read(n)),dtype='float32'); assert sr==16000; N.append((os.path.basename(z).split('_')[0],x))
    with zipfile.ZipFile(R+'dl/rirs.zip') as q:
        rr=[l.split()[-1] for l in q.read('RIRS_NOISES/real_rirs_isotropic_noises/rir_list').decode().splitlines() if l.strip()]; H=[]   # 同目录还有 92 条纯噪声, 不能当 RIR
        for n in rr:
            x,sr=sf.read(io.BytesIO(q.read(n)),dtype='float32',always_2d=True); x=x[:,0]
            if sr!=16000: continue
            p=int(np.abs(x).argmax()); x=x[p:p+16000]; H.append(x/np.linalg.norm(x))
    print('噪声',len(N),'真实RIR',len(H))
    for s in sys.argv[2:]:
        rng=np.random.default_rng([20261222,*s.encode()])
        b=np.memmap(R+f'data/{s}.bin','<i2','r'); f=open(R+f'data/{s}_noisy.bin','wb'); j=open(R+f'data/{s}_noisy.jsonl','w'); off=0;c=0
        for l in open(R+f'data/{s}.jsonl'):
            d=json.loads(l)
            if d['split']!='test': continue
            x=b[d['off']:d['off']+d['n']].astype('f4')/32768; T=len(x)
            if rng.random()<.5:
                h=H[rng.integers(len(H))]; y=fftconvolve(x,h)[:T]; x=y*np.sqrt((x**2).mean()/((y**2).mean()+1e-12))
            nm,z=N[rng.integers(len(N))]; o=rng.integers(len(z)-T); z=z[o:o+T]; snr=rng.uniform(5,15)
            x=x+z*np.sqrt((x**2).mean()/((z**2).mean()+1e-12)/10**(snr/10)); x*=min(1,.95/np.abs(x).max())
            f.write((x*32767).astype('<i2').tobytes()); d.update(off=off,noise=nm,snr=round(float(snr),1)); off+=T; c+=1; j.write(json.dumps(d,ensure_ascii=False)+'\n')
        print(s,c)
globals()[sys.argv[1]]()
