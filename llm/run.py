import json,random,re,subprocess,sys,os,hashlib
from concurrent.futures import ThreadPoolExecutor
items=json.load(open('items.json')); os.makedirs('out',exist_ok=True)
from pypinyin.constants import PINYIN_DICT
from pypinyin import pinyin_dict
from pypinyin import lazy_pinyin
VALID=sorted({s for it in items for s in (x[:-1] for x in it['syl'])}|{lazy_pinyin(chr(c))[0] for c in range(0x4e00,0x9fa5) if re.fullmatch('[a-z]+',lazy_pinyin(chr(c))[0])})
VS=set(VALID)
INI=[('zh','z'),('ch','c'),('sh','s'),('n','l'),('f','h'),('r','l'),('b','p'),('d','t'),('g','k'),('j','q'),('zh','ch'),('z','c'),('j','zh'),('q','ch'),('x','sh'),('x','s'),('m','n')]
FIN=[('ing','in'),('eng','en'),('ang','an'),('ong','eng'),('uang','uan'),('iang','ian'),('uo','ou'),('e','uo'),('ie','ia'),('ei','ai'),('ui','ei'),('ao','ou'),('un','ong'),('i','ei'),('u','ou'),('an','en'),('a','ai')]
SEED=os.environ.get('SEED','')
def split(s):
    m=re.match('(zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?(.*)',s); return m.group(1) or '',m.group(2)
def conf(s):
    i,f=split(s); o=set()
    for a,b in INI:
        for x,y in((a,b),(b,a)):
            if i==x and y+f in VS:o.add(y+f)
    for a,b in FIN:
        for x,y in((a,b),(b,a)):
            if f==x and i+y in VS:o.add(i+y)
    o.discard(s); return sorted(o)
def corrupt(syl,p,r):
    """逐音节: p 的概率出音节错(65%易混/15%随机/12%漏/8%多); 另以 p 的概率声调错. 返回 [(hyp,tone,true|None,wrong)]"""
    out=[]
    for s in syl:
        b,t=s[:-1],s[-1]; q=r.random(); k=r.random(); tq=r.random(); tn=r.choice([x for x in '1234' if x!=t]); cc=conf(b); pick=r.random(); rnd=r.choice(VALID)
        if q<p:
            if k<.65: h=cc[int(pick*len(cc))] if cc else rnd
            elif k<.80: h=rnd
            elif k<.92: continue
            else: out.append((b,t,b,False)); out.append((rnd,tn,None,True)); continue
            out.append((h,tn if tq<p else t,b,True))
        else: out.append((b,tn if tq<p else t,b,False))
    return out
def render(it,cond):
    kind,p,cand=cond
    if kind=='hz': return it['hz']
    # 同一句、同一错误率: 带调/不带调/候选/上下文 共用同一组错误
    r=random.Random(hashlib.md5(f"{it['id']}|{p}{SEED}".encode()).hexdigest())
    c=corrupt(it['syl'],p,r) if p else [(s[:-1],s[-1],s[:-1],False) for s in it['syl']]
    r2=random.Random('cand'+it['id']+str(p)); o=[]
    for h,t,tr,w in c:
        x=h+(t if kind=='tone' else '')
        if cand:
            if w and tr:
                alt=tr if r2.random()<.7 else (conf(h) or [tr])[0]
                x=f'{h}/{alt}' if r2.random()<.8 else x
            elif w: x=f'({h})'
            elif r2.random()<.12 and conf(h): x=f'{h}/{r2.choice(conf(h))}' if r2.random()<.75 else f'{r2.choice(conf(h))}/{h}'.replace(h+'/',h+'/')
        o.append(x)
    return ' '.join(o)
IN={'hz':'输入是语音识别得到的汉字，没有标点。',
'tone':'输入是语音识别得到的拼音音节，数字1-5是声调，没有汉字、没有标点。',
'plain':'输入是语音识别得到的拼音音节，不带声调，没有汉字、没有标点。'}
ERR='识别可能有错：听混相近的音（zh/z、n/l、in/ing 等）、漏掉或多出音节、声调不准。请按最合理的意思理解。英文词也会被写成相近的拼音。'
CAND='写成 a/b 的音节表示识别器拿不准，前后两个都可能；写成 (a) 的表示可能是杂音。'
WOZ='''你是北京旅游助手的语义解析器。对每条用户的话，输出标注列表 acts，每个元素是 [动作,领域,槽位,值]。
动作：Inform（用户给出条件或信息）、Request（用户询问该项，值为空字符串）。
领域和槽位：
餐馆：名称 地址 电话 营业时间 推荐菜 人均消费 评分 周边景点 周边餐馆 周边酒店
景点：名称 地址 电话 门票 游玩时间 评分 周边景点 周边餐馆 周边酒店
酒店：名称 地址 电话 酒店类型 价格 评分 周边景点 周边餐馆 周边酒店 酒店设施-XX（XX 是设施名，如 酒店设施-叫醒服务，值为 是）
地铁/出租：出发地 目的地 出发地附近地铁站 目的地附近地铁站 车型 车牌
约定：请对方推荐某类场所 = Request 该领域 名称。问某地周边有什么餐馆 = Request 该地领域 周边餐馆。不标寒暄和感谢。值里的数字用阿拉伯数字，写法如 50-100元、4.5分以上、2小时 - 3小时、100-200元、免费。'''
CMD='''你是语音助手的指令解析器。对每条用户的话，输出一个字符串 act，字段用 | 分隔，没说的字段留空。可用指令：
light|房间|开或关  volume|大或小或数字  timer|分钟数  alarm|H:MM  cancel_alarm  ac|温度  next  prev  repeat  stop（停下/别放了）  cancel  confirm（同意）  deny（拒绝）
weather|城市|今天/明天/后天  call|联系人  message|联系人|内容  navigate|地点  music|歌手|歌名  open_app|应用名  close_app|应用名  setting|wifi或蓝牙|开或关  translate|要翻译的词  unknown
英文名字和英文词写成英文。数字用阿拉伯数字。'''
LIST='''
用户设备上的清单（说到人名、应用、歌曲、房间时优先从这里按读音匹配；清单里没有的也可能出现）：
联系人：张伟 张薇 陈思琪 陈思远 李志强 李志刚 刘宁 刘明 林晓峰 林晓芳 王老师 黄老师 妈妈 爸爸 外婆 外公 jack jason lisa linda kevin kelly tony tommy 赵敏 周凯
应用：微信 支付宝 抖音 淘宝 chrome excel word ppt photoshop youtube tiktok github spotify 相册 日历 地图 备忘录 钉钉
常听歌手和歌曲：周杰伦 稻香 晴天 陈奕迅 十年 邓紫棋 泡沫 光年之外 王菲 红豆 小星星 小幸运 孤勇者 taylor happy birthday 海阔天空
房间：客厅 卧室 厨房 书房 卫生间
'''
def prompt(st,cond,ctx):
    k,p,c=cond
    s=(WOZ if st=='woz' else CMD)+'\n'+IN[k]
    if k!='hz': s+=ERR
    if c: s+=CAND
    if ctx==2: s+=LIST
    elif ctx: s+='每条附有这句话之前的对话，仅供理解，只解析用户当前这句。'
    f='acts' if st=='woz' else 'act'
    return s+f'\n各条互不相关。只输出 JSON Lines，每条一行，不要代码块、不要解释：{{"id":"..","text":"还原出的汉字原话","{f}":..}}'
def call(model,sysp,user):
    if model=='ds':
        r=subprocess.run(['dsh','headless',sysp+'\n不要使用任何工具，直接回答。\n\n'+user],capture_output=True,text=True,timeout=600,cwd='/private/tmp'); return r.stdout,0
    r=subprocess.run(['claude','-p','--model',model,'--safe-mode','--tools','','--no-session-persistence','--system-prompt',sysp,'--output-format','json'],input=user,capture_output=True,text=True,timeout=600)
    j=json.loads(r.stdout); return j['result'],j['total_cost_usd']
def job(a):
    model,name,cond,ctx,st,bi,batch=a
    fn=f'out/{model}__{name}{SEED}__{st}{bi}.json'
    if os.path.exists(fn): return 0
    u=[]
    for it in batch:
        pre=''.join('\n  之前 '+x for x in it['ctx']) if ctx==1 else ''
        u.append(f"id={it['id']}{pre}\n  {'当前 ' if ctx==1 else ''}{render(it,cond)}")
    res={};cost=0
    for t in range(3):
        try: txt,c=call(model,prompt(st,cond,ctx),'\n'.join(u)); cost+=c
        except Exception as e: err=repr(e)[:200]; continue
        for l in txt.splitlines():
            try: j=json.loads(l.strip().rstrip(',')); res.setdefault(j['id'],j)
            except Exception: pass
        if all(it['id'] in res for it in batch): break
    miss=[it['id'] for it in batch if it['id'] not in res]
    if miss: print('MISSING',fn,miss,locals().get('err'))
    if not res: return cost
    json.dump(res,open(fn,'w'),ensure_ascii=False); return cost
C={'hz':(('hz',0,0),0),'tone0':(('tone',0,0),0),'plain0':(('plain',0,0),0)}
for p in(5,10,20):
    C[f'tone{p}']=(('tone',p/100,0),0); C[f'plain{p}']=(('plain',p/100,0),0)
    C[f'cand{p}']=(('plain',p/100,1),0); C[f'ctx{p}']=(('plain',p/100,0),1)
C['hzctx']=(('hz',0,0),1); C['ctx0']=(('plain',0,0),1)
for p in(0,5,10,20): C[f'list{p}']=(('plain',p/100,0),2)
if __name__=='__main__':
    model=sys.argv[1]; names=sys.argv[2].split(','); jobs=[]
    if '--show' in sys.argv:
        for n in names:
            for it in items[2:4]+items[125:127]: print(n,'|',render(it,C[n][0]))
        sys.exit()
    for n in names:
        cond,ctx=C[n]
        for st in('woz','cmd'):
            if (ctx==1 and st=='cmd') or (ctx==2 and st=='woz'): continue
            its=[x for x in items if x['set']==st]; random.Random(3).shuffle(its)
            for b in range(0,len(its),15): jobs.append((model,n,cond,ctx,st,b//15,its[b:b+15]))
    with ThreadPoolExecutor(int(os.environ.get("W","6"))) as ex: print('jobs',len(jobs),'cost',round(sum(ex.map(job,jobs)),3))
