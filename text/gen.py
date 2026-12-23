"""gen.py: 用 LLM 写训练文本素材 -> raw/<类>_<k>.txt, 每行一条。已有的跳过"""
import subprocess,json,os,sys
from concurrent.futures import ThreadPoolExecutor
SC=['居家控制和家电','手机应用和系统设置','打电话发消息约人','听歌追剧刷视频','学英语问单词翻译','办公室开会写文档','程序员工作聊天','出行导航打车订票','购物外卖快递','健身运动饮食','学校上课考试','游戏动漫','旅游酒店机场','天气日程提醒闹钟','跟朋友闲聊吐槽','数码产品和汽车','时尚美妆护肤','财经新闻职场','带孩子和宠物','医院看病健康']
R='只输出结果，每行一条，不要编号、不要解释、不要引号、不要标点。中文里的数字写成汉字，不要阿拉伯数字。彼此尽量不重复，句式要多样。'
P={}
for i,s in enumerate(SC):
    for v in range(3): P[f'mix_{i}_{v}']=f'写 120 条中国人日常口语里中英混说的话，场景：{s}。每条 4 到 18 个字，夹 1 到 2 个英文单词或短语（英文用真实常说的词，每条尽量用不同的词，尽量覆盖少见一点的词）。{["像对语音助手下的指令","像跟同事朋友说的话","疑问句、短句、半句话都要有"][v]}。英文单词用小写；按字母念的缩写用大写（如 PPT、USB）；其他情况不要大写。'+R
    P[f'zh_{i}']=f'写 150 条中国人对语音助手或对话机器人说的纯中文短话，场景：{s}。每条 2 到 10 个字，口语化，不能有英文。'+R
for i,s in enumerate(['同意、肯定、答应','拒绝、否定、制止','停止、暂停、取消、继续、下一个','催促、等待、应答、打招呼、告别','感叹、疑问、追问、没听清','单字和两字的命令动词（开、关、放、走、快、慢、停、播、打 等）','调节大小高低快慢亮暗冷热','数字、时间、方位、数量的短回答（用汉字）','家人称呼、常见事物名、地点名的一两字回答','对机器人说的控制短语']):
    for v in range(2): P[f'short_{i}_{v}']=f'写 150 条{"一到三" if v else "一到四"}个汉字的极短口语，类型：{s}。真人会单独说出口的话。'+R
for k,d in dict(app='手机应用、网站、软件、游戏的英文名',brand='品牌、公司、产品的英文名',tech='电脑、手机、互联网、编程常说的英文词',name='英文人名（名字，男女各半，常见到较少见）',artist='欧美歌手和乐队名',song='英文歌曲名（可多个词）',phrase='中国人常说的英文短语（两到四个词）',daily='食物、衣物、动物、颜色、日用品的英文词',city='外国城市和国家的英文名',movie='英文电影、剧集、游戏名').items():
    for v in range(2): P[f'en_{k}_{v}']=f'列出 200 个{d}{"，要比最常见的那批少见一些" if v else ""}。只用英文字母和空格，小写；按字母念的缩写用大写。每行一个，不要编号、不要解释、不要标点、不要重复。'
for k,d in dict(app='打开、关闭、下载、卸载、更新某个应用',name='给某个英文名的人打电话、发消息、约时间、转达事情',music='播放、搜索、切换某首歌或某位歌手',word='问某个英文单词的意思、拼写、读法、翻译、造句',thing='在日常聊天里提到某个英文词（品牌、技术、物品）').items(): P[f'tpl_{k}']=f'写 150 条中文口语句子模板，用途：{d}。英文词的位置写成 X，每条恰好一个 X，X 可以在句首、句中或句尾，除 X 外都是汉字，总长 3 到 14 个字。'+R
def go(k):
    fn=f'raw/{k}.txt'
    if os.path.exists(fn): return 0
    for _ in range(3):
        try:
            r=subprocess.run(['claude','-p','--model',sys.argv[1],'--safe-mode','--tools','','--no-session-persistence','--system-prompt','你是语料编写者。','--output-format','json'],input=P[k],capture_output=True,text=True,timeout=300); j=json.loads(r.stdout); t=j['result'].strip()
            if t.count('\n')>50: open(fn,'w').write(t+'\n'); return j['total_cost_usd']
        except Exception as e: err=repr(e)[:100]
    print('失败',k); return 0
ks=[k for k in P if k.startswith(sys.argv[2])]
with ThreadPoolExecutor(8) as ex: print(sys.argv[2],len(ks),'费用 %.2f'%sum(ex.map(go,ks)))
