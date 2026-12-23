"""路径配置。默认数据根目录是仓库根目录, 可用环境变量覆盖"""
import os,sys
R=os.path.join(os.environ.get('PYASR_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'')
OMNI=os.environ.get('OMNIVOICE_MODEL','k2-fsa/OmniVoice'); QWEN=os.environ.get('QWEN_ASR_MODEL','Qwen/Qwen3-ASR-1.7B')
if os.path.isdir(R+'pylib'): sys.path.insert(0,R+'pylib')
