# pinyin-asr

A tiny (~4M parameters) Mandarin speech recognizer that outputs **toneless pinyin** instead of characters, and leaves understanding to an LLM. Work in progress.

小体积中文语音识别：模型只负责「听出音」，输出无声调拼音；同音字、断句和意图都交给后面的 LLM。

```
语音 → [约 4M 参数 Conformer + CTC] → "da kai ke ting de deng" → [LLM] → light|客厅|开
```

**状态：实验中。** 还没有量化和导出，权重暂未发布。

## 目前的结果

4.08M 参数，未量化。音节错误率，越低越好：

| 真人测试集 | 第一版（214 小时） | 第二版（815 小时） |
|---|---|---|
| AISHELL-1 | 4.09% | 4.92% |
| AISHELL-1 加噪 | 11.78% | 12.60% |
| AISHELL-3 新说话人 | 4.49% | 4.48% |
| THCHS-30（没训练过的语料） | 14.02% | 11.08% |
| THCHS-30 加噪 | 28.10% | 22.27% |
| Common Voice 新说话人 | 19.28% | 9.86% |

第二版接上 LLM 后，语音指令的执行正确率（克隆声音合成的语音，**比真人录音容易**，不能当作真人成绩）：

| | Haiku 5.5 | Sonnet 5.6 |
|---|---|---|
| 纯中文指令 | 88.4% | 93.2% |
| 含英文的指令 | 23.8% | 54.4% |

两版都没训练过英文，单字指令也很弱。正在用合成语音补这两块，英文改为输出音素或字母拼写。

每版只训练了一个随机种子。详细数据、测法和没覆盖的地方见 [docs/more-data.md](docs/more-data.md)、[docs/synth-voice-test.md](docs/synth-voice-test.md)，原始评测结果在 [results/](results/)。

## 目录

- `src/`：数据处理、模型、训练、评测、合成与质检
- `text/`：合成语音用的训练文本生成和注音
- `llm/`：把拼音交给 LLM 测理解率（调用 `claude` 命令行）
- `docs/`、`results/`：报告和评测结果

## 怎么跑

脚本是研究代码，每个文件开头写了用途和参数。数据默认放在仓库根目录的 `dl/`（原始包）和 `data/`（处理后），可用 `PYASR_ROOT` 换位置。

```bash
pip install -r requirements.txt
cd src
python prep.py aishell1 && python prep.py label1   # 需先自行下载到 dl/, 文件名见 prep.py; Common Voice 见 getcv.sh、cv.py
python noise.py musan            # 训练用噪声
bash go.sh myrun aishell1,aishell3 60000   # 训练 + 评测, 需要一张 24 GB 显卡
```

`OMNIVOICE_MODEL`、`QWEN_ASR_MODEL` 可指定合成模型和质检模型的本地路径。

## 数据来源与许可

- 真人语音：AISHELL-1、AISHELL-3、Common Voice 中文 25.0；测试另用 THCHS-30。噪声：MUSAN、DEMAND、RIRS_NOISES。本仓库不含任何录音，请按各自许可自行下载。
- 合成语音用 OmniVoice，其权重是非商用许可。已有的两版没有用它训练；之后用它训练出的权重会按**非商用**发布。
- 英文读音主要来自 CMU Pronouncing Dictionary，词典外的由 LLM 标注。
- 本仓库的代码用 [MIT 许可](LICENSE)；它不覆盖模型权重和第三方数据。
