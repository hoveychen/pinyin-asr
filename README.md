# pinyin-asr

A tiny (~4M parameters) Mandarin speech recognizer that outputs **toneless pinyin** instead of characters, and leaves understanding to an LLM. Work in progress.

小体积中文语音识别：模型只负责「听出音」，输出无声调拼音；同音字、断句和意图都交给后面的 LLM。

```
语音 → [约 4M 参数 Conformer + CTC] → "da kai ke ting de deng" → [LLM] → light|客厅|开
```

**状态：实验中。** 还没有量化和导出，权重暂未发布。

## 目前的结果

约 4.1M 参数，未量化。第三版在第二版上加了 41 小时合成语音（中英混说和短句），英文分别按音素和字母拼写各训一次，两者分不出高下，下面列字母版。第四版再加 131 小时真人随口对话（RAMC）。音节错误率，越低越好：

| 真人测试集 | 第一版（214 小时） | 第二版（815 小时） | 第三版（加合成语音） | 第四版（加真人对话） |
|---|---|---|---|---|
| AISHELL-1 | 4.09% | 4.92% | 4.54% | 4.18% |
| AISHELL-1 加噪 | 11.78% | 12.60% | 11.86% | 10.96% |
| AISHELL-3 新说话人 | 4.49% | 4.48% | 4.08% | 3.69% |
| THCHS-30（没训练过的语料） | 14.02% | 11.08% | 10.11% | 9.19% |
| THCHS-30 加噪 | 28.10% | 22.27% | 20.73% | 19.16% |
| Common Voice 新说话人 | 19.28% | 9.86% | 9.17% | 8.44% |
| ASCEND 真人随口对话（纯中文句，2 位说话人） | — | 41.1% | 41.1% | 20.9% |
| RAMC 真人随口对话（86 位说话人） | — | 43.0% | 41.8% | 21.8% |

**已知短板：真人随口说话仍然听不太懂（表中最后两行）。** 大识别模型在同样的录音上是 5.7%（ASCEND）和约 7%（RAMC）。训练时见过的口语句也错 18.5%，瓶颈可能在模型大小或训练量，还没有实验证实。朗读上的改善主要来自多训的步数，不是真人对话数据。真人随口夹英文时，第四版比第三版更差。

接上 LLM 后，语音指令的执行正确率（克隆声音合成的语音，**比真人录音容易**，不能当作真人成绩）：

| | Haiku 5.5：第二版 → 第三版 | Sonnet 5.6：第二版 → 第三版 |
|---|---|---|
| 75 条指令，纯中文 | 88.2% → 93.4% | 94.5% → 95.0% |
| 75 条指令，含英文 | 26.9% → 89.4% | 55.0% → 96.2% |
| 70 条新英文指令 | 13.8% → 72.3% | 53.8% → 88.6% |

第四版的指令成绩与第三版持平。

每版只训练了一个随机种子。详细数据、测法和没覆盖的地方见 [docs/more-data.md](docs/more-data.md)、[docs/synth-voice-test.md](docs/synth-voice-test.md)、[docs/synth-train.md](docs/synth-train.md)、[docs/spontaneous.md](docs/spontaneous.md)，原始评测结果在 [results/](results/)。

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

- 真人语音：AISHELL-1、AISHELL-3、Common Voice 中文 25.0、MagicData-RAMC（CC BY-NC-ND 4.0，非商用、禁止演绎，第四版使用）；测试另用 THCHS-30、ASCEND。噪声：MUSAN、DEMAND、RIRS_NOISES。本仓库不含任何录音，请按各自许可自行下载。
- 合成语音用 OmniVoice，其权重是非商用许可。前两版没有用它训练；第三、四版用了，权重若发布会标**非商用**。
- 英文读音主要来自 CMU Pronouncing Dictionary，词典外的由 LLM 标注。
- 本仓库的代码用 [MIT 许可](LICENSE)；它不覆盖模型权重和第三方数据。
