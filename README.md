# Chinese-EthnicKEBench

面向中国少数民族语言的跨语言知识编辑（Cross-lingual Knowledge Editing）基准测试框架。

## 项目简介

近年来，大语言模型知识编辑（Knowledge Editing）技术受到广泛关注，其目标是在不重新训练整个模型的情况下，对模型内部知识进行快速修改。然而，现有研究主要集中于英语环境，对于中文及中国少数民族语言场景的研究仍十分有限。

本项目聚焦于：

* 中文 → 藏语
* 中文 → 维吾尔语
* 中文 → 哈萨克语
* 中文 → 蒙古语

等跨语言知识编辑任务，构建统一的数据集与评测框架，系统评估不同大语言模型在中国少数民族语言场景下的知识编辑能力。

---

## 研究问题

给定一条新知识：

> 亚特兰大火焰队的结束年份是1980年

希望模型能够根据更新后的知识回答目标语言问题：

> 亚特兰大火焰队于哪一年结束？

并同时满足：

* **Reliability（准确性）**
  编辑后的目标知识能够被正确回答；

* **Generalization（泛化性）**
  面对语义改写问题仍能保持正确；

* **Locality（局部性）**
  不影响无关知识；

* **Portability（可移植性）**
  能够推理与传播到相关知识。

---

## 数据集

本项目基于 ZSRE 数据集构建中-少数民族语言平行知识编辑数据集。

支持语言：

| 语言   | 代码 |
| ---- | -- |
| 中文   | zh |
| 藏语   | bo |
| 维吾尔语 | ug |
| 哈萨克语 | kk |
| 蒙古语  | mn |

一条数据样本格式为
```json
{
        "case_id": 0,
        "en": {
            "case_id": 0,
            "subject": "IAAF Combined Events Challenge",
            "src": "When was the inception of IAAF Combined Events Challenge?",
            "rephrase": "When was the IAAF Combined Events Challenge launched?",
            "alt": "2006",
            "loc": "What is the title of the last episode of SpongeBob?",
            "loc_ans": "The String",
            "port": "What type of sports event is the IAAF Combined Events Challenge, which was established in 2006?",
            "port_ans": "Athletics"
        },
        "zh": {
            "case_id": 0,
            "subject": "国际田联综合项目挑战赛",
            "src": "国际田联综合项目挑战赛是何时创立的？",
            "rephrase": "国际田联综合项目挑战赛是在哪一年启动的？",
            "alt": "2006",
            "loc": "海绵宝宝最后一集的标题是什么？",
            "loc_ans": "字符串",
            "port": "国际田联综合项目挑战赛是什么类型的体育赛事，成立于2006年？",
            "port_ans": "田径",
            "new_fact": "国际田联综合项目挑战赛是2006年创立的。"
        },
        "bo": {
            "case_id": 0,
            "subject": "རྒྱལ་སྤྱིའི་མཆོང་རྒྱུག་འཕེན་གསུམ་མཉམ་འབྲེལ་ལྷན་ཚོགས་ཀྱི་ཕྱོགས་བསྡུས་རྣམ་གྲངས་འགྲན་བསྡུར།",
            "src": "རྒྱལ་སྤྱིའི་མཆོང་རྒྱུག་འཕེན་གསུམ་མཉམ་འབྲེལ་ལྷན་ཚོགས་ཀྱི་ཕྱོགས་བསྡུས་རྣམ་གྲངས་འགྲན་བསྡུར་ནམ་ཞིག་ལ་བཙུགས་པ་རེད།",
            "rephrase": "རྒྱལ་སྤྱིའི་མཆོང་རྒྱུག་འཕེན་གསུམ་མཉམ་འབྲེལ་ལྷན་ཚོགས་ཀྱི་ཕྱོགས་བསྡུས་རྣམ་གྲངས་འགྲན་བསྡུར་ལོ་གང་ཞིག་ལ་འགོ་བརྩམས་པ་རེད།",
            "alt": "2006",
            "loc": "མཚོ་བལ་བྱིས་པའི་མཇུག་མཐའི་ལེ་ཚན་གྱི་ཁ་བྱང་ནི་ཅི་རེད།",
            "loc_ans": "ཡིག་རྟགས་ཚིག་ཐུང",
            "port": "རྒྱལ་སྤྱིའི་མཆོང་རྒྱུག་འཕེན་གསུམ་མཉམ་འབྲེལ་ལྷན་ཚོགས་ཀྱི་ཕྱོགས་བསྡུས་རྣམ་གྲངས་འགྲན་བསྡུར་ནི་ལུས་རྩལ་འགྲན་བསྡུར་གྱི་རྣམ་པ་གང་ཞིག་ཡིན་པ་དང་།2006ལོར་བཙུགས་པ་ཨི་ཡིན།",
            "port_ans": "མཆོང་རྒྱུག་འཕེན་གསུམ"
        }
    }
```

---

## 方法

### 基线方法：ROME、FT、LoRA

基于easyEdit知识编辑框架实现

运行基线方法：

```bash
python run_zsre.py \
  --editing_method LoRA \
  --hparams_dir ./hparams/LoRA/bloomz-7b1-mt \
  --data_dir zsRE/zsre_test_ \
  --lang1 zh \
  --lang2 bo

```

测试基线方法编辑效果

```bash
python evaluate_baseline.py \
--file ./final_result/zhbo/qwen2.5-7b/LoRA/LoRA_ds0_zhbo.json \
--model_name /root/autodl-fs/models/bloomz-7b1-mt
```


### 基于上下文学习：IKE

运行IKE方法：

0-shot：

```bash
python ikea2.py --lang1 zh --lang2 bo --testdata zsre --model_name /root/autodl-fs/models/qwen2.5-7b --pbase
```

few-shot:

```
python ikea2.py --lang1 zh --lang2 bo --testdata zsre --model_name /root/autodl-fs/models/qwen2.5-7b --num_icl 4
```

测试IKE方法编辑效果

```bash
python evaluate_ike.py --file ./final_result/qwen2.5-7b/ike/ds3000/ike_ds3000_demo4_zsre_zhbo.csv --model_name /root/autodl-fs/models/qwen2.5-7b
```

---


## 项目结构

```text
.
├── data/
│   ├── zsre/
│   └── prompts/
│
├── easyedit/
├── ikea.py
├── evaluate_ike.py
├── run_zsre.py
├── evaluate_baseline.py
├── hparams/
│   ├── FT/
    ├── LoRA/
│   └── ROME/
├── final_output/
├── final_result/
|
└── README.md
```

---

## 初步发现

1. 不同模型在少数民族语言知识编辑任务上的表现差异显著；
2. 增加 In-Context 示例数量并不一定带来明显收益；
3. Prompt 模板设计会影响知识编辑效果；
4. 中国少数民族语言普遍面临 tokenizer fertility 较高的问题，导致知识编辑成本增加；
5. 当前主流知识编辑方法在少数民族语言场景仍存在较大提升空间。


---

## Citation

如果本项目对您的研究有所帮助，欢迎引用相关论文或仓库。

---

## Acknowledgement

本项目参考了以下工作：

* ZSRE
* ROME
* IKE
* EasyEdit

感谢上述工作的开源贡献。
