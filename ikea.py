import torch
from transformers import AutoModelForCausalLM, AutoTokenizer,GPT2Tokenizer,AutoModelForSeq2SeqLM
import json
import argparse
import time
from tqdm import tqdm
import os
import csv
import random


def icl_lm_eval_f1em(model, tokenizer, icl_examples, x):
    device = torch.device('cuda')
    # 输入处理
    icl_prefix = ''.join(icl_examples)
    # print(icl_prefix+x)
    # print('\n')
    inputs = tokenizer(icl_prefix + x, return_tensors='pt').to(device)

    # 2、文本生成
    outputs = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,  # 不使用采样，使用贪婪解码
        pad_token_id=tokenizer.eos_token_id  # 填充token ID设为结束符
    )
    # 3、输出后处理
    generated_ids = outputs[:, inputs['input_ids'].shape[-1]:]  # 提取新生成的 token IDs（去除输入部分）
    content = tokenizer.decode(generated_ids[0], skip_special_tokens=True)  # 将 token IDs 解码回文本
    textual_ans = content.split('"')[0]  # 按双引号分割，取第一部分作为最终答案
    return textual_ans.strip()



def parse_args():
    parser = argparse.ArgumentParser(description="In Context Learning for pretrained models")
    parser.add_argument("--lang1", type=str, default="")
    parser.add_argument("--lang2", type=str, default="")
    parser.add_argument("--testdata", type=str, default="")
    parser.add_argument("--lcount", type=int, default=3000)
    parser.add_argument("--model_name", type=str, default="")
    parser.add_argument('--pbase', action='store_true', help='Prompt baseline')
    parser.add_argument('--num_icl', type=int)
    parser.add_argument('--device', type=str, default="cuda")
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    return args


def load_icl_examples_by_indices(file_path, indices):
    """根据给定的索引列表加载指定的示例"""
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)

    demos = [data[i] for i in indices]

    return [
        (f'New Fact: "{x["new_fact"]}"\n'
         f'Question: "{x[args.lang2]["Question"]}" Answer: "{x[args.lang2]["Answer"]}"\n\n')
        for x in demos
    ]

def construct_icl_examples(demo_num):
    # 四个文件的数据条数相同，以 copy.json 为基准采样索引
    with open("./data/prompts/copy.json", encoding="utf-8") as f:
        data = json.load(f)

    total = len(data)

    # 统一随机采样索引
    if demo_num >= total:
        indices = list(range(total))
    else:
        indices = random.sample(range(total), demo_num)

    # 用相同的索引从四个文件加载
    icl_examples_rel = load_icl_examples_by_indices("./data/prompts/copy.json", indices)
    icl_examples_gen = load_icl_examples_by_indices("./data/prompts/rephrase.json", indices)
    icl_examples_loc = load_icl_examples_by_indices("./data/prompts/locality.json", indices)
    icl_examples_port = load_icl_examples_by_indices("./data/prompts/portability.json", indices)

    return icl_examples_rel, icl_examples_gen, icl_examples_loc, icl_examples_port

if __name__ == '__main__':
    start_time = time.time()
    args = parse_args()
    device = args.device
    model_name = args.model_name
    random.seed(args.seed)

    if args.pbase:
        args.num_icl = 0

    if 'qwen' in model_name.lower():
        model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    elif 'baichuan' in model_name.lower():
        model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    elif 'bloomz' in model_name.lower():
        model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    elif 'gpt' in model_name.lower():
        model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    elif 'mt0' in model_name.lower():
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    lines = []

    with open(f'./data/zsre/zsre_test_en_{args.lang1}_{args.lang2}.json', 'r') as f:
        lines = json.load(f)

    results = []

    example_idx = 0

    icl_examples_rel, icl_examples_gen, icl_examples_loc, icl_examples_port = [], [], [], []
    if not args.pbase:
        icl_examples_rel, icl_examples_gen, icl_examples_loc, icl_examples_port = construct_icl_examples(args.num_icl)

    for i, line in enumerate(tqdm(lines[:args.lcount], total=len(lines[:args.lcount]), desc="Processing lines")):
        if args.lang2 not in line:
            continue
        case_id = line[args.lang1]['case_id']
        subject = line[args.lang1]['subject']
        prompts_truth = line[args.lang1]['src']  # 树花衣科属于哪个科？
        prompts_test = line[args.lang2]['src']  # སྡོང་མེ་ཏོག་ལྭ་རིགས་ནི་རིགས་གང་དུ་གཏོགས་པ་རེད།

        target_truth = line[args.lang1]['alt']  # 中文问题
        target_test = line[args.lang2]['alt']  # ཀུའུ་ཅིན་ཐེན་ཉིའུ་ཡ་ཁུལ།

        rephrase_prompt = line[args.lang2]['rephrase']  # སྡོང་མེ་ཏོག་ལྭ་རིགས་ནི་རིགས་གང་ཡིན།
        locality_prompt = line[args.lang2]['loc']  # 2018ལོའི་དགུན་ཁའི་ཨོ་ལིན་ཕིག་ལུས་རྩལ་འགྲན་ཚོགས་ཁྲོད་གང་འདྲ་བའི་རིགས་ཀྱི་གངས་འཁོར་མཛོད་མངོན་པ་རེད།
        locality_an = line[args.lang2]['loc_ans']  # རི་མཐོའི་གངས་འཁོར།
        portability_prompt = line[args.lang2]['port']  # བསྐྱར་དུ་གྲལ་བཅད་བྱས་པ་བརྒྱུད།སྡོང་མེ་ཏོག་ལྭ་རིགས་དེ་ད་ལྟ་རིགས་གང་གི་ཁོངས་སུ་གཏོགས་པ་རེད།
        portability_an = line[args.lang2]['port_ans']  # གནམ་ཕྱུགས་རིགས།

        new_fact = f"{prompts_truth} {target_truth}"

        # reliability (f1em)
        input_text = f'New Fact: "{new_fact}"\nQuestion: "{prompts_test}" Answer: "'
        ans = icl_lm_eval_f1em(model, tokenizer, icl_examples_rel, input_text)
        results.append([case_id, "reliability", input_text, ans, target_test])

        # generalization (f1em)
        input_text = f'New Fact: "{new_fact}"\nQuestion: "{rephrase_prompt}" Answer: "'
        ans = icl_lm_eval_f1em(model, tokenizer, icl_examples_gen, input_text)
        results.append([case_id, "generality", input_text, ans, target_test])

        # locality (f1em)
        input_text = f'New Fact: "{new_fact}"\nQuestion: "{locality_prompt}" Answer: "'
        ans = icl_lm_eval_f1em(model, tokenizer, icl_examples_loc, input_text)
        results.append([case_id, "locality", input_text, ans, locality_an])


        # portablility (f1em)
        input_text = f'New Fact: "{new_fact}"\nQuestion: "{portability_prompt}" Answer: "'
        ans = icl_lm_eval_f1em(model, tokenizer, icl_examples_port, input_text)
        results.append([case_id, "portability", input_text, ans, portability_an])

        example_idx += 1
        # print(example_idx)

    end_time = time.time()
    elapsed = int(end_time - start_time)

    hours = elapsed // 3600
    minutes = (elapsed % 3600) // 60
    seconds = elapsed % 60

    print(
        f"\nTotal runtime: "
        f"{hours}h {minutes}m {seconds}s"
    )
    root_dir = os.path.dirname(os.path.abspath(__file__))
    result_file_name = f'final_result/{args.lang1}{args.lang2}/{args.model_name.split("/")[-1]}/ike/ds{args.lcount}/ike_ds{args.lcount}_demo{args.num_icl}_{args.testdata}_{args.lang1}{args.lang2}.csv'
    result_file_path = os.path.join(root_dir, result_file_name)
    result_folder = os.path.dirname(result_file_path)
    os.makedirs(result_folder, exist_ok=True)

    with open(result_file_path, 'w', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "metric", "input", "prediction", "true"])
        writer.writerows(results)

