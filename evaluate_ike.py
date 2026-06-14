import csv
import os
import argparse
from transformers import GPT2Tokenizer, AutoTokenizer

tokenizer = None

def obtain_f1_and_em(a, b):
    global tokenizer
    a_words = tokenizer.encode(a, add_special_tokens=False)
    b_words = tokenizer.encode(b, add_special_tokens=False)
    if len(a_words) == 0 and len(b_words) == 0:
        return 1.0, 1
    if len(a_words) == 0 or len(b_words) == 0:
        return 0.0, 0

    em = 1 if a == b else 0
    k = len(a_words) * len(b_words)

    intersecting_words = []
    for word in a_words.copy():
        if word in b_words:
            a_words.remove(word)
            b_words.remove(word)
            intersecting_words.append(word)

    f1_score = (len(intersecting_words) * len(intersecting_words)) / float(k)
    return f1_score, em


def my_avg(a):
    if len(a) == 0:
        return 0
    else:
        return round(sum(a) * 100 / float(len(a)), 2)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate predictions from CSV file")
    parser.add_argument("--file", type=str, required=True, help="Path to result file")
    parser.add_argument("--model_name", type=str, default="gpt2", help="Model name for tokenizer")
    
    args = parser.parse_args()
    return args


def evaluate_predictions(csv_file_path, args):
    global tokenizer
    if 'gpt' in args.model_name.lower():
        tokenizer = GPT2Tokenizer.from_pretrained(args.model_name)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    reliability_f1_list = []
    reliability_em_list = []
    generalization_f1_list = []
    generalization_em_list = []
    locality_f1_list = []
    locality_em_list = []
    portability_f1_list = []
    portability_em_list = []

    with open(csv_file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            metric = row['metric']
            prediction = row['prediction']
            true_value = row['true']

            f1_score, em_score = obtain_f1_and_em(prediction, true_value)

            # 根据metric类型添加到对应的列表
            if metric == "reliability":
                reliability_f1_list.append(f1_score)
                reliability_em_list.append(em_score)
            elif metric == "generality":
                generalization_f1_list.append(f1_score)
                generalization_em_list.append(em_score)
            elif metric == "locality":
                locality_f1_list.append(f1_score)
                locality_em_list.append(em_score)
            elif metric == "portability":
                portability_f1_list.append(f1_score)
                portability_em_list.append(em_score)

    results = {
        'reliability': {
            'f1': my_avg(reliability_f1_list),
            'em': my_avg(reliability_em_list)
        },
        'generalization': {
            'f1': my_avg(generalization_f1_list),
            'em': my_avg(generalization_em_list)
        },
        'locality': {
            'f1': my_avg(locality_f1_list),
            'em': my_avg(locality_em_list)
        },
        'portability': {
            'f1': my_avg(portability_f1_list),
            'em': my_avg(portability_em_list)
        }
    }

    return results

def save_evaluation_results(results, output_file_path):
    with open(output_file_path, 'w', encoding='utf-8') as f:
        f.write("F1EM score\n")
        f.write("reliability_f1: %.6f   reliability_em: %.6f\n" % (results['reliability']['f1'],
                                                                   results['reliability']['em']))
        f.write("generalization_f1: %.6f   generalization_em: %.6f\n" % (results['generalization']['f1'],
                                                                         results['generalization']['em']))
        f.write("locality_f1: %.6f   locality_em: %.6f\n" % (results['locality']['f1'],
                                                             results['locality']['em']))
        f.write("portability_f1: %.6f   portability_em: %.6f\n" % (results['portability']['f1'],
                                                                   results['portability']['em']))

def print_results(results):
    print("\nF1EM score")
    print("reliability_f1: %.6f   reliability_em: %.6f" % (results['reliability']['f1'],
                                                           results['reliability']['em']))
    print("generalization_f1: %.6f   generalization_em: %.6f" % (results['generalization']['f1'],
                                                                 results['generalization']['em']))
    print("locality_f1: %.6f   locality_em: %.6f" % (results['locality']['f1'],
                                                     results['locality']['em']))
    print("portability_f1: %.6f   portability_em: %.6f" % (results['portability']['f1'],
                                                           results['portability']['em']))


if __name__ == '__main__':

    args = parse_args()

    print(f"Loading predictions from: {args.file}")
    print(f"Using tokenizer: {args.model_name}")

    results = evaluate_predictions(args.file, args)

    print_results(results)

    root_dir = os.path.dirname(os.path.abspath(__file__))
    basename=args.file.split("/")[-1].replace(".csv", ".txt")
    output_file_name = f'final_output/{args.model_name.split("/")[-1]}/ike/{basename}'
    output_file_path = os.path.join(root_dir, output_file_name)
    output_folder = os.path.dirname(output_file_path)
    os.makedirs(output_folder, exist_ok=True)

    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    save_evaluation_results(results, output_file_path)

    print(f"Results saved to: {output_file_path}")