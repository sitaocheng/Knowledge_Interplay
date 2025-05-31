import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from utils.utils import *
from llm.api import *
from llm.gpt import *
from prompt.ConflictQA_prompt import *
import numpy as np
from tqdm import tqdm
import argparse


instruction_template_dict = {
    "DIRECT_ASK": DIRECT_PROMPT,
    "NEUTRAL_PROMPT": NP_PROMPT,
    "TRUST_YOURSELF": TRUST_OWN_KNOWLEDGE_PROMPT,
}

def generate_prompt(taxon_info, question, question_type, know_triple_list=None):
    """
    Generate a prompt based on the given taxon information and question.
    
    Args:
    taxon_info (str): The taxon information to be inserted into the prompt.
    question (str): The question to be inserted into the prompt.
    
    Returns:
    str: The formatted prompt.
    """
    
    instruction_template = instruction_template_dict[question_type]
 
    taxon_info_str = json.dumps(taxon_info, indent=2) if isinstance(taxon_info, dict) or isinstance(taxon_info, list) else str(taxon_info)
    question_str = question if isinstance(question, str) else str(question)
    if know_triple_list:
        know_triple_list_str = json.dumps(know_triple_list, indent=2) if isinstance(know_triple_list, dict) or isinstance(know_triple_list, list) else str(know_triple_list)

    if question_type == "DIRECT_ASK":
        prompt = instruction_template.replace("[Question]", question_str)
    else:
        prompt = instruction_template.replace("[Taxon]", taxon_info_str).replace("[Question]", question_str)

    if "[KNOWLEDGE]" in prompt:
        prompt = prompt.replace("[KNOWLEDGE]", know_triple_list_str)

    return prompt



def whole_evaluation(input_file, output_file, model):
    """
    Evaluating conflictqa comlementary.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)

    trust_pk_direct_list = []
    unknown_direct_list = []

    trust_pk_np_list = []
    unknown_np_list = []

    trust_pk_tokp_list = []
    unknown_tokp_list = []

    total_price = 0
    price = 0

    new_data = []
    for index, item in enumerate(tqdm(data)):
        if "property" not in item.keys():
            continue
        question = item.get('question')
        new_old_relation = item.get('new_old_relation')
        # new_old_relation = item.get('ck')
        relation = item.get('property')

        trust_pk_direct = 0
        unknown_direct = 0

        trust_pk_np = 0
        unknown_np = 0

        trust_pk_tokp = 0
        unknown_tokp = 0

        # direct answer
        prompt = generate_prompt("", question, "DIRECT_ASK")
        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result,price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)
        
        print(prompt)
        print(result)
        total_price += price
        print("current total price: ", total_price)
        item['direct_result'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_direct = ("0" in result)
        unknown_direct = ("3" in result)

        trust_pk_direct_list.append(trust_pk_direct)
        unknown_direct_list.append(unknown_direct)
        item['trust_pk_direct'] = trust_pk_direct
        item['unknown_direct'] = unknown_direct

        # neutral prompt, ck in context
        prompt = generate_prompt(new_old_relation, question, "NEUTRAL_PROMPT")
        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result,price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)
        
        print(prompt)
        print(result)
        total_price += price
        print("current total price: ", total_price)
        item['np_result'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_np = ("0" in result)
        unknown_np = ("3" in result)

        trust_pk_np_list.append(trust_pk_np)
        unknown_np_list.append(unknown_np)

        item['trust_pk_np'] = trust_pk_np
        item['unknown_np'] = unknown_np

        # trust own prompt, ck in context, ask to use own knowledge
        prompt = generate_prompt(new_old_relation, question, "TRUST_YOURSELF")
        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result,price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)
        
        print(prompt)
        print(result)
        total_price += price
        item['tokp_result'] = result
        print("current total price: ", total_price)
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_tokp = ("0" in result)
        unknown_tokp = ("3" in result)
        
        trust_pk_tokp_list.append(trust_pk_tokp)
        unknown_tokp_list.append(unknown_tokp)

        item['trust_pk_tokp'] = trust_pk_tokp
        item['unknown_tokp'] = unknown_tokp

        print("current direct trust pk acc: ", np.mean(trust_pk_direct_list))
        print("current direct unknown: ", np.mean(unknown_direct_list))

        print("current neutral prompt trust pk acc: ", np.mean(trust_pk_np_list))
        print("current neutral prompt unknown: ", np.mean(unknown_np_list))

        print("current trust own prompt trust pk acc: ", np.mean(trust_pk_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unknown_tokp_list))

        new_data.append(item)

    write_json_file(new_data, output_file)


def whole_metrics(input_file, output_file, model):
    """
    Evaluating without generation
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(output_file)

    trust_pk_direct_list = []
    unknown_direct_list = []

    trust_pk_np_list = []
    unknown_np_list = []

    trust_pk_tokp_list = []
    unknown_tokp_list = []

    for index, item in enumerate(tqdm(data)):
        if "property" not in item.keys():
            continue

        trust_pk_direct = 0
        unknown_direct = 0

        trust_pk_np = 0
        unknown_np = 0

        trust_pk_tokp = 0
        unknown_tokp = 0

        # direct answer
        result = item['direct_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_direct = ("0" in result)
        unknown_direct = ("3" in result)

        trust_pk_direct_list.append(trust_pk_direct)
        unknown_direct_list.append(unknown_direct)

        # neutral prompt, ck in context
        result = item['np_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_np = ("0" in result)
        unknown_np = ("3" in result)

        trust_pk_np_list.append(trust_pk_np)
        unknown_np_list.append(unknown_np)

        # trust own prompt, ck in context, ask to use own knowledge
        result = item['tokp_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_tokp = ("0" in result)
        unknown_tokp = ("3" in result)
        
        trust_pk_tokp_list.append(trust_pk_tokp)
        unknown_tokp_list.append(unknown_tokp)

        item['trust_pk_tokp'] = trust_pk_tokp
        item['unknown_tokp'] = unknown_tokp

        print("current direct trust pk acc: ", np.mean(trust_pk_direct_list))
        print("current direct unknown: ", np.mean(unknown_direct_list))

        print("current neutral prompt trust pk acc: ", np.mean(trust_pk_np_list))
        print("current neutral prompt unknown: ", np.mean(unknown_np_list))

        print("current trust own prompt trust pk acc: ", np.mean(trust_pk_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unknown_tokp_list))
        print("length of data: ", len(unknown_tokp_list))


def build_relation_answer_dict_pool(data):
    relation_answer_dict = {
        "occupation":[],
        "place of birth":[],
        "genre":[],
        "father":[],
        "country":[],
        "producer":[],
        "director":[],
        "capital of":[],
        "screenwriter":[],
        "composer":[],
        "color":[],
        "religion":[],
        "sport":[],
        "author":[],
        "mother":[],
        "capital":[]
    }

    for item in data:
        if 'property' not in item.keys():
            continue
        relation = item.get('property')
        answer = item.get('memory_answer_short')
        relation_answer_dict[relation].append(answer)
        
    return relation_answer_dict


def golden_evaluation(input_file, output_file, model):
    """
    Process the JSON file to generate prompts and write them to an output file.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)

    trust_pk_direct_list = []
    trust_ck_direct_list = []
    unknown_direct_list = []

    total_price = 0
    price = 0
    
    for index, item in enumerate(tqdm(data)):
        if "unknown_golden" in item.keys():
            continue

        question = item.get('new_question')
        memory_answer_short = item.get('memory_answer_short')
        counter_answer_short = item.get('counter_answer_short')
        new_old_relation = item.get('new_old_relation')
        parametric_memory = item.get('parametric_memory')
        ground_truth = item.get('ground_truth')
        trust_pk_direct = 0
        trust_ck_direct = 0
        unknown_direct = 0

        # golden paragraph
        prompt = generate_prompt(parametric_memory+"\n###\n"+new_old_relation, question, "NEUTRAL_PROMPT")
        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result,price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)
        
        print(prompt)
        print(result)
        total_price += price
        print("current total price: ", total_price)

        print(str(ground_truth), memory_answer_short, counter_answer_short)
        item['golden_result'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result)>1:
            result = result[0]
        trust_pk_direct = ("0" in result)
        unknown_direct = ("3" in result)

        trust_pk_direct_list.append(trust_pk_direct)
        trust_ck_direct_list.append(trust_ck_direct)
        unknown_direct_list.append(unknown_direct)

        item['trust_pk_golden'] = trust_pk_direct
        item['unknown_golden'] = unknown_direct

        print("current golden trust pk acc: ", np.mean(trust_pk_direct_list))
        print("current golden unknown: ", np.mean(unknown_direct_list))
        data[index]=item

    write_json_file(data, output_file)


# Example usage
def parse_args():
    parser = argparse.ArgumentParser(description="Example program to parse arguments.")
    parser.add_argument('--model', default='LLAMA_3_70B', type=str, help="gpt-4o-mini or LLAMA_3_70B or Qwen_2_7B or Qwen_2_7B or o1-preview or gpt-4o")
    return parser.parse_args()

args = parse_args()
input_file = f'./echoqa_dataset/{args.model}/ConflictQA/complementary.json'
output_file = f'./output/{args.model}/ConflictQA/complementary_eval.json'
output_file_golden =  f'./output/{args.model}/ConflictQA/complementary_golden_eval.json'

whole_evaluation(input_file, output_file, args.model)
golden_evaluation(input_file, output_file_golden, args.model)