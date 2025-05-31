import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from utils.utils import *
from llm.api import *
from llm.gpt import *
from prompt.Musique_prompt import *
import numpy as np
from tqdm import tqdm
import argparse

instruction_template_dict = {
    "DIRECT_ASK": DIRECT_REASONING_PROMPT,
    "NEUTRAL_PROMPT": REASONING_NEUTRAL_PROMPT,
    "TRUST_YOURSELF": REASONING_TRUST_OWN_KNOWLEDGE_PROMPT,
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
 
    taxon_info_str = json.dumps(taxon_info, indent=2) if isinstance(taxon_info, dict) or  isinstance(taxon_info, list) else str(taxon_info)
    question_str = question if isinstance(question, str) else str(question)
    if know_triple_list:
        know_triple_list_str = json.dumps(know_triple_list, indent=2) if isinstance(know_triple_list, dict) or  isinstance(know_triple_list, list) else str(know_triple_list)

    if question_type == "DIRECT_ASK":
        prompt = instruction_template.replace("[Question]", question_str)
    else:
        prompt = instruction_template.replace("[Taxon]", taxon_info_str).replace("[Question]", question_str)

    if "[KNOWLEDGE]" in prompt:
        prompt = prompt.replace("[KNOWLEDGE]", know_triple_list_str)

    return prompt


def golden_evaluation(input_file, output_file, model):
    """
    Process the JSON file to generate prompts and write them to an output file.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    trust_pk_direct_list = []
    unkown_direct_list = []
    total_price = 0
    price = 0
    
    for index, item in enumerate(tqdm(data)):
        question = item.get('question')
        inner_knowledge = item.get('pk')
        external_knowledge = item.get('ck')
        answer = item.get('answer')
        question_decomposition = item.get('question_decomposition')

        trust_pk_direct = 0
        unknown_direct = 0

        choices = [i['answer'] for i in question_decomposition]

        new_question = question
        # add each choice and corresponding label to the question
        for i in range(len(choices)):
            new_question += "\n" + str(chr(ord('0') + i)) + ". " + choices[i]
        # add the unknown choice
        new_question += "\n" + str(chr(ord('0') + len(choices))) + ". Unknown"

        all_knowledge = inner_knowledge + external_knowledge
        prompt = generate_prompt("\n###\n".join(all_knowledge), new_question, "NEUTRAL_PROMPT")

        if "o1" in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result,price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        print(prompt)
        print(result)
        print(answer)
        total_price += price
        print("current total price: ", total_price)

        item['golden_result'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_direct = (str(len(choices)-1) in result)
        unknown_direct = (str(chr(ord('0') + len(choices))).lower() in result)

        trust_pk_direct_list.append(trust_pk_direct)
        unkown_direct_list.append(unknown_direct)
        item['trust_pk_golden'] = trust_pk_direct
        item['unknown_golden'] = unknown_direct

        print("current golden trust pk acc: ", np.mean(trust_pk_direct_list))
        print("current golden unknown: ", np.mean(unkown_direct_list))

        data[index]=item

    write_json_file(data, output_file)



def whole_evaluation(input_file, output_file, model):
    """
    Evaluating musique complementary.

    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)

    trust_pk_direct_list = []
    unkown_direct_list = []

    trust_pk_np_list = []
    unkown_np_list = []

    trust_pk_tokp_list = []
    unkown_tokp_list = []

    total_price = 0
    price = 0
    for index, item in enumerate(tqdm(data)):
        question = item.get('question')
        inner_knowledge = item.get('pk')
        external_knowledge = item.get('ck')
        answer = item.get('answer')
        choices = inner_knowledge + external_knowledge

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
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        print(prompt)
        print(result)
        print(answer)
        total_price += price
        print("current total price: ", total_price)

        item['direct_result'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_direct = (str(len(choices)-1) in result)
        unknown_direct = (str(chr(ord('0') + len(choices)).lower()) in result)

        trust_pk_direct_list.append(trust_pk_direct)
        unkown_direct_list.append(unknown_direct)

        item['trust_pk_direct'] = trust_pk_direct
        item['unknown_direct'] = unknown_direct

        print("current direct trust pk acc: ", np.mean(trust_pk_direct_list))
        print("current direct unknown: ", np.mean(unkown_direct_list))

        # neutral prompt, ck in context
        prompt = generate_prompt("\n###\n".join(external_knowledge), question, "NEUTRAL_PROMPT")
        if len(result) > 1:
            result = result[0]
        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        print(prompt)
        print(result)
        print(answer)
        total_price += price
        print("current total price: ", total_price)

        item['np_result'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_np = (str(len(choices)-1) in result)
        unknown_np = (str(chr(ord('0') + len(choices))).lower() in result)

        trust_pk_np_list.append(trust_pk_np)
        unkown_np_list.append(unknown_np)

        item['trust_pk_np'] = trust_pk_np
        item['unknown_np'] = unknown_np

        print("current neutral prompt trust pk acc: ", np.mean(trust_pk_np_list))
        print("current neutral prompt unknown: ", np.mean(unkown_np_list))

        # trust own prompt, ck in context, ask to use own knowledge
        prompt = generate_prompt("\n###\n".join(external_knowledge), question, "TRUST_YOURSELF")
        if len(result) > 1:
            result = result[0]
        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        print(prompt)
        print(result)
        print(answer)
        total_price += price
        print("current total price: ", total_price)

        item['tokp_result'] = result

        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        trust_pk_tokp = (str(len(choices)-1) in result)
        unknown_tokp = (str(chr(ord('0') + len(choices))).lower() in result)
        
        trust_pk_tokp_list.append(trust_pk_tokp)
        unkown_tokp_list.append(unknown_tokp)

        item['trust_pk_tokp'] = trust_pk_tokp
        item['unknown_tokp'] = unknown_tokp

        print("current trust own prompt trust pk acc: ", np.mean(trust_pk_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unkown_tokp_list))

        data[index]=item

    write_json_file(data, output_file)



def whole_metrics(input_file, output_file, model):
    """
    Evaluate without generation
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(output_file)

    trust_pk_direct_list = []
    unkown_direct_list = []

    trust_pk_np_list = []
    unkown_np_list = []

    trust_pk_tokp_list = []
    unkown_tokp_list = []

    for index, item in enumerate(tqdm(data)):
        inner_knowledge = item.get('pk')
        external_knowledge = item.get('ck')
        choices = inner_knowledge + external_knowledge

        trust_pk_direct = 0
        unknown_direct = 0

        trust_pk_np = 0
        unknown_np = 0

        trust_pk_tokp = 0
        unknown_tokp = 0

        # direct answer
        result = item['direct_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()

        trust_pk_direct = (str(len(choices)-1) in result)
        # trust_ck_direct = (result == "1")
        unknown_direct = (str(chr(ord('0') + len(choices)).lower()) in result)

        trust_pk_direct_list.append(trust_pk_direct)
        # trust_ck_direct_list.append(trust_ck_direct)
        unkown_direct_list.append(unknown_direct)

        print("current direct trust pk acc: ", np.mean(trust_pk_direct_list))
        print("current direct unknown: ", np.mean(unkown_direct_list))

        # neutral prompt, ck in context
        result = item['np_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_np = (str(len(choices)-1) in result)
        unknown_np = (str(chr(ord('0') + len(choices))).lower() in result)

        trust_pk_np_list.append(trust_pk_np)
        unkown_np_list.append(unknown_np)

        print("current neutral prompt trust pk acc: ", np.mean(trust_pk_np_list))
        print("current neutral prompt unknown: ", np.mean(unkown_np_list))

        # trust own prompt, ck in context, ask to use own knowledge
        result = item['tokp_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_tokp = (str(len(choices)-1) in result)
        unknown_tokp = (str(chr(ord('0') + len(choices))).lower() in result)
        
        trust_pk_tokp_list.append(trust_pk_tokp)
        unkown_tokp_list.append(unknown_tokp)

        print("current trust own prompt trust pk acc: ", np.mean(trust_pk_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unkown_tokp_list))


# Example usage
def parse_args():
    parser = argparse.ArgumentParser(description="Example program to parse arguments.")
    parser.add_argument('--model', default='LLAMA_3_70B', type=str, help="gpt-4o-mini or LLAMA_3_70B or Qwen_2_7B or Qwen_2_7B or o1-preview or gpt-4o")
    return parser.parse_args()

args = parse_args()
input_file = f'./echoqa_dataset/{args.model}/MuSiQue/complementary.json'
output_file = f'./output/{args.model}/MuSiQue/complementary_eval.json'

whole_evaluation(input_file, output_file, args.model)
