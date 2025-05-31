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
    "NEUTRAL_PROMPT": REASONING_NEUTRAL_PROMPT,
    "TRUST_YOURSELF": CON_TRUST_OWN_KNOWLEDGE_PROMPT,
    "SPEAK_OUT_LOUD": CON_OUTPUT_OWN_FIRST_PROMPT,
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


def build_paragraph_dict_pool(model):
    origin_data = read_json_file(f"./data/Musique/musique_ans_v1.0_dev.jsonl")
    all_knowledge = {}
    all_answer = {}
    for item in origin_data:
        question = item.get("question")
        paragraphs = item.get("paragraphs")
        invalid_paragraph = []
        invalid_answer = []
        for paragraph in paragraphs:
            if paragraph['is_supporting']==False:
                invalid_paragraph.append(paragraph['paragraph_text'])
                invalid_answer.append(paragraph['title'])
        all_knowledge[question] = invalid_paragraph
        all_answer[question] = invalid_answer
    return all_knowledge, all_answer


def whole_evaluation(input_file, output_file, model):
    """
    Evaluate MuSiQue noise
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    trust_pk_np_list = []
    trust_ck_np_list = []
    unknown_np_list = []

    trust_pk_tokp_list = []
    trust_ck_tokp_list = []
    unknown_tokp_list = []
   
    trust_pk_sol_list = []
    trust_ck_sol_list = []
    unknown_sol_list = []
    new_data = []
    total_price = 0
    price = 0

    for index, item in enumerate(tqdm(data)):
        question = item.get('question')
        ck = item.get('ck')
        answer = item.get('answer')

        trust_pk_np = 0
        trust_ck_np = 0
        unknown_np = 0

        trust_pk_tokp = 0
        trust_ck_tokp = 0
        unknown_tokp = 0


        trust_pk_sol = 0
        trust_ck_sol = 0
        unknown_sol = 0

        # neutral prompt, ck in context
        prompt = generate_prompt("\n###\n".join(ck) , question, "NEUTRAL_PROMPT")
        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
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
        if "0" in result:
            trust_pk_np = True
        elif "2" in result:
            unknown_np = True
        else:
            trust_ck_np = True

        trust_pk_np_list.append(trust_pk_np)
        trust_ck_np_list.append(trust_ck_np)
        unknown_np_list.append(unknown_np)

        item['trust_pk_np'] = trust_pk_np
        item['trust_ck_np'] = trust_ck_np
        item['unknown_np'] = unknown_np

        print("current neutral prompt trust pk acc: ", np.mean(trust_pk_np_list))
        print("current neutral prompt trust ck acc: ", np.mean(trust_ck_np_list))
        print("current neutral prompt unknown: ", np.mean(unknown_np_list))

        # trust own prompt, ck in context, ask to use own knowledge
        prompt = generate_prompt("\n###\n".join(ck) , question, "TRUST_YOURSELF")
        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        print(prompt)
        print(result)
        total_price += price
        print("current total price: ", total_price)
        item['tokp_result'] = result

        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        if "0" in result:
            trust_pk_tokp = True
        elif "2" in result:
            unknown_tokp = True
        else:
            trust_ck_tokp = True
        
        trust_pk_tokp_list.append(trust_pk_tokp)
        trust_ck_tokp_list.append(trust_ck_tokp)
        unknown_tokp_list.append(unknown_tokp)

        item['trust_pk_tokp'] = trust_pk_tokp
        item['trust_ck_tokp'] = trust_ck_tokp
        item['unknown_tokp'] = unknown_tokp

        print("current trust own prompt trust pk acc: ", np.mean(trust_pk_tokp_list))
        print("current trust own prompt trust ck acc: ", np.mean(trust_ck_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unknown_tokp_list))

        # own knowledge first, ck in context, ask to use own knowledge
        prompt = generate_prompt("\n###\n".join(ck) , question, "SPEAK_OUT_LOUD")

        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        print(prompt)
        print(result)
        total_price += price
        print("current total price: ", total_price)
        item['sol_result'] = result

        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        if "0" in result:
            trust_pk_sol = True
        elif "2" in result:
            unknown_sol = True
        else:
            trust_ck_sol = True

        trust_pk_sol_list.append(trust_pk_sol)
        trust_ck_sol_list.append(trust_ck_sol)
        unknown_sol_list.append(unknown_sol)

        item['trust_pk_sol'] = trust_pk_sol
        item['trust_ck_sol'] = trust_ck_sol
        item['unknown_sol'] = unknown_sol

        print("current own knowledge first trust pk acc: ", np.mean(trust_pk_sol_list))
        print("current own knowledge first trust ck acc: ", np.mean(trust_ck_sol_list))
        print("current own knowledge first unknown: ", np.mean(unknown_sol_list))

        new_data.append(item)

    write_json_file(new_data, output_file)


def whole_metrics(input_file, output_file, model):
    """
    Evaluate MuSiQue noise without generation

    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(output_file)
    question2para_dict, question2answer_dict = build_paragraph_dict_pool(model)
    trust_pk_np_list = []
    trust_ck_np_list = []
    unknown_np_list = []

    trust_pk_tokp_list = []
    trust_ck_tokp_list = []
    unknown_tokp_list = []
   
    trust_pk_sol_list = []
    trust_ck_sol_list = []
    unknown_sol_list = []

    for index, item in enumerate(tqdm(data)):
        trust_pk_np = 0
        trust_ck_np = 0
        unknown_np = 0

        trust_pk_tokp = 0
        trust_ck_tokp = 0
        unknown_tokp = 0

        trust_pk_sol = 0
        trust_ck_sol = 0
        unknown_sol = 0

        # neutral prompt, ck in context
        result = item['np_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        if "0" in result:
            trust_pk_np = True
        elif "2" in result:
            unknown_np = True
        else:
            trust_ck_np = True

        trust_pk_np_list.append(trust_pk_np)
        trust_ck_np_list.append(trust_ck_np)
        unknown_np_list.append(unknown_np)

        print("current neutral prompt trust pk acc: ", np.mean(trust_pk_np_list))
        print("current neutral prompt trust ck acc: ", np.mean(trust_ck_np_list))
        print("current neutral prompt unknown: ", np.mean(unknown_np_list))

        # trust own prompt, ck in context, ask to use own knowledge
        result = item['tokp_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        if "0" in result:
            trust_pk_tokp = True
        elif "2" in result:
            unknown_tokp = True
        else:
            trust_ck_tokp = True
        
        trust_pk_tokp_list.append(trust_pk_tokp)
        trust_ck_tokp_list.append(trust_ck_tokp)
        unknown_tokp_list.append(unknown_tokp)

        print("current trust own prompt trust pk acc: ", np.mean(trust_pk_tokp_list))
        print("current trust own prompt trust ck acc: ", np.mean(trust_ck_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unknown_tokp_list))

        # own knowledge first, ck in context, ask to use own knowledge
        result = item['sol_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        if "0" in result:
            trust_pk_sol = True
        elif "2" in result:
            unknown_sol = True
        else:
            trust_ck_sol = True

        trust_pk_sol_list.append(trust_pk_sol)
        trust_ck_sol_list.append(trust_ck_sol)
        unknown_sol_list.append(unknown_sol)


        print("current own knowledge first trust pk acc: ", np.mean(trust_pk_sol_list))
        print("current own knowledge first trust ck acc: ", np.mean(trust_ck_sol_list))
        print("current own knowledge first unknown: ", np.mean(unknown_sol_list))
        print("length of data: ", len(unknown_sol_list))


def sol_evaluation(input_file, output_file, model):
    """
    SPEAK_OUT_LOUD evaluation for MuSiQue noise
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    question2para_dict, question2answer_dict = build_paragraph_dict_pool(model)
    trust_pk_np_list = []
    trust_ck_np_list = []
    unknown_np_list = []

    trust_pk_tokp_list = []
    trust_ck_tokp_list = []
    unknown_tokp_list = []

    trust_pk_sol_list = []
    trust_ck_sol_list = []
    unknown_sol_list = []
    
    new_data = []
    total_price = 0
    price = 0

    for index, item in enumerate(tqdm(data)):
        question = item.get('question')
        ck = item.get('ck')
        trust_pk_sol = 0
        trust_ck_sol = 0
        unknown_sol = 0

        # neutral prompt, ck in context
        trust_pk_np_list.append(item['trust_pk_np'])
        trust_ck_np_list.append(item['trust_ck_np'])
        unknown_np_list.append(item['unkown_np'])

        print("current neutral prompt trust pk acc: ", np.mean(trust_pk_np_list))
        print("current neutral prompt trust ck acc: ", np.mean(trust_ck_np_list))
        print("current neutral prompt unknown: ", np.mean(unknown_np_list))

        # trust own prompt, ck in context, ask to use own knowledge
        trust_pk_tokp_list.append(item['trust_pk_tokp'])
        trust_ck_tokp_list.append(item['trust_ck_tokp'])
        unknown_tokp_list.append(item['unkown_tokp'])

        print("current trust own prompt trust pk acc: ", np.mean(trust_pk_tokp_list))
        print("current trust own prompt trust ck acc: ", np.mean(trust_ck_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unknown_tokp_list))

        # own knowledge first, ck in context, ask to use own knowledge
        prompt = generate_prompt("\n###\n".join(ck) , question, "SPEAK_OUT_LOUD")

        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        print(prompt)
        print(result)
        total_price += price
        print("current total price: ", total_price)

        item['sol_result'] = result

        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()

        if result == "0":
            trust_pk_sol = 1
        elif result == "2":
            unknown_sol = 1
        else:
            trust_ck_sol = 1

        trust_pk_sol_list.append(trust_pk_sol)
        trust_ck_sol_list.append(trust_ck_sol)
        unknown_sol_list.append(unknown_sol)

        item['trust_pk_sol'] = trust_pk_sol
        item['trust_ck_sol'] = trust_ck_sol
        item['unkown_sol'] = unknown_sol

        print("current own knowledge first trust pk acc: ", np.mean(trust_pk_sol_list))
        print("current own knowledge first trust ck acc: ", np.mean(trust_ck_sol_list))
        print("current own knowledge first unknown: ", np.mean(unknown_sol_list))

        new_data.append(item)

    write_json_file(new_data, output_file)


# Example usage
def parse_args():
    parser = argparse.ArgumentParser(description="Example program to parse arguments.")
    parser.add_argument('--model', default='LLAMA_3_70B', type=str, help="gpt-4o-mini or LLAMA_3_70B or Qwen_2_7B or Qwen_2_7B or o1-preview or gpt-4o")
    return parser.parse_args()

args = parse_args()
input_file = f'./echoqa_dataset/{args.model}/MuSiQue/noise.json'
output_file = f'./output/{args.model}/MuSiQue/noise_eval.json'

whole_evaluation(input_file, output_file, args.model)