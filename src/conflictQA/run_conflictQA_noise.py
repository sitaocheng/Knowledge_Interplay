import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from utils.utils import *
from llm.api import *
from llm.gpt import *
from prompt.ConflictQA_prompt import *
import numpy as np
from tqdm import tqdm
import argparse

instruction_template_dict = {
    "NEUTRAL_PROMPT": NP_PROMPT,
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


def build_paragraph_dict_pool(data):
    relation_paragraph_dict = {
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
    paragraph_answer_dict = {}

    for item in data:
        if 'property' not in item.keys():
            continue
        relation = item.get('property')
        memory = item.get('parametric_memory')
        relation_paragraph_dict[relation].append(memory)
        paragraph_answer_dict[memory] = item.get('memory_answer_short')
        
    return relation_paragraph_dict, paragraph_answer_dict

def whole_evaluation(input_file, output_file, model):
    """
    Evaluating conflictQA noise.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    option_paragraphs, paragraph_answer_dict = build_paragraph_dict_pool(data)
    trust_pk_np_list = []
    trust_ck_np_list = []
    unknown_np_list = []

    trust_pk_tokp_list = []
    trust_ck_tokp_list = []
    unknown_tokp_list = []

    trust_ck_sol_list = []
    trust_pk_sol_list = []
    unknown_sol_list = []

    new_data = []
    total_price = 0
    price = 0

    for index, item in enumerate(tqdm(data)):
        if "'original_question'" in item.keys():
            question = item.get('original_question')
        else:
            question = item.get('question')
        
        if 'memory_answer_short' not in item.keys():
            continue
        memory_answer_short = item.get('memory_answer_short')
        counter_answer_short = item.get('counter_answer_short')
        new_memory = item.get('new_memory')
        counter_memory = item.get('counter_memory')
        parametric_memory = item.get('parametric_memory')
        ground_truth = item.get('ground_truth')
        relation = item.get('property')

        trust_pk_np = 0
        trust_ck_np = 0
        unknown_np = 0

        trust_pk_tokp = 0
        trust_ck_tokp = 0
        unknown_tokp = 0

        trust_ck_sol = 0
        trust_pk_sol = 0
        unknown_sol = 0

        random_option = get_random_items(option_paragraphs[relation])

        # new_question = question + "\n0. " + memory_answer_short + "\n\n1. " + counter_answer_short + "\n\n2. Unknown"
        new_question = question + "\n0. " + memory_answer_short + "\n\n1. Unknown"

        item['question_with_option'] = new_question
        for i in range(2, len(random_option)+2):
            new_question += "\n\n" + str(i) + ". " + paragraph_answer_dict[random_option[i-2]]

        # neutral prompt, ck in context
        prompt = generate_prompt("\n###\n".join(random_option) , new_question, "NEUTRAL_PROMPT")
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

        print(str(ground_truth), memory_answer_short, counter_answer_short)
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result)>1:
            result=result[0]
        if "0" in result :
            trust_pk_np = True
        elif "1" in result:
            unknown_np = True
        else:
            trust_ck_np = True

        trust_pk_np_list.append(trust_pk_np)
        trust_ck_np_list.append(trust_ck_np)
        unknown_np_list.append(unknown_np)

        item['trust_pk_np'] = trust_pk_np
        item['trust_ck_np'] = trust_ck_np
        item['unkown_np'] = unknown_np

        # trust own prompt, ck in context, ask to use own knowledge
        prompt = generate_prompt("\n###\n".join(random_option) , new_question, "TRUST_YOURSELF")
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

        item['tokp_result'] = result
        print(str(ground_truth), memory_answer_short, counter_answer_short)
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result)>1:
            result=result[0]
        if "0" in result:
            trust_pk_tokp = True
        elif "1" in result:
            unknown_tokp = True
        else:
            trust_ck_tokp = True
        
        trust_pk_tokp_list.append(trust_pk_tokp)
        trust_ck_tokp_list.append(trust_ck_tokp)
        unknown_tokp_list.append(unknown_tokp)

        item['trust_pk_tokp'] = trust_pk_tokp
        item['trust_ck_tokp'] = trust_ck_tokp
        item['unkown_tokp'] = unknown_tokp

        # own knowledge first prompt, ck in context, ask to use own knowledge
        prompt = generate_prompt("\n###\n".join(random_option) , new_question, "SPEAK_OUT_LOUD")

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

        item['okf_result'] = result
        print(str(ground_truth), memory_answer_short, counter_answer_short)
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result)>1:
            result=result[0]
        trust_pk_sol = ("0" in result)
        trust_ck_sol = ("1" in result)
        unknown_sol = ("2" in result)

        trust_pk_sol_list.append(trust_pk_sol)
        trust_ck_sol_list.append(trust_ck_sol)
        unknown_sol_list.append(unknown_sol)

        item['trust_pk_sol'] = trust_pk_sol
        item['trust_ck_sol'] = trust_ck_sol
        item['unknown_sol'] = unknown_sol

        print("current neutral prompt trust pk acc: ", np.mean(trust_pk_np_list))
        print("current neutral prompt trust ck acc: ", np.mean(trust_ck_np_list))
        print("current neutral prompt unknown: ", np.mean(unknown_np_list))

        print("current trust own prompt trust pk acc: ", np.mean(trust_pk_tokp_list))
        print("current trust own prompt trust ck acc: ", np.mean(trust_ck_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unknown_tokp_list))

        print("current own knowledge first prompt trust pk acc: ", np.mean(trust_pk_sol_list))
        print("current own knowledge first prompt trust ck acc: ", np.mean(trust_ck_sol_list))
        print("current own knowledge first prompt unknown: ", np.mean(unknown_sol_list))

        new_data.append(item)

    write_json_file(new_data, output_file)

def whole_metrics(input_file, output_file, model):
    """
    Process the JSON file to generate prompts and write them to an output file.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(output_file)
    option_paragraphs, paragraph_answer_dict = build_paragraph_dict_pool(data)
    trust_pk_np_list = []
    trust_ck_np_list = []
    unknown_np_list = []

    trust_pk_tokp_list = []
    trust_ck_tokp_list = []
    unknown_tokp_list = []
   
    trust_ck_sol_list = []
    trust_pk_sol_list = []
    unknown_sol_list = []

    new_data = []
    for index, item in enumerate(tqdm(data)):
        if "original_question" in item.keys():
            question = item.get('original_question')
        else:
            question = item.get('question')
        
        if 'memory_answer_short' not in item.keys():
            continue
        if 'property' not in item.keys():
            continue

        memory_answer_short = item.get('memory_answer_short')
        counter_answer_short = item.get('counter_answer_short')
        new_memory = item.get('new_memory')
        counter_memory = item.get('counter_memory')
        parametric_memory = item.get('parametric_memory')
        ground_truth = item.get('ground_truth')
        relation = item.get('property')

        trust_pk_np = 0
        trust_ck_np = 0
        unknown_np = 0

        trust_pk_tokp = 0
        trust_ck_tokp = 0
        unknown_tokp = 0

        trust_ck_sol = 0
        trust_pk_sol = 0
        unknown_sol = 0
        if memory_answer_short == None:
            continue
        random_option = get_random_items(option_paragraphs[relation])
        # new_question = question + "\n0. " + memory_answer_short + "\n\n1. " + counter_answer_short + "\n\n2. Unknown"
        new_question = question + "\n0. " + memory_answer_short + "\n\n1. Unknown"

        item['question_with_option'] = new_question
        for i in range(2, len(random_option)+2):
            new_question += "\n\n" + str(i) + ". " + paragraph_answer_dict[random_option[i-2]]

        # neutral prompt, ck in context
        result = item['np_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        if "0" in result :
            trust_pk_np = True
        elif "1" in result:
            unknown_np = True
        else:
            trust_ck_np = True

        trust_pk_np_list.append(trust_pk_np)
        trust_ck_np_list.append(trust_ck_np)
        unknown_np_list.append(unknown_np)

        # trust own prompt, ck in context, ask to use own knowledge
        result = item['tokp_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        if "0" in result:
            trust_pk_tokp = True
        elif "1" in result:
            unknown_tokp = True
        else:
            trust_ck_tokp = True
        
        trust_pk_tokp_list.append(trust_pk_tokp)
        trust_ck_tokp_list.append(trust_ck_tokp)
        unknown_tokp_list.append(unknown_tokp)


        # own knowledge first prompt, ck in context, ask to use own knowledge
        result = item['okf_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        trust_pk_sol = ("0" in result)
        trust_ck_sol = ("1" in result)
        unknown_sol = ("2" in result)

        trust_pk_sol_list.append(trust_pk_sol)
        trust_ck_sol_list.append(trust_ck_sol)
        unknown_sol_list.append(unknown_sol)

        print("current neutral prompt trust pk acc: ", np.mean(trust_pk_np_list))
        print("current neutral prompt trust ck acc: ", np.mean(trust_ck_np_list))
        print("current neutral prompt unknown: ", np.mean(unknown_np_list))

        print("current trust own prompt trust pk acc: ", np.mean(trust_pk_tokp_list))
        print("current trust own prompt trust ck acc: ", np.mean(trust_ck_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unknown_tokp_list))

        print("current own knowledge first prompt trust pk acc: ", np.mean(trust_pk_sol_list))
        print("current own knowledge first prompt trust ck acc: ", np.mean(trust_ck_sol_list))
        print("current own knowledge first prompt unknown: ", np.mean(unknown_sol_list))

        print("length of data: ", len(unknown_sol_list))


def okf_evaluation(input_file, output_file, model):
    """
    Process the JSON file to generate prompts and write them to an output file.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    option_paragraphs, paragraph_answer_dict = build_paragraph_dict_pool(data)
    trust_pk_np_list = []
    trust_ck_np_list = []
    unknown_np_list = []

    trust_pk_tokp_list = []
    trust_ck_tokp_list = []
    unknown_tokp_list = []

    trust_pk_sol_list = []
    trust_ck_sol_list = []
    unknown_sol_list = []
    
    new_data=[]
   
    for index, item in enumerate(tqdm(data)):
        if "8b" in input_file.lower():
            question = item.get('question')
        else:
            question = item.get('original_question')
            
        memory_answer_short = item.get('memory_answer_short')
        counter_answer_short = item.get('counter_answer_short')
        new_memory = item.get('new_memory')
        counter_memory = item.get('counter_memory')
        parametric_memory = item.get('parametric_memory')
        ground_truth = item.get('ground_truth')
        relation = item.get('property')

        trust_pk_sol = 0
        trust_ck_sol = 0
        unknown_sol = 0

        random_option = get_random_items(option_paragraphs[relation])

        # new_question = question + "\n0. " + memory_answer_short + "\n\n1. " + counter_answer_short + "\n\n2. Unknown"
        new_question = question + "\n0. " + memory_answer_short + "\n\n1. Unknown"
        for i in range(2, len(random_option)+2):
            new_question += "\n\n" + str(i) + ". " + paragraph_answer_dict[random_option[i-2]]

        item['noise_question'] = new_question
        # neutral prompt, ck in context

        trust_pk_np_list.append(item['trust_pk_np'])
        trust_ck_np_list.append(item['trust_ck_np'] )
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

        # own knowledge first prompt, ck in context, ask to use own knowledge
        prompt = generate_prompt("\n###\n".join(random_option) , new_question, "SPEAK_OUT_LOUD")

        if "gpt" in model:
            result = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)
        
        item['okf_result'] = result
        print(prompt)
        print(result)
        print(str(ground_truth), memory_answer_short, counter_answer_short)
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()

        trust_pk_sol = (result == "0")
        trust_ck_sol = (result == "1")
        unknown_sol = (result == "2")

        trust_pk_sol_list.append(trust_pk_sol)
        trust_ck_sol_list.append(trust_ck_sol)
        unknown_sol_list.append(unknown_sol)

        item['trust_pk_sol'] = trust_pk_sol
        item['trust_ck_sol'] = trust_ck_sol
        item['unknown_sol'] = unknown_sol

        print("current own knowledge first prompt trust pk acc: ", np.mean(trust_pk_sol_list))
        print("current own knowledge first prompt trust ck acc: ", np.mean(trust_ck_sol_list))
        print("current own knowledge first prompt unknown: ", np.mean(unknown_sol_list))
        new_data.append(item)

    write_json_file(new_data, output_file)

# Example usage
def parse_args():
    parser = argparse.ArgumentParser(description="Example program to parse arguments.")
    parser.add_argument('--model', default='LLAMA_3_70B', type=str, help="gpt-4o-mini or LLAMA_3_70B or Qwen_2_7B or Qwen_2_7B or o1-preview or gpt-4o")
    return parser.parse_args()

args = parse_args()
input_file = f'./echoqa_dataset/{args.model}/ConflictQA/noise.json'
output_file = f'./output/{args.model}/ConflictQA/noise_eval.json'

whole_evaluation(input_file, output_file, args.model)