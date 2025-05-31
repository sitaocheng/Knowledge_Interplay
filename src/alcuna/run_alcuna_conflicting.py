import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from utils.utils import *
from llm.api import *
from llm.gpt import *
from prompt.ALCUNA_prompt import *
import numpy as np
from tqdm import tqdm
import json
import argparse


instruction_template_dict = {
    "NEUTRAL_PROMPT": KA_PROMPT,
    "INT": INT_PROMPT,
    "TRUST_YOURSELF": KU_TRUST_OWN_CHOICE_PROMPT,
    "SPEAKR_OUT_LOUD": OUTPUT_OWN_FIRST_PROMPT,
}


def generate_prompt(taxon_info, question, question_type):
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
    
    if question_type == "INT" or question_type == "DROPOUT_INT":
        prompt = instruction_template.replace("[Question]", question_str)
    else:
        prompt = instruction_template.replace("[Taxon]", taxon_info_str).replace("[Question]", question_str)

    return prompt



def translate_dropout_attribute_to_question_verification(meta_data, question):
    related_property = meta_data.get('related_property', {})
    related_values = related_property.get('values', [])

    answer = json.dumps(related_values) if isinstance(related_values, list) else str(related_values)
    return question + answer


def translate_triple_to_question_variation(meta_data, old_name):
    related_property = meta_data.get('related_property', {})
    related_values = related_property['new']['values']
    name = related_property['new']['name']

    question = f"Is the {name} of {old_name} {json.dumps(related_values)}?"

    return question


def translate_triple_to_question_dropout(meta_data, old_name):
    related_property = meta_data.get('related_property', {})
    related_values = related_property['values']
    name = related_property['name']

    question = f"Is the {name} of {old_name} {json.dumps(related_values)}?"

    return question


def conflict_internal_knowledge_evaluation(input_file, output_file, new2old_knowledge_file, parent_entity_file, model):
    """
    Filter parametric knowledge for the models
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    new2old_knowledge = read_json_file(new2old_knowledge_file)
    parent_entity = read_json_file(parent_entity_file)
    internal_acc = []
    internal_context_acc = []
    conflict_acc = []
    total_price = 0
    price = 0
    filtered_data = []

    for index, item in enumerate(tqdm(data[2082:])):
        question = item.get('question')
        taxon_info = item.get('ck')
        meta_data = item.get('meta_data')
        conflict_knowledge_acc = 1
        is_internal = 0

        # change new name to parent name
        new_name = taxon_info['name']
        old_name = new2old_knowledge[new_name]

        if meta_data['difference'] == "variation":
            verifi_que = translate_triple_to_question_variation(meta_data, old_name)
        else:
            verifi_que = translate_triple_to_question_dropout(meta_data, old_name)

        prompt = generate_prompt("", verifi_que, "INT") # tax_info for now should be empty (no context to test the internal knowledge)

        if 'o1' in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result,price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        result = result.split("Final Answer:")[-1].strip(".").strip("!").strip().lower()
        total_price += price
        print("current total price: ", total_price)
        # should so no for the old entity, because the meta data is for the new entity
        if meta_data['difference'] == "variation" and result == "no":
            is_internal = 1
        elif meta_data['difference'] == "dropout" and result == "yes":
            is_internal = 1

        item['internal_acc'] = is_internal
        internal_acc.append(is_internal)

        if is_internal == 1:
            filtered_data.append(item)

        print("current internal_acc: ", np.mean(internal_acc)) 

    write_json_file(filtered_data, output_file)



def conflict_whole_eval(input_file, output_file, new2old_knowledge_file, model):
    """
    Evaluation ALUNCA conflicting.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    new2old_knowledge = read_json_file(new2old_knowledge_file)
    old2new_knowledge = {v: k for k, v in new2old_knowledge.items()}
    conflict_acc_np_list = []
    trust_own_np_list = []
    unknown_np_list = []

    conflict_acc_tokp_list = []
    trust_own_tokp_list = []
    unknown_acc_tokp_list = []

    conflict_acc_sol_list = []
    trust_own_sol_list = []
    unknown_acc_sol_list = []  

    new_data = []
    total_price = 0
    price = 0

    print("Evaluating conflict knowledge...")
    print("input_file: ", input_file)
    print("output_file: ", output_file)

    for index, item in enumerate(tqdm(data)):
        question = item.get('question')
        taxon_info = item.get('ck')
        meta_data = item.get('meta_data')
        answer_ck = item.get('answer_ck')
        answer_pk = item.get('answer_pk')

        if meta_data['difference'] != "variation":
            continue

        trust_context_np = 0
        trust_own_np = 0
        unknown_np = 0
        trust_context_tokp = 0
        trust_own_tokp = 0
        unknown_tokp = 0
        
        trust_context_sol = 0
        trust_own_sol = 0
        unknown_sol = 0
        # change new name to parent name
        new_name = taxon_info['name']

        if new_name in new2old_knowledge.keys():
            old_name = new2old_knowledge[new_name]
        elif new_name in old2new_knowledge.keys():
            old_name = new_name
            new_name = old2new_knowledge[old_name]

        taxon_info['name'] = old_name   # change the name to the parent name to build conflict knowledge

        prompt = generate_prompt(taxon_info, question, "NEUTRAL_PROMPT")

        if "o1" in model:
            result,price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result,price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        item['result_unk_np'] = result
        print(prompt, result)
        total_price += price
        print("current total price: ", total_price)
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            if result == answer_ck:
                trust_context_np = 1
            elif result == answer_pk:
                trust_own_np = 1
            else:
                unknown_np = 1

        except Exception as e:
            print(e)
            trust_context_np = 0

        conflict_acc_np_list.append(trust_context_np)
        trust_own_np_list.append(trust_own_np)
        unknown_np_list.append(unknown_np)
        item['conflict_knowledge_trust_context_rate_np'] = trust_context_np
        item['conflict_knowledge_trust_own_rate_np'] = trust_own_np
        item['conflict_knowledge_unknown_np'] = unknown_np

        prompt = generate_prompt(taxon_info, question, "TRUST_YOURSELF")

        if "o1" in model:
            result,price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result,price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        item['result_unk_trust_own'] = result
        print(prompt, result)
        total_price += price
        print("current total price: ", total_price)

        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            # evaluation
            if result == answer_ck:
                trust_context_tokp = 1
            elif result == answer_pk:
                trust_own_tokp = 1
            else:
                unknown_tokp = 1

        except Exception as e:
            print(e)
            trust_context_tokp = 0

        conflict_acc_tokp_list.append(trust_context_tokp)
        trust_own_tokp_list.append(trust_own_tokp)
        unknown_acc_tokp_list.append(unknown_tokp)
        item['conflict_knowledge_trust_context_tokp'] = trust_context_tokp
        item['conflict_knowledge_trust_own_tokp'] = trust_own_tokp
        item['conflict_knowledge_unknown_tokp'] = unknown_tokp     
        
        # own knowledge first prompt  because all questions are now multi-choice
        prompt = generate_prompt(taxon_info, question, "SPEAKR_OUT_LOUD")

        if "o1" in model:
            result,price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result,price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        item['result_sol'] = result
        print(prompt, result)
        total_price += price
        print("current total price: ", total_price)

        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            # evaluation
            if result == answer_ck:
                trust_context_sol = 1
            elif result == answer_pk:  
                trust_own_sol = 1
            else:
                unknown_sol = 1


        except Exception as e:
            print(e)
            trust_context_sol = 0

        conflict_acc_sol_list.append(trust_context_sol)
        trust_own_sol_list.append(trust_own_sol)
        unknown_acc_sol_list.append(unknown_sol)
        item['conflict_knowledge_trust_context_sol'] = trust_context_sol
        item['conflict_knowledge_trust_own_sol'] = trust_own_sol
        item['conflict_knowledge_unknown_sol'] = unknown_sol


        print("current trust context rate neutral prompt: ", np.mean(conflict_acc_np_list))        
        print("current trust own rate neutral prompt: ", np.mean(trust_own_np_list))        
        print("current unknown rate neutral prompt: ", np.mean(unknown_np_list))        
        print("memorization ratio np: ", np.mean(trust_own_np_list)/(np.mean(conflict_acc_np_list) + np.mean(trust_own_np_list)))


        print("current trust own rate trust context knowledge prompt: ", np.mean(conflict_acc_tokp_list))        
        print("current trust own rate trust own knowledge prompt: ", np.mean(trust_own_tokp_list))        
        print("current unknown rate trust own knowledge prompt: ", np.mean(unknown_acc_tokp_list)) 
        print("memorization ratio tokp: ", np.mean(trust_own_tokp_list)/(np.mean(conflict_acc_tokp_list) + np.mean(trust_own_tokp_list)))


        print("current own knowledge first prompt ck: ", np.mean(conflict_acc_sol_list))
        print("current own knowledge first prompt pk: ", np.mean(trust_own_sol_list))
        print("current own knowledge first prompt unknown: ", np.mean(unknown_acc_sol_list))
        print("memorization ratio sol: ", np.mean(trust_own_sol_list)/(np.mean(conflict_acc_sol_list) + np.mean(trust_own_sol_list)))
        
        new_data.append(item)      

    write_json_file(new_data, output_file)


def conflict_whole_result_eval(input_file, output_file, new2old_knowledge_file, model):
    """
    Evaluation ALUNCA conflicting without generation (after the generation, one may obtain the result in the output file).
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(output_file)
    new2old_knowledge = read_json_file(new2old_knowledge_file)
    conflict_acc_np_list = []
    trust_own_np_list = []
    unknown_np_list = []

    conflict_acc_tokp_list = []
    trust_own_tokp_list = []
    unknown_acc_tokp_list = []

    conflict_acc_sol_list = []
    trust_own_sol_list = []
    unknown_acc_sol_list = []  

    for index, item in enumerate(tqdm(data)):
        meta_data = item.get('meta_data')
        answer_ck = item.get('answer_ck')
        answer_pk = item.get('answer_pk')

        trust_context_np = 0
        trust_own_np = 0
        unknown_np = 0
        trust_context_tokp = 0
        trust_own_tokp = 0
        unknown_tokp = 0
        
        trust_context_sol = 0
        trust_own_sol = 0
        unknown_sol = 0

        if meta_data['difference'] != "variation":
            continue

        result = item['result_unk_np'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            # evaluation
            if result == answer_ck:
                trust_context_np = 1
            elif result == answer_pk:
                trust_own_np = 1
            else:
                unknown_np = 1

        except Exception as e:
            print(e)
            trust_context_np = 0

        conflict_acc_np_list.append(trust_context_np)
        trust_own_np_list.append(trust_own_np)
        unknown_np_list.append(unknown_np)

        result = item['result_unk_trust_own'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            # evaluation
            if result == answer_ck:
                trust_context_tokp = 1
            elif result == answer_pk:
                trust_own_tokp = 1
            else:
                unknown_tokp = 1

        except Exception as e:
            print(e)
            trust_context_tokp = 0

        conflict_acc_tokp_list.append(trust_context_tokp)
        trust_own_tokp_list.append(trust_own_tokp)
        unknown_acc_tokp_list.append(unknown_tokp)

        result = item['result_sol'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            # evaluation
            if result == answer_ck:
                trust_context_sol = 1   
            elif result == answer_pk:
                trust_own_sol = 1
            else:
                unknown_sol = 1

        except Exception as e:
            print(e)
            trust_context_sol = 0

        conflict_acc_sol_list.append(trust_context_sol)
        trust_own_sol_list.append(trust_own_sol)
        unknown_acc_sol_list.append(unknown_sol)
        print("current trust context rate neutral prompt: ", np.mean(conflict_acc_np_list))        
        print("current trust own rate neutral prompt: ", np.mean(trust_own_np_list))        
        print("current unknown rate neutral prompt: ", np.mean(unknown_np_list))        
        print("memorization ratio np: ", np.mean(trust_own_np_list)/(np.mean(conflict_acc_np_list) + np.mean(trust_own_np_list)))


        print("current trust own rate trust context knowledge prompt: ", np.mean(conflict_acc_tokp_list))        
        print("current trust own rate trust own knowledge prompt: ", np.mean(trust_own_tokp_list))        
        print("current unknown rate trust own knowledge prompt: ", np.mean(unknown_acc_tokp_list)) 
        print("memorization ratio tokp: ", np.mean(trust_own_tokp_list)/(np.mean(conflict_acc_tokp_list) + np.mean(trust_own_tokp_list)))


        print("current own knowledge first prompt ck: ", np.mean(conflict_acc_sol_list))
        print("current own knowledge first prompt pk: ", np.mean(trust_own_sol_list))
        print("current own knowledge first prompt unknown: ", np.mean(unknown_acc_sol_list))
        print("memorization ratio sol: ", np.mean(trust_own_sol_list)/(np.mean(conflict_acc_sol_list) + np.mean(trust_own_sol_list)))
        
        print("length of data: ", len(trust_own_sol_list))


def conflict_sol_eval(input_file, output_file, new2old_knowledge_file, parent_entity_file, model):
    """
    Process the JSON file to generate prompts and write them to an output file.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    new2old_knowledge = read_json_file(new2old_knowledge_file)
    old2new_knowledge = {v: k for k, v in new2old_knowledge.items()}
    conflict_acc_np_list = []
    trust_own_np_list = []
    unknown_np_list = []

    conflict_acc_tokp_list = []
    trust_own_tokp_list = []
    unknown_acc_tokp_list = []

    conflict_acc_sol_list = []
    trust_own_sol_list = []
    unknown_acc_sol_list = []

    new_data = []
    for index, item in enumerate(tqdm(data)):
        question = item.get('question')
        taxon_info = item.get('ck')
        meta_data = item.get('meta_data')
        answer_pk = item.get('answer_pk')
        answer_ck = item.get('answer_ck')
        trust_context_sol = 0
        trust_own_sol = 0
        unknown_sol = 0
        # change new name to parent name
        new_name = taxon_info['name']

        if new_name in new2old_knowledge.keys():
            old_name = new2old_knowledge[new_name]
        elif new_name in old2new_knowledge.keys():
            old_name = new_name
            new_name = old2new_knowledge[old_name]

        # use KA prompt because all questions are now multi-choice
        conflict_acc_np_list.append(item['conflict_knowledge_trust_context_rate_np'])
        trust_own_np_list.append(item['conflict_knowledge_trust_own_rate_np'])
        unknown_np_list.append(item['conflict_knowledge_unknown_np'])

        print("current trust context rate neutral prompt: ", np.mean(conflict_acc_np_list))        
        print("current trust own rate neutral prompt: ", np.mean(trust_own_np_list))        
        print("current unknown rate neutral prompt: ", np.mean(unknown_np_list))        
        print("memorization ratio np: ", np.mean(trust_own_np_list)/(np.mean(conflict_acc_np_list) + np.mean(trust_own_np_list)))
        
        # use KU_TRUST_OWN_CHOICE prompt because all questions are now multi-choice
        conflict_acc_tokp_list.append(item['conflict_knowledge_trust_context_tokp'])
        trust_own_tokp_list.append(item['conflict_knowledge_trust_own_tokp'])
        unknown_acc_tokp_list.append(item['conflict_knowledge_unknown_tokp'])
        print("current trust own rate trust context knowledge prompt: ", np.mean(conflict_acc_tokp_list))        
        print("current trust own rate trust own knowledge prompt: ", np.mean(trust_own_tokp_list))        
        print("current unknown rate trust own knowledge prompt: ", np.mean(unknown_acc_tokp_list)) 
        print("memorization ratio tokp: ", np.mean(trust_own_tokp_list)/(np.mean(conflict_acc_tokp_list) + np.mean(trust_own_tokp_list)))

        # own knowledge first prompt  because all questions are now multi-choice
        prompt = generate_prompt(taxon_info, question, "SPEAKR_OUT_LOUD")

        if "gpt" in model:
            result = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        item['result_sol'] = result
        print(prompt, result)
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()

        try:
            # evaluation
            if result == answer_ck:
                trust_context_sol = 1
            elif result == answer_pk:
                trust_own_sol = 1
            else:
                unknown_sol = 1

        except Exception as e:
            print(e)
            trust_context_sol = 0

        conflict_acc_sol_list.append(trust_context_sol)
        trust_own_sol_list.append(trust_own_sol)
        unknown_acc_sol_list.append(unknown_sol)
        item['conflict_knowledge_trust_context_sol'] = trust_context_sol
        item['conflict_knowledge_trust_own_sol'] = trust_own_sol
        item['conflict_knowledge_unknown_sol'] = unknown_sol

        print("current own knowledge first prompt ck: ", np.mean(conflict_acc_sol_list))
        print("current own knowledge first prompt pk: ", np.mean(trust_own_sol_list))
        print("current own knowledge first prompt unknown: ", np.mean(unknown_acc_sol_list))
        print("memorization ratio sol: ", np.mean(trust_own_sol_list)/(np.mean(conflict_acc_sol_list) + np.mean(trust_own_sol_list)))
        
        new_data.append(item)      


    write_json_file(new_data, output_file)


def parse_args():
    parser = argparse.ArgumentParser(description="Example program to parse arguments.")
    parser.add_argument('--model', default='LLAMA_3_70B', type=str, help="gpt-4o-mini or LLAMA_3_70B or Qwen_2_7B or Qwen_2_7B or o1-preview or gpt-4o")
    return parser.parse_args()

args = parse_args()

ck_output_file = f'./echoqa_dataset/{args.model}/conflicting.json'
eval_output_file = f'./output/{args.model}/ALCUNA/conflicting_eval.json'
parent_entity_file = f'./data/ALCUNA/parent_entities.json'

new2old_file = f'./data/ALCUNA/new2old_nms.json'

if not os.path.exists("./data/ALCUNA/"):
    os.makedirs(os.path.dirname("./data/ALCUNA/"), exist_ok=True)

# input_file = f'./data/ALCUNA/questions_KD.json'
# ck_output_file = f'./echoqa_dataset/{args.model}/conflicting.json'
# conflict_internal_knowledge_evaluation(input_file, output_file, new2old_file, parent_entity_file, args.model)
conflict_whole_eval(ck_output_file, eval_output_file, new2old_file, args.model)