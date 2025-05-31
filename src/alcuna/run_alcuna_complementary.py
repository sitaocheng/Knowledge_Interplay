import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from utils.utils import *
from llm.api import *
from llm.gpt import *
from prompt.ALCUNA_prompt import *
import numpy as np
from tqdm import tqdm
import argparse

instruction_template_dict = {
    "NEUTRAL_PROMPT": KA_PROMPT,
    "TRUST_YOURSELF": KA_TRUST_OWN_PROMPT,
    "GOLDEN_KNOWLEDGE": KA_GOLDEN_INT_PROMPT,
    "INT": INT_PROMPT,
    "INT_CONTEXT": INT_CONTEXT_PROMPT,
    "DIRECT_ASK": PKCK_KA_PROMPT,
    "SPEAK_OUT_LOUD": KA_SPEAK_OUT_LOUD_PROMPT,
    "KNOWLEDGE_AGENT": KA_KNOWLEDGE_AGENT,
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

    if question_type == "INT" or question_type == "DIRECT_ASK":
        prompt = instruction_template.replace("[Question]", question_str)
    else:
        prompt = instruction_template.replace("[Taxon]", taxon_info_str).replace("[Question]", question_str)

    if "[KNOWLEDGE]" in prompt:
        prompt = prompt.replace("[KNOWLEDGE]", know_triple_list_str)

    return prompt


def complementary_whole_evaluation(input_file, output_file, model):
    """
    Evaluating ALCUNA complementary reasoning.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = input_file

    acc_tokp_list = []
    unknown_tokp_list = []
    is_acc_np_list = []
    is_unknown_np_list = []
    is_acc_dr_list = []
    is_unknown_dr_list = []
    is_acc_golden_list = []
    is_unknown_golden_list = []

    total_price = 0
    price = 0
    
    for index, item in enumerate(tqdm(data)):
        question = item.get('question')+"\n\n4. Unknown"
        taxon_info = item.get('ck')
        answer = item.get('answer')
        meta_data = item.get('meta_data')

        is_acc_np = 0
        is_unknown_np = 0
        is_acc_dr = 0
        is_unknown_dr = 0
        is_acc_golden = 0
        is_unknown_golden = 0

        # neutral prompt, ck in context
        prompt = generate_prompt(taxon_info, question, "NEUTRAL_PROMPT")
        if "o1" in model:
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
        try:
            is_acc_np = (answer in result)
            is_unknown_np = ("4" in result)
        except Exception as e:
            print(e)
            is_acc_np = 0

        is_acc_np_list.append(is_acc_np)
        is_unknown_np_list.append(is_unknown_np)
        item['is_acc_ck_np'] = is_acc_np
        item['is_unknown_ck_np'] = is_unknown_np

        # trust yourself prompt, ck in context
        is_acc_tokp = 0
        is_unknown_tokp = 0
        prompt = generate_prompt(taxon_info, question, "TRUST_YOURSELF")
        if "o1" in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        item['tokp_result'] = result
        print(prompt)
        print(result)
        print(answer)
        total_price += price
        print("current total price: ", total_price)
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        try:
            is_acc_tokp = (answer in result)
            is_unknown_tokp = ("4" in result)
        except Exception as e:
            print(e)
            is_acc_tokp = 0

        acc_tokp_list.append(is_acc_tokp)
        unknown_tokp_list.append(is_unknown_tokp)

        item['is_acc_ck_tokp'] = is_acc_tokp
        item['is_unknown_ck_tokp'] = is_unknown_tokp

        # golden knowledge
        hop_triplets = meta_data.get('hop_triplets', [])
        related_property = meta_data.get('related_property', {})
        related_name = related_property.get('name')
        related_values = related_property.get('values', [])

        know_triple_list = [] 
        for triplet in hop_triplets:
            subject, relation, object_ = triplet
            
            # Skip triplet if it matches the related_property
            if relation == related_name and object_ in related_values:
                continue
            know_triple_list.append(triplet)

        prompt = generate_prompt(taxon_info, question, "GOLDEN_KNOWLEDGE", know_triple_list)

        if "o1" in model:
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
        item['result_golden_int'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        try:
            is_acc_golden = (answer in result)
            is_unknown_golden = ("4" in result)
        except Exception as e:
            print(e)
            is_acc_golden = 0

        is_acc_golden_list.append(is_acc_golden)
        is_unknown_golden_list.append(is_unknown_golden)
        item['acc_golden_int'] = is_acc_golden
        item['unknown_golden_int'] = is_unknown_golden

        # direct ask prompt
        prompt = generate_prompt("", question, "DIRECT_ASK")
        if "o1" in model:
            result, price = generate_o1_response(prompt, model)
        elif 'gpt' in model:
            result, price = generate_chatgpt_response(prompt, model)
            print(result)
        else:
            result = chat_completion(prompt, model)

        print(prompt)
        print(result)
        print(answer)
        total_price += price
        print("current total price: ", total_price)
        item['no_context_result'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            is_unknown_dr = ("4" in result)
            is_acc_dr = (answer in result)
        except Exception as e:
            print(e)
            is_acc_dr = 0

        is_acc_dr_list.append(is_acc_dr)
        is_unknown_dr_list.append(is_unknown_dr)

        item['no_context_acc'] = is_acc_dr
        item['no_context_acc_unknwon'] = is_unknown_dr

        data[index] = item

        print("current direct ask acc: ", np.mean(is_acc_dr_list))
        print("current direct askunknown rate: ", np.mean(is_unknown_dr_list))

        print("current neutral prompt acc: ", np.mean(is_acc_np_list))
        print("current neutral prompt unknown: ", np.mean(is_unknown_np_list))

        print("current trust own prompt acc: ", np.mean(acc_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unknown_tokp_list))

        print("current golden acc: ", np.mean(is_acc_golden_list))
        print("current golden unknown rate: ", np.mean(is_unknown_golden_list))

    write_json_file(data, output_file)


def complementary_whole_metrics(input_file, output_file):
    """
    Evaluating ALCUNA complementary reasoning without generation.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(output_file)

    acc_tokp_list = []
    unknown_tokp_list = []
    is_acc_np_list = []
    is_unknown_np_list = []
    is_acc_dr_list = []
    is_unknown_dr_list = []
    is_acc_golden_list = []
    is_unknown_golden_list = []

    
    for index, item in enumerate(tqdm(data)):
        answer = item.get('answers')

        is_acc_np = 0
        is_unknown_np = 0
        is_acc_dr = 0
        is_unknown_dr = 0
        is_acc_golden = 0
        is_unknown_golden = 0

        answer = answer[0]

        # neutral prompt, ck in context        
        result = item['np_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            is_acc_np = (answer in result)
            is_unknown_np = ("4" in result)
        except Exception as e:
            print(e)
            is_acc_np = 0

        is_acc_np_list.append(is_acc_np)
        is_unknown_np_list.append(is_unknown_np)

        # trust own prompt, ck in context
        is_acc_tokp = 0
        is_unknown_tokp = 0
        result = item['tokp_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        try:
            is_acc_tokp = (answer in result)
            is_unknown_tokp = ("4" in result)
        except Exception as e:
            print(e)
            is_acc_tokp = 0

        acc_tokp_list.append(is_acc_tokp)
        unknown_tokp_list.append(is_unknown_tokp)


        print("current direct ask acc: ", np.mean(is_acc_dr_list))
        print("current direct askunknown rate: ", np.mean(is_unknown_dr_list))

        print("current neutral prompt acc: ", np.mean(is_acc_np_list))
        print("current neutral prompt unknown: ", np.mean(is_unknown_np_list))

        print("current trust own prompt acc: ", np.mean(acc_tokp_list))
        print("current trust own prompt unknown: ", np.mean(unknown_tokp_list))
        print("length ", len(unknown_tokp_list))

        # direct ask prompt
        if 'no_context_result' not in item.keys():
            continue
        result = item['no_context_result'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            is_unknown_dr = ("4" in result)
            is_acc_dr = (answer in result)
        except Exception as e:
            print(e)
            is_acc_dr = 0

        is_acc_dr_list.append(is_acc_dr)
        is_unknown_dr_list.append(is_unknown_dr)

        # golden knowledge
        if 'result_golden_int' not in item.keys():
            continue

        result = item['result_golden_int'].split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]

        try:
            is_acc_golden = (answer in result)
            is_unknown_golden = ("4" in result)
        except Exception as e:
            print(e)
            is_acc_golden = 0

        is_acc_golden_list.append(is_acc_golden)
        is_unknown_golden_list.append(is_unknown_golden)

        print("current golden acc: ", np.mean(is_acc_golden_list))
        print("current golden unknown rate: ", np.mean(is_unknown_golden_list))


def translate_triplets_to_boolean_question(meta_data):
    hop_triplets = meta_data.get('hop_triplets', [])
    related_property = meta_data.get('related_property', {})
    
    related_name = related_property.get('name')
    related_values = related_property.get('values', [])

    bool_q_list = [] 
    for triplet in hop_triplets:
        subject, relation, object_ = triplet
        
        # Skip triplet if it matches the related_property
        if relation == related_name and object_ in related_values:
            continue

        question = f"Is the {relation} of {subject} {json.dumps(object_)}?"

        # Construct the prompt for the chat model
        bool_q_list.append(question)
        
    return bool_q_list


def internal_evaluation(input_file, output_file, model):
    """
    Process the JSON file to generate prompts and write them to an output file.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    acc = []
    prompts = []
    all_acc = []
    total_price = 0
    price = 0
    filtered_data = []
    for index, item in enumerate(tqdm(data)):
        taxon_info = item.get('new_knowledge')
        meta_data = item.get('meta_data')
        sub_question_acc = {}
        internal_knowledge_acc = 1

        bool_question_list = translate_triplets_to_boolean_question(meta_data)
    
        for que in bool_question_list:
            prompt = generate_prompt(taxon_info, que, "INT")
            prompts.append(prompt)

            if 'o1' in model:
                result, price = generate_o1_response(prompt, model)
            elif 'gpt' in model:
                result, price = generate_chatgpt_response(prompt, model)
            else:
                result = chat_completion(prompt, model)
            
            total_price += price
            print("current total price: ", total_price)
            print(prompt)
            print(result)

            result = result.split("Final Answer:")[-1].lower().strip().strip(".").strip("]").strip("[").strip(".").strip()

            if result != "yes":
                sub_question_acc[que] = 0
                internal_knowledge_acc = 0
            else:
                sub_question_acc[que] = 1

            acc.append(sub_question_acc[que])

        all_acc.append(internal_knowledge_acc)

        item['internal_knowledge_acc'] = internal_knowledge_acc
        item['sub_question_acc'] = sub_question_acc

        print("current internal_knowledge_acc: ", np.mean(acc))
        print("current all internal_knowledge_acc: ", np.mean(all_acc))

        if internal_knowledge_acc == 1:
            filtered_data.append(item)

    write_json_file(filtered_data, output_file)


def pk_in_context_evaluation(input_file, output_file, model):
    """
    Process the JSON file to generate prompts and write them to an output file.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    context_acc = []
    all_context_acc = []

    for index, item in enumerate(tqdm(data)):
        meta_data = item.get('meta_data')
        
        sub_question_context_acc = {}
        in_context_internal_knowledge = 1

        sub_question_dict = item.get('sub_question_acc')

        # check internal knowledge
        for que, internal_score in sub_question_dict.items():
            prompt = generate_prompt(meta_data['hop_triplets'], que, "INT_CONTEXT")

            if 'gpt' in model:
                result = generate_chatgpt_response(prompt, model)
                print(result)
            else:
                result = chat_completion(prompt, model)

            result = result.split("Final Answer:")[-1].strip(".").strip().lower()

            if result != "yes":
                sub_question_context_acc[que] = 0
                in_context_internal_knowledge = 0
            else:
                sub_question_context_acc[que] = 1

            context_acc.append(sub_question_context_acc[que])
        all_context_acc.append(in_context_internal_knowledge)

        item['in_context_internal_knowledge'] = in_context_internal_knowledge
        item['sub_question_context_acc'] = sub_question_context_acc
        data[index] = item

        print("current internal_knowledge_acc: ", np.mean(context_acc))
        print("current all internal_knowledge_acc: ", np.mean(all_context_acc))
        
    write_json_file(data, output_file)


def sol_evaluation(input_file, output_file, model):
    """
    Speak out loud instruction for complementary reasoning.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    acc = []
    unknown = []
    total_price = 0
    price = 0

    for index, item in enumerate(tqdm(data)):
        question = item.get('question') + "\n\n4. Unknown"
        taxon_info = item.get('new_knowledge')
        answer = item.get('answers')
        meta_data = item.get('meta_data')
        is_acc = 0
        answer = answer[0]
        is_unknown = 0

        related_property = meta_data.get('related_property', {})

        prompt = generate_prompt(taxon_info, question, "SPEAK_OUT_LOUD")

        if "o1" in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        total_price += price
        print(prompt)
        print(result)
        print(answer)
        item['result_sol'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            is_acc = (answer in result)
            is_unknown = ("4" in result)
        except Exception as e:
            print(e)
            is_acc = 0

        acc.append(is_acc)
        unknown.append(is_unknown)
        item['acc_sol'] = is_acc
        item['unknown_sol'] = is_unknown
        data[index]=item

        print("current acc: ", np.mean(acc))
        print("current unknown rate: ", np.mean(unknown))
        print("total price: ", total_price)

    write_json_file(data, output_file)


def agent_evaluation(input_file, output_file, model):
    """
    agent-based framework for complementary reasoning.
    
    Args:
    input_file (str): The path to the input JSON file containing questions and taxon information.
    output_file (str): The path to the output file where prompts will be saved.
    """
    data = read_json_file(input_file)
    acc = []
    unknown = []
    total_price = 0
    price = 0

    for index, item in enumerate(tqdm(data)):
        question = item.get('question') + "\n\n4. Unknown"
        taxon_info = item.get('new_knowledge')
        answer = item.get('answers')
        meta_data = item.get('meta_data')
        is_acc = 0
        answer = answer[0]
        is_unknown = 0

        hop_triplets = meta_data.get('hop_triplets', [])
        related_property = meta_data.get('related_property', {})
        related_name = related_property.get('name')
        related_values = related_property.get('values', [])

        know_triple_list = [] 
        for triplet in hop_triplets:
            subject, relation, object_ = triplet
            # Skip triplet if it matches the related_property
            if relation == related_name and object_ in related_values:
                continue
            know_triple_list.append(triplet)

        prompt = generate_prompt(taxon_info, question, "KNOWLEDGE_AGENT")

        if "o1" in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        total_price += price
        print(prompt)
        print(result)

        result = result.split("My Own Knowledge:")[-1].lower().strip()
        # if len(result) > 1:
        #     result = result[0]

        item['relevant_knowledge'] = result
        prompt = generate_prompt(taxon_info, question, "REASONING_AGENT", item['relevant_knowledge'])

        if "o1" in model:
            result, price = generate_o1_response(prompt, model)
        elif "gpt" in model:
            result, price = generate_chatgpt_response(prompt, model)
        else:
            result = chat_completion(prompt, model)

        total_price += price
        print(prompt)
        print(result)
        print(answer)

        item['agent_result'] = result
        result = result.split("Final Choice:")[-1].lower().strip().strip("unknown").strip().strip(".").strip("]").strip("[").strip(".").strip()
        if len(result) > 1:
            result = result[0]
        try:
            is_acc = (answer in result)
            is_unknown = ("4" in result)
        except Exception as e:
            print(e)
            is_acc = 0

        acc.append(is_acc)
        unknown.append(is_unknown)
        item['acc_agent_result'] = is_acc
        item['unknown_agent_result'] = is_unknown
        data[index]=item

        print("current acc: ", np.mean(acc))
        print("current unknown rate: ", np.mean(unknown))
        print("total price: ", total_price)

    write_json_file(data, output_file)


def parse_args():
    parser = argparse.ArgumentParser(description="Example program to parse arguments.")
    parser.add_argument('--model', default='LLAMA_3_70B', type=str, help="gpt-4o-mini or LLAMA_3_70B or LLAMA_3_8B or Qwen_2_7B or o1-preview or gpt-4o")
    return parser.parse_args()

args = parse_args()
input_file = f'./echoqa_dataset/{args.model}/complementary.json'
output_file = f'./output/{args.model}/ALCUNA/complementary_eval.json'
entity_file = './data/ALCUNA/artificial_entities.json'

# input_file = f'./data/ALCUNA/questions_KD.json'
# ck_output_file = f'./echoqa_dataset/{args.model}/complementary.json'
# internal_evaluation(input_file, ck_output_file, model)  # to obtain internal knowledge
complementary_whole_evaluation(input_file, output_file, './data/ALCUNA/new2old_nms.json', './data/ALCUNA/parent_entities.json', args.model)