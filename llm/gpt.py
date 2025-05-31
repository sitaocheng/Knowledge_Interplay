from openai import OpenAI

api_key = ""
MAX_TRY_TIME = 5

client = OpenAI(api_key=api_key)

def openai_unit_price(model_name, token_type="prompt"):
    if 'gpt-4' in model_name:
        if token_type == "prompt":
            unit = 0.03
        elif token_type == "completion":
            unit = 0.06
        else:
            raise ValueError("Unknown type")
    elif 'gpt-3.5-turbo' in model_name:
        unit = 0.002
    elif 'davinci' in model_name:
        unit = 0.02
    elif 'curie' in model_name:
        unit = 0.002
    elif 'babbage' in model_name:
        unit = 0.0005
    elif 'ada' in model_name:
        unit = 0.0004
    elif 'o1' in model_name:
        if token_type == "prompt":
            unit = 0.015
        elif token_type == "completion":
            unit = 0.06
    else:
        unit = -1
    return unit


def calc_cost_w_tokens(total_tokens: int, model_name: str):
    unit = openai_unit_price(model_name, token_type="completion")
    return round(unit * total_tokens / 1000, 4)


def calc_cost_w_prompt(total_tokens: int, model_name: str):
    # 750 words == 1000 tokens
    unit = openai_unit_price(model_name)
    return round(unit * total_tokens / 1000, 4)
    

def generate_chatgpt_response(prompt, model="gpt-3.5-turbo"):
    i=0
    result = ""

    while i< MAX_TRY_TIME:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ]
            )
            result = response.choices[0].message.content.strip()
            break
        except Exception as e:
            # Print any errors that occur
            print(f"An error occurred: {e}")
            i+=1
            continue

    total_prompt_tokens = response.usage.prompt_tokens
    total_completion_tokens = response.usage.completion_tokens
    # return result
    return result, calc_cost_w_tokens(total_prompt_tokens, model) + calc_cost_w_prompt(
        total_completion_tokens, model)


def generate_o1_response(prompt, model="gpt-3.5-turbo"):
    i=0
    result = ""
    response = None
    while i< MAX_TRY_TIME:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[ {"role": "user", "content": prompt}]
            )
            result = response.choices[0].message.content.strip()
            break
        except Exception as e:
            # Print any errors that occur
            print(f"An error occurred: {e}")
            i+=1
            continue
    if response == None:
        return "", 0
    total_prompt_tokens = response.usage.prompt_tokens
    total_completion_tokens = response.usage.completion_tokens
    # return result
    return result, calc_cost_w_tokens(total_prompt_tokens, model) + calc_cost_w_prompt(
        total_completion_tokens, model)





if __name__ == "__main__":
    # Example prompt
    user_prompt = "What is the capital of France?"
    
    # Get response from ChatGPT
    response1 = generate_o1_response(user_prompt, "o1-preview")
    response2 = generate_chatgpt_response(user_prompt, "gpt-4o")
    
    print(f"Response from ChatGPT: {response1}")
    print(f"Response from ChatGPT: {response2}")
