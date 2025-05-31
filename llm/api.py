from openai import OpenAI
from enum import Enum

api_key = ""
url = ""
MAX_LLM_TRY = 5

class ModelTypes(Enum):
    LLAMA_3_70B = "meta-llama/Meta-Llama-3.1-70B-Instruct"
    LLAMA_3_8B = "meta-llama/Meta-Llama-3.1-8B-Instruct"

model_dict = {
    "LLAMA_3_70B": "meta-llama/Llama-3.1-70B-Instruct",
    "LLAMA_3_8B": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "LLAMA_3_405B": "meta-llama/Meta-Llama-3.1-405B-Instruct",
    "Qwen_2_7B": "Qwen/Qwen2-7B-Instruct",
    "Qwen_2_72B": "Qwen/Qwen2-72B-Instruct",
    "Vicuna_13b": "lmsys/vicuna-13b-v1.5"
}

client = OpenAI(
    base_url=url,
    api_key=api_key,
)

def chat_completion(msg, model):
    i=0
    response_message = ""
    while i < MAX_LLM_TRY:
        try:
            completion = client.chat.completions.create(
                model=model_dict[model],
                max_tokens=100,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": msg},
                ]
            )
            response_message = completion.choices[0].message.content
            if len(response_message) > 0:
                break
        except Exception as e:
            i+=1
            print(e)
            msg = msg[:4096]
            continue
        
    return response_message


print(chat_completion("hello", "LLAMA_3_70B"))