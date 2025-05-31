import json
import random

def slightly_modify_number(number_str):
    # Convert the string to a float
    number = float(number_str)
    
    # Define a small change factor (e.g., 1% of the number)
    change_factor = 1.5
    
    # Calculate a random change within the range [-change_factor, change_factor]
    change = random.uniform(0, change_factor) * number
    
    # Apply the change to the number
    modified_number = number + change
    
    # Return the modified number as a string
    return f"{modified_number:.4f}"

def modify_string_array(strings):
    modified_strings = []
    
    for string in strings:
        # Split the string into number and unit
        if " " in string:
            parts = string.split(' ', 1)
            number_str = parts[0]
            unit = parts[1]
        else:
            parts = string.split(' ', 1)
            number_str = parts[0]
            unit = ""      
        # Modify the number
        modified_number_str = slightly_modify_number(number_str)
        
        # Recombine the modified number with the unit
        modified_string = f"{modified_number_str} {unit}".strip()
        modified_strings.append(modified_string.strip())
    
    return modified_strings


def get_random_items(lst, num_items=-1):
    # Determine the number of items to return, which is between 1 and 4
    if num_items == -1:
        num_items = random.randint(1, 4)
    
    # Ensure the number of items does not exceed the length of the list
    num_items = min(num_items, len(lst))
    
    # Select a random subset of items from the list
    selected_items = random.sample(lst, num_items)
    
    return selected_items


def read_json_file(file_path):
    """
    Reads a JSON file and returns the data as a Python object.
    
    Args:
    file_path (str): The path to the JSON file.
    
    Returns:
    dict: The data from the JSON file.
    """
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data


def read_jsonl_file(file_path):
    """
    Reads a JSONL file and returns a list of JSON objects.
    
    Args:
    file_path (str): The path to the JSONL file.
    
    Returns:
    list: A list of dictionaries, each representing a JSON object from a line.
    """
    json_objects = []
    with open(file_path, 'r') as file:
        for line in file:
            json_objects.append(json.loads(line))
    return json_objects


def write_json_file(data, file_path):
    """
    Writes data to a JSON file.
    
    Args:
    data (dict): The data to write to the JSON file.
    file_path (str): The path to the JSON file.
    """
    with open(file_path, 'w') as file:
        json.dump(data, file, indent=4)


def write_jsonl_file(data, file_path):
    """
    Writes a list of JSON objects to a JSONL file.
    
    Args:
    data (list): A list of dictionaries, each representing a JSON object.
    file_path (str): The path to the JSONL file.
    """
    with open(file_path, 'w') as file:
        for obj in data:
            file.write(json.dumps(obj) + '\n')


