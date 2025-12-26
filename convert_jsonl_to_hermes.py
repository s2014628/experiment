import json
import os
import pandas as pd

def convert_prompt(content):
    old_instruction = "you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>."
    new_instruction = (
        "you can call the search tool using the following format: "
        "<tool_call>{\"name\": \"search\", \"arguments\": {\"query_list\": [\"query\"]}}</tool_call>."
    )
    if old_instruction in content:
        return content.replace(old_instruction, new_instruction)
    return content

def convert_jsonl(input_path, output_path):
    print(f"Converting {input_path} to {output_path}...")
    data_list = []
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        
        for line in fin:
            data = json.loads(line)
            prompts = data.get('prompt', [])
            
            modified = False
            for msg in prompts:
                if msg['role'] == 'user':
                    new_content = convert_prompt(msg['content'])
                    if new_content != msg['content']:
                        msg['content'] = new_content
                        modified = True
            
            fout.write(json.dumps(data) + '\n')
            data_list.append(data)
            
    print(f"Conversion complete. Saved {len(data_list)} records.")
    
    # Also save as parquet for training convenience
    parquet_path = output_path.replace('.jsonl', '.parquet')
    print(f"Saving to Parquet: {parquet_path}...")
    df = pd.DataFrame(data_list)
    df.to_parquet(parquet_path)
    print("Done.")

if __name__ == "__main__":
    input_file = "/data/Search-R1/data/ASearcher/converted/test_standard.jsonl"
    output_file = "/data/Search-R1/data/ASearcher/converted/test_standard_hermes.jsonl"
    
    if os.path.exists(input_file):
        convert_jsonl(input_file, output_file)
    else:
        print(f"Input file not found: {input_file}")

