import pandas as pd
import numpy as np
import os

def convert_prompt(content):
    old_instruction = "you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>."
    new_instruction = (
        "you can call the search tool using the following format: "
        "<tool_call>{\"name\": \"search\", \"arguments\": {\"query_list\": [\"query\"]}}</tool_call>."
    )
    if old_instruction in content:
        return content.replace(old_instruction, new_instruction)
    return content

def process_file(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"Processing {file_path}...")
    df = pd.read_parquet(file_path)
    
    modified_count = 0
    
    # 假设 'prompt' 列包含消息列表
    # 我们需要创建一个新的列表来替换旧的，因为 pandas 中直接修改对象可能受 copy/view 影响
    new_prompts_column = []
    
    for prompts in df['prompt']:
        new_prompts = []
        is_modified = False
        
        # prompts 应该是一个字典列表 (ndarray of dicts or list of dicts)
        for msg in prompts:
            # 复制消息字典以避免副作用
            new_msg = msg.copy()
            if new_msg.get('role') == 'user':
                original_content = new_msg.get('content', '')
                new_content = convert_prompt(original_content)
                if new_content != original_content:
                    new_msg['content'] = new_content
                    is_modified = True
            new_prompts.append(new_msg)
        
        new_prompts_column.append(np.array(new_prompts)) # 保持 numpy array 格式以防万一
        if is_modified:
            modified_count += 1

    df['prompt'] = new_prompts_column
    
    print(f"Updated {modified_count} rows in {file_path}")
    df.to_parquet(file_path)

if __name__ == "__main__":
    train_file = "/data/Search-R1/data/ASearcher/converted/train_standard_formatted.parquet"
    test_file = "/data/Search-R1/data/ASearcher/converted/test_standard.parquet"
    
    process_file(train_file)
    process_file(test_file)

