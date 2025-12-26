#!/usr/bin/env python3
"""
更新数据文件中的 system prompt
"""
import json
import sys
from pathlib import Path
import pandas as pd

NEW_SYSTEM_PROMPT = """Answer the given question.



**Process Guidelines:**

1. **Reasoning:** You must conduct reasoning inside <think> and </think> first.

2. **Search:** If you lack knowledge, call the search tool: <tool_call>{"name": "search", "arguments": {"query_list": ["query"]}}</tool_call>.

3. **Summarize (MANDATORY):** IMMEDIATELY after receiving search results (<tool_response>), you MUST summarize the key findings inside <summary> and </summary> tags. This is required before proceeding to the final answer.



**Standard Interaction Example:**

User: [Question]

Assistant: <tool_call>{...}</tool_call>

Environment: <tool_response>{...}</tool_response>

Assistant: <summary>The search results indicate that [Key Info]...</summary>

Assistant: <answer>[Final Answer]</answer>



**Answering Logic (Knowledge Boundary):**

- **Known:** If you find sufficient information, provide the answer inside <answer> and </answer>.

- **Unknown:** If you do not know the answer and search is unhelpful, strictly reply with: <answer> I don't know </answer>."""


def update_system_prompt(data):
    """更新数据中的 system prompt"""
    if 'prompt' in data and isinstance(data['prompt'], list):
        # 查找并更新 system 消息
        for msg in data['prompt']:
            if isinstance(msg, dict) and msg.get('role') == 'system':
                msg['content'] = NEW_SYSTEM_PROMPT
                break
        else:
            # 如果没有找到 system 消息，在开头添加
            data['prompt'].insert(0, {'role': 'system', 'content': NEW_SYSTEM_PROMPT})
    return data


def process_file(input_jsonl_path, output_jsonl_path, output_parquet_path):
    """处理单个文件"""
    print(f"处理文件: {input_jsonl_path}")
    
    data_list = []
    
    # 读取 jsonl
    with open(input_jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line.strip())
                updated_data = update_system_prompt(data)
                data_list.append(updated_data)
            except json.JSONDecodeError as e:
                print(f"警告: 第 {line_num} 行 JSON 解析失败: {e}")
                continue
    
    print(f"读取了 {len(data_list)} 条数据")
    
    # 保存新的 jsonl
    print(f"保存 JSONL 到: {output_jsonl_path}")
    with open(output_jsonl_path, 'w', encoding='utf-8') as f:
        for data in data_list:
            f.write(json.dumps(data, ensure_ascii=False) + '\n')
    
    # 保存 parquet
    print(f"保存 Parquet 到: {output_parquet_path}")
    df = pd.DataFrame(data_list)
    df.to_parquet(output_parquet_path, index=False, engine='pyarrow')
    
    print(f"完成! 共处理 {len(data_list)} 条数据\n")


def main():
    # 定义输入和输出文件路径
    files = [
        {
            'input': '/data/Search-R1/data/ASearcher/converted/train_standard_formatted_summary_with_priors_v2.jsonl',
            'output_jsonl': '/data/Search-R1/data/ASearcher/converted/train_standard_formatted_summary_with_priors_v3.jsonl',
            'output_parquet': '/data/Search-R1/data/ASearcher/converted/train_standard_formatted_summary_with_priors_v3.parquet'
        },
        {
            'input': '/data/Search-R1/data/ASearcher/converted/test_standard_hermes_with_priors_v2.jsonl',
            'output_jsonl': '/data/Search-R1/data/ASearcher/converted/test_standard_hermes_with_priors_v3.jsonl',
            'output_parquet': '/data/Search-R1/data/ASearcher/converted/test_standard_hermes_with_priors_v3.parquet'
        }
    ]
    
    for file_info in files:
        input_path = Path(file_info['input'])
        if not input_path.exists():
            print(f"错误: 文件不存在: {input_path}")
            continue
        
        # 确保输出目录存在
        Path(file_info['output_jsonl']).parent.mkdir(parents=True, exist_ok=True)
        Path(file_info['output_parquet']).parent.mkdir(parents=True, exist_ok=True)
        
        process_file(
            file_info['input'],
            file_info['output_jsonl'],
            file_info['output_parquet']
        )


if __name__ == '__main__':
    main()




