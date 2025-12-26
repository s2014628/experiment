import json
import pandas as pd
import os

# Define paths
TRAIN_SRC = "/data/Search-R1/data/ASearcher/converted/train_standard_formatted.jsonl"
TEST_SRC = "/data/Search-R1/data/ASearcher/converted/test_standard_hermes.jsonl"

TRAIN_DST_JSONL = "/data/Search-R1/data/ASearcher/converted/train_standard_formatted_summary.jsonl"
TRAIN_DST_PARQUET = "/data/Search-R1/data/ASearcher/converted/train_standard_formatted_summary.parquet"

TEST_DST_JSONL = "/data/Search-R1/data/ASearcher/converted/test_standard_hermes_summary.jsonl"
TEST_DST_PARQUET = "/data/Search-R1/data/ASearcher/converted/test_standard_hermes_summary.parquet"

# Original prompt prefix to match (to ensure we are replacing the right thing)
# We will match the static part before "Question:"
OLD_PROMPT_PART = "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. After reasoning, if you find you lack some knowledge, you can call the search tool using the following format: <tool_call>{\"name\": \"search\", \"arguments\": {\"query_list\": [\"query\"]}}</tool_call>. You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>."

# New prompt part with summary instruction
NEW_PROMPT_PART = "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. After reasoning, if you find you lack some knowledge, you can call the search tool using the following format: <tool_call>{\"name\": \"search\", \"arguments\": {\"query_list\": [\"query\"]}}</tool_call>. **Whenever you receive search results, you must first summarize the key information inside <summary> and </summary> tags before continuing your reasoning.** You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>."

def process_file(src_path, dst_jsonl_path, dst_parquet_path):
    print(f"Processing {src_path}...")
    data_list = []
    
    with open(src_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            
            # Locate the user prompt
            if "prompt" in item and isinstance(item["prompt"], list) and len(item["prompt"]) > 0:
                user_msg = item["prompt"][0]
                if user_msg["role"] == "user":
                    content = user_msg["content"]
                    
                    # Replace the old instruction with the new one
                    # We use replace to keep the "Question: ..." part intact
                    # Note: We need to handle potential slight variations or escaping
                    # Simplified approach: Split by "Question:" and reconstruct
                    
                    if "Question:" in content:
                        parts = content.split("Question:", 1)
                        # Reconstruct with new instruction prefix + original question part
                        new_content = NEW_PROMPT_PART + " Question:" + parts[1]
                        item["prompt"][0]["content"] = new_content
                    else:
                        print(f"Warning: 'Question:' not found in content: {content[:50]}...")
            
            data_list.append(item)
            
    # Save as JSONL
    print(f"Saving to {dst_jsonl_path}...")
    with open(dst_jsonl_path, 'w', encoding='utf-8') as f:
        for item in data_list:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    # Save as Parquet
    print(f"Saving to {dst_parquet_path}...")
    df = pd.DataFrame(data_list)
    # Parquet requires specific types usually, object types for complex structs
    df.to_parquet(dst_parquet_path)
    print("Done.")

if __name__ == "__main__":
    process_file(TRAIN_SRC, TRAIN_DST_JSONL, TRAIN_DST_PARQUET)
    process_file(TEST_SRC, TEST_DST_JSONL, TEST_DST_PARQUET)

