import json
import pandas as pd
import re

NEW_SYSTEM_PROMPT = """Answer the given question.

**Process Guidelines:**
1. **Reasoning:** You must conduct reasoning inside <think> and </think> first every time you get new information.
2. **Search:** If you lack knowledge, call the search tool: <tool_call>{"name": "search", "arguments": {"query_list": ["query"]}}</tool_call>.
3. **Summarize:** Whenever you receive search results, you must first summarize the key information inside <summary> and </summary> tags before continuing.

**Answering Logic (Knowledge Boundary):**
- **Known:** If you find sufficient information (internally or via search), provide the answer inside <answer> and </answer>.
- **Unknown:** If you do not know the answer and the search results are irrelevant or unhelpful, **DO NOT HALLUCINATE**. Instead, you must strictly reply with: <answer> I don't know </answer>."""

def process_file(input_path, output_jsonl, output_parquet):
    data = []
    print(f"Processing {input_path}...")
    try:
        with open(input_path, 'r') as f:
            for line in f:
                item = json.loads(line)
                prompt_list = item['prompt']
                
                # Logic: Replace the old instruction in the first user message with the new system prompt + question
                if len(prompt_list) > 0 and prompt_list[0]['role'] == 'user':
                    old_content = prompt_list[0]['content']
                    
                    # Try to split by "Question: " which seems to be the separator in the old format
                    if "Question: " in old_content:
                        # Split only on the first occurrence in case the question itself contains it
                        # But wait, looking at the example: "... <answer> Beijing </answer>. Question: What nationality..."
                        # It seems robust.
                        parts = old_content.split("Question: ", 1)
                        # parts[0] is the old instruction
                        # parts[1] is the actual question text
                        question_text = "Question: " + parts[1]
                    else:
                        # Fallback: if we can't find the separator, assume the whole thing is the question 
                        # OR (more likely) the instruction is short.
                        # Given the user provided old prompt, it seems consistent.
                        # Let's check for the end of the example
                        if "</answer>." in old_content:
                             parts = old_content.split("</answer>.", 1)
                             question_text = parts[1].strip()
                        else:
                             print(f"Warning: Could not separate instruction from question in: {old_content[:50]}...")
                             question_text = old_content

                    # Construct new prompt structure
                    # 1. System Prompt
                    # 2. User Question (cleaned)
                    new_prompt_list = [
                        {"role": "system", "content": NEW_SYSTEM_PROMPT},
                        {"role": "user", "content": question_text}
                    ]
                    
                    # Append any subsequent turns
                    if len(prompt_list) > 1:
                        new_prompt_list.extend(prompt_list[1:])
                    
                    item['prompt'] = new_prompt_list
                
                # If structure is different (e.g. already has system), handle or skip?
                # Assuming all follow the observed pattern for now.
                
                data.append(item)

        # Save JSONL
        with open(output_jsonl, 'w') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
                
        # Save Parquet
        df = pd.DataFrame(data)
        df.to_parquet(output_parquet)
        print(f"Success: {input_path} -> {output_jsonl} & {output_parquet} ({len(data)} records)")
        
    except Exception as e:
        print(f"Error processing {input_path}: {e}")

# Paths
train_in = "/data/Search-R1/data/ASearcher/converted/train_standard_formatted_summary_with_priors.jsonl"
train_out_json = "/data/Search-R1/data/ASearcher/converted/train_standard_formatted_summary_with_priors_v2.jsonl"
train_out_pq = "/data/Search-R1/data/ASearcher/converted/train_standard_formatted_summary_with_priors_v2.parquet"

test_in = "/data/Search-R1/data/ASearcher/converted/test_standard_hermes_with_priors.jsonl"
test_out_json = "/data/Search-R1/data/ASearcher/converted/test_standard_hermes_with_priors_v2.jsonl"
test_out_pq = "/data/Search-R1/data/ASearcher/converted/test_standard_hermes_with_priors_v2.parquet"

if __name__ == "__main__":
    process_file(train_in, train_out_json, train_out_pq)
    process_file(test_in, test_out_json, test_out_pq)

