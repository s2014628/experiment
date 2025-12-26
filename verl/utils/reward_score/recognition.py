from typing import List, Tuple, Union, Optional, Dict, Any
import torch


DEFAULT_ACTION_CONFIG = {
    "think": ("<think>", "</think>"),
    "tool_call": ("<tool_call>", "</tool_call>"),
    "summary": ("<summary>", "</summary>"),
    "answer": ("<answer>", "</answer>")
}

class TokenRecognizer:
    def __init__(self, tokenizer=None):
        """
        Initialize the TokenRecognizer.
        
        Args:
            tokenizer: A huggingface tokenizer (optional). If provided, can resolve string tokens to IDs.
        """
        self.tokenizer = tokenizer

    def _resolve_ids(self, token: Union[int, str]) -> List[int]:
        """Resolve a token (int or str) to a list of token IDs."""
        if isinstance(token, int):
            return [token]
        if self.tokenizer is None:
            raise ValueError(f"Tokenizer not provided, cannot resolve string token: {token}")
        
        # Try to encode
        ids = self.tokenizer.encode(token, add_special_tokens=False)
        if len(ids) == 0:
            # Fallback: convert_tokens_to_ids (single token assumption, might return UNK)
            tid = self.tokenizer.convert_tokens_to_ids(token)
            if tid == self.tokenizer.unk_token_id and token != self.tokenizer.unk_token:
                 raise ValueError(f"Token '{token}' resolves to UNK or empty")
            return [tid]
        return ids

    def find_intervals(
        self,
        input_ids: Union[List[int], torch.Tensor],
        start_token: Union[int, str],
        end_token: Union[int, str],
        include_boundaries: bool = True,
        allow_nested: bool = False
    ) -> List[Tuple[int, int]]:
        """
        Find intervals between start_token and end_token sequences.
        Returns list of (start, end) tuples using Python slice semantics [start, end).
        """
        # Resolve to sequences (List[int])
        start_seq = self._resolve_ids(start_token)
        end_seq = self._resolve_ids(end_token)
        
        if isinstance(input_ids, torch.Tensor):
            if input_ids.dim() > 1:
                # raise ValueError("input_ids must be 1D")
                input_ids = input_ids.squeeze().tolist()
            else:
                input_ids = input_ids.tolist()
            
        intervals = []
        len_input = len(input_ids)
        len_start = len(start_seq)
        len_end = len(end_seq)
        
        if len_start == 0 or len_end == 0:
            return []

        i = 0
        current_start_idx = -1
        
        # Simple non-nested matching
        while i < len_input:
            # Check for start sequence (if not currently inside a block)
            if current_start_idx == -1:
                if i + len_start <= len_input and input_ids[i:i+len_start] == start_seq:
                    current_start_idx = i
                    i += len_start
                    continue
            
            # Check for end sequence (if currently inside a block)
            if current_start_idx != -1:
                if i + len_end <= len_input and input_ids[i:i+len_end] == end_seq:
                    # Found a pair
                    end_idx = i + len_end # point to after the sequence
                    
                    if include_boundaries:
                        intervals.append((current_start_idx, end_idx))
                    else:
                        s = current_start_idx + len_start
                        e = i
                        if e >= s:
                            intervals.append((s, e))
                        else:
                            # Empty interval handling
                            intervals.append((s, s))
                    
                    current_start_idx = -1
                    i += len_end
                    continue
            
            i += 1
                    
        return intervals

    def segment_batch(
        self,
        input_ids_batch: Union[List[List[int]], List[int], torch.Tensor],
        action_config: Optional[Dict[str, Tuple[Union[int, str], Union[int, str]]]] = None,
        include_boundaries: bool = True
    ) -> List[List[Dict[str, Any]]]:
        if action_config is None:
            action_config = DEFAULT_ACTION_CONFIG

        # Normalize input to List[List[int]]
        if isinstance(input_ids_batch, torch.Tensor):
            if input_ids_batch.dim() == 1:
                input_ids_batch = input_ids_batch.unsqueeze(0).tolist()
            else:
                input_ids_batch = input_ids_batch.tolist()
        elif isinstance(input_ids_batch, list):
            if len(input_ids_batch) > 0 and isinstance(input_ids_batch[0], int):
                input_ids_batch = [input_ids_batch]
        
        batch_results = []
        
        for seq_ids in input_ids_batch:
            found_actions = []
            
            for action_name, (start_token, end_token) in action_config.items():
                intervals = self.find_intervals(
                    seq_ids, 
                    start_token, 
                    end_token, 
                    include_boundaries=include_boundaries
                )
                
                for start, end in intervals:
                    content_ids = seq_ids[start:end]
                    content_text = None
                    if self.tokenizer:
                        content_text = self.tokenizer.decode(content_ids)
                        
                    found_actions.append({
                        "action": action_name,
                        "start_idx": start,
                        "end_idx": end,
                        "token_ids": content_ids,
                        "text": content_text
                    })
            
            found_actions.sort(key=lambda x: x['start_idx'])
            for i, item in enumerate(found_actions):
                item['step'] = i + 1
                
            batch_results.append(found_actions)
            
        return batch_results

if __name__ == '__main__':
    pass
