import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from torch.nn.utils.rnn import pad_sequence


def get_model_and_tokenizer(model_id_or_dir: str, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        device_map=device,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager" if device == "cpu" else "flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    return model, tokenizer


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    train_batch: dict[str, torch.Tensor] = {}
    tokenized_prompt: list[list[int]] = [tokenizer.encode(prompt) for prompt in prompt_strs]
    tokenized_output: list[list[int]] = [tokenizer.encode(output) for output in output_strs]
    input_ids = [torch.tensor(a + b) for a, b in zip(tokenized_prompt, tokenized_output)]
    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=0)
    
    zeros = torch.zeros(input_ids.size(0), 1, dtype=torch.int)
    labels = torch.cat([input_ids[:, 1:], zeros], dim=1)
    
    is_prompt = [[False] * (len(seq) - 1) for seq in tokenized_prompt]
    is_response = [[True] * len(seq) for seq in tokenized_output]
    response_mask = [torch.tensor(a + b) for a, b in zip(is_prompt, is_response)]
    response_mask = pad_sequence(response_mask, batch_first=True, padding_value=0)
    
    train_batch["input_ids"] = input_ids[:, :-1]
    train_batch["labels"] = labels[:, :-1]
    train_batch["response_mask"] = response_mask
    return train_batch
