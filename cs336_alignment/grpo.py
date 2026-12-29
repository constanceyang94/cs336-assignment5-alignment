from collections.abc import Callable
from typing import Literal

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    PreTrainedTokenizerBase,
)


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    train_batch: dict[str, torch.Tensor] = {}
    tokenized_prompt: list[list[int]] = [
        tokenizer.encode(prompt) for prompt in prompt_strs
    ]
    tokenized_output: list[list[int]] = [
        tokenizer.encode(output) for output in output_strs
    ]
    input_ids = [
        torch.tensor(a + b) for a, b in zip(tokenized_prompt, tokenized_output)
    ]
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


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    probs_dict: dict[str, torch.Tensor] = {}
    output_logits = model(input_ids).logits
    log_probs = torch.log_softmax(output_logits, dim=-1)
    probs_dict["log_probs"] = log_probs.gather(
        dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)
    if return_token_entropy:
        probs_dict["token_entropy"] = torch.sum(
            -(log_probs * torch.exp(log_probs)), dim=-1
        )
    return probs_dict


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    rewards = [
        reward_fn(response, ground_truth)
        for response, ground_truth in zip(rollout_responses, repeated_ground_truths)
    ]
    returned_rewards = torch.tensor([reward_dict["reward"] for reward_dict in rewards])
    stats_dict: dict[str, float] = {}
    stats_dict["reward/mean"] = sum(
        [reward_dict["reward"] for reward_dict in rewards]
    ) / len(rewards)
    stats_dict["format_reward/mean"] = sum(
        [reward_dict["format_reward"] for reward_dict in rewards]
    ) / len(rewards)
    stats_dict["answer_reward/mean"] = sum(
        [reward_dict["answer_reward"] for reward_dict in rewards]
    ) / len(rewards)
    return (returned_rewards, stats_dict)


def compute_group_normalized_rewards_grpo(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    raw_rewards = raw_rewards.reshape(-1, group_size)
    mean_rewards = raw_rewards.mean(dim=-1, keepdim=True)
    std_rewards = raw_rewards.std(dim=-1, keepdim=True)
    if baseline == "mean":
        raw_rewards -= mean_rewards
    if advantage_normalizer == "std":
        raw_rewards /= std_rewards + advantage_eps
    elif advantage_normalizer == "mean":
        raw_rewards /= mean_rewards + advantage_eps
    raw_rewards = raw_rewards.reshape(-1)

    stats_dict = {}
    stats_dict["mean"] = raw_rewards.mean().item()
    stats_dict["std"] = raw_rewards.std().item()
    stats_dict["max"] = raw_rewards.max().item()
    stats_dict["min"] = raw_rewards.min().item()
    return (raw_rewards, stats_dict)
