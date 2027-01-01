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


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if importance_reweighting_method != "none":
        raise NotImplementedError
    stats_dict = {}
    raw_rewards_or_advantages = raw_rewards_or_advantages.reshape(-1, 1)
    per_token_loss = -raw_rewards_or_advantages * policy_log_probs
    return (per_token_loss, stats_dict)


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    if loss_normalization != "sequence":
        raise NotImplementedError
    mask = mask.float()
    loss_mircrobatch = per_token_policy_gradient_loss * mask
    loss_mircrobatch = torch.sum(loss_mircrobatch, dim=-1) / torch.sum(mask, dim=-1)
    loss_mircrobatch = loss_mircrobatch.mean()
    return loss_mircrobatch


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    stats_dict = {}
    batch_loss = torch.tensor(0.0)
    train_batch = tokenize_prompt_and_output(
        repeated_prompts, rollout_responses, tokenizer
    )
    input_ids = train_batch["input_ids"]
    labels = train_batch["labels"]
    response_mask = train_batch["response_mask"]
    microbatch_size = len(input_ids) // gradient_accumulation_steps
    for i in range(0, len(input_ids), microbatch_size):
        inputs_microbatch = input_ids[i : i + microbatch_size]
        labels_microbatch = labels[i : i + microbatch_size]
        response_mask_microbatch = response_mask[i : i + microbatch_size]
        repeated_ground_truths_microbatch = repeated_ground_truths[
            i : i + microbatch_size
        ]
        response_microbatch = rollout_responses[i : i + microbatch_size]
        print("inputs_microbatch")
        print(inputs_microbatch)
        probs = get_response_log_probs(model, inputs_microbatch, labels_microbatch)
        rewards, stats_r = compute_rollout_rewards(
            reward_fn, response_microbatch, repeated_ground_truths_microbatch
        )
        normalized_rewards, stats_nr = compute_group_normalized_rewards_grpo(
            rewards, group_size, baseline, advantage_eps, advantage_normalizer
        )
        per_token_loss, stats_ptl = compute_policy_gradient_loss(
            normalized_rewards,
            probs["log_probs"],
            importance_reweighting_method,
            old_log_probs,
            cliprange,
            response_mask_microbatch,
        )
        aggregated_loss = aggregate_loss_across_microbatch(
            per_token_loss,
            response_mask_microbatch,
            loss_normalization,
            normalization_constant,
        )
        mean_loss = aggregated_loss / gradient_accumulation_steps
        batch_loss += mean_loss.detach()
        mean_loss.backward()
    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()
    return (batch_loss, stats_dict)
