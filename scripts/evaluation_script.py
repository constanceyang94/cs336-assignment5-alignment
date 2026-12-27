from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from pathlib import Path

import json

REMOTE_ROOT = "/root"
PROMPT_PATH = f"{REMOTE_ROOT}/cs336_alignment/prompts/r1_zero.prompt"
EVALUATION_DATA_PATH = f"{REMOTE_ROOT}/data/gsm8k/test.jsonl"
OUTPUT_RESULTS_PATH = "/data/output/results_r1_zero_three_shots.jsonl"
ANSWER_SYMBOL = "####"
PROMPT_TYPE = "r1"


def main():
    server = VLLMServer(
        model_id="allenai/OLMo-2-0425-1B",
        gpu=0,
    )

    prompt_template = get_prompt_template()
    evaluation_data = get_evaluation_data()
    evaluation_data = prepare_evaluation_set_w_prompt(prompt_template, evaluation_data)
    prompts = [e["prompt"] for e in evaluation_data]
    sampling_params = {
        "temperature": 1.0,
        "max_tokens": 512,
        "n": 1,
        "seed": 0,
    }
    if PROMPT_TYPE == "r1":
        sampling_params["stop"] = ["</answer>"]
        sampling_params["include_stop_str_in_output"] = True
    print("Sampleing params is " + str(sampling_params))

    try:
        server.start()
        results = server.generate_completions(
            prompts=prompts,
            sampling_params=sampling_params,
        )
        final_grades = []
        for i in range(len(results)):
            response = results[i].text
            ground_truth = evaluation_data[i]["answer"].split(ANSWER_SYMBOL)[-1].strip()
            if PROMPT_TYPE == "r1":
                grade = r1_zero_reward_fn(response, ground_truth)
            else: 
                grade = question_only_reward_fn(response, ground_truth)
            final_grades.append(grade)
            evaluation_data[i]["response"] = response
            evaluation_data[i]["grade"] = grade
        summarize_grading(final_grades)
        eyeballing_examples(final_grades, evaluation_data)
        save_response_results(evaluation_data)
    finally:
        server.stop()


def summarize_grading(final_grades: list[dict]):
    n = len(final_grades)
    fmt_acc = sum(g["format_reward"] for g in final_grades) / n
    ans_acc = sum(g["answer_reward"] for g in final_grades) / n
    cat_11 = sum(
        1 for r in final_grades if r["format_reward"] == 1 and r["answer_reward"] == 1
    )
    cat_10 = sum(
        1 for r in final_grades if r["format_reward"] == 1 and r["answer_reward"] == 0
    )
    cat_00 = sum(
        1 for r in final_grades if r["format_reward"] == 0 and r["answer_reward"] == 0
    )

    print(f"Total: {n} | format_acc: {fmt_acc:.3f} | answer_acc: {ans_acc:.3f}")
    print(
        f"(fmt=1, ans=1): {cat_11} | (fmt=1, ans=0): {cat_10} | (fmt=0, ans=0): {cat_00}"
    )


def eyeballing_examples(final_grades: list[dict], evaluation_dataset: list[dict]):
    cat_10_indices = [
        i
        for i, g in enumerate(final_grades)
        if g["format_reward"] == 1 and g["answer_reward"] == 0
    ]
    cat_00_indices = [
        i
        for i, g in enumerate(final_grades)
        if g["format_reward"] == 0 and g["answer_reward"] == 0
    ]
    print("Eyeballing format reward correct but answer reward wrong examples")
    for d in [evaluation_dataset[i] for i in cat_10_indices[:10]]:
        print("Question is " + d["question"])
        print("Response is " + d["response"])
        print("Answer is " + d["answer"])
    print("--------------------------------------------------")
    print("Eyeballing format reward wrong and answer reward wrong examples")
    for d in [evaluation_dataset[i] for i in cat_00_indices[:10]]:
        print("Question is " + d["question"])
        print("Response is " + d["response"])
        print("Answer is " + d["answer"])


def save_response_results(evaluation_dataset: list[dict]):
    Path(OUTPUT_RESULTS_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_RESULTS_PATH, "w", encoding="utf-8") as f:
        for d in evaluation_dataset:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def prepare_evaluation_set_w_prompt(
    prompt_template: str, evaluation_dataset: list[dict[str, str]]
):
    for item in evaluation_dataset:
        cur_question = item["question"]
        prompt = prompt_template.format(question=cur_question)
        item["prompt"] = prompt
    return evaluation_dataset


def get_evaluation_data():
    evaluation_dataset = []
    with open(EVALUATION_DATA_PATH, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            evaluation_dataset.append(json.loads(line))
    return evaluation_dataset


def get_prompt_template():
    with open(PROMPT_PATH, "r") as f:
        prompt_template = f.read()
    return prompt_template


if __name__ == "__main__":
    main()
