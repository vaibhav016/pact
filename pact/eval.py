import os
import torch
from tqdm import tqdm
from trl import TrlParser, ModelConfig
import wandb
from peft import PeftModel
from time import perf_counter
from math_verify import parse, verify
from math_verify.errors import TimeoutException
import re
from accelerate import PartialState
from accelerate.utils import gather_object
from transformers.utils.logging import disable_progress_bar

from utils import set_random_seed, get_model_and_tokenizer, get_dataset
from agrpo_config import AGRPOConfig
from generate import generate
from rewards import verify_equation, parse_ans

dist_state = PartialState()


def grade_completion(comp, example, dataset_name):
    if dataset_name.startswith("countdown"):
        eq_matches = re.findall(r"([^=\n]+=.*)$", comp, re.MULTILINE)
        eq_text = eq_matches[-1] if eq_matches else ""
        return verify_equation(eq_text, example["target"], example["nums"])

    if dataset_name.startswith("sudoku"):
        # A 4x4 grid is POSITIONAL, not numeric: cell i is (row i//4, col i%4). zfill() left-pads, so a short answer
        # (the greedy sampler drops a digit when it runs to the length cap) shifted EVERY cell right by one and scored
        # at chance -- it cost PACT ~16 pts at len 384 and ~1 pt at 256 (notes/SUDOKU.md 5b). Right-pad instead: missing
        # cells are simply wrong ('0' never matches a solution digit, which are 1-4). Fixed 2026-08-25 per user
        # ("128/256/512 without any eval bugs"). NOTE: rewards.py:sudoku_correctness_reward keeps zfill deliberately --
        # it is the TRAINING reward and all reported runs were trained with it; changing it would break faithfulness.
        comp = comp.ljust(16, "0")[:16]
        empty = match = 0
        for i in range(16):
            if example["puzzle"][i] == "0":
                empty += 1
                if example["answer"][i] == comp[i]:
                    match += 1
        return match / empty

    if dataset_name.startswith("mbpp"):
        from code_tasks import grade_mbpp
        return grade_mbpp(comp, example)
    if dataset_name.startswith("humaneval"):
        from code_tasks import grade_humaneval
        return grade_humaneval(comp, example)
    if dataset_name.startswith("gsm"):
        if first_num := re.search(r"\d+", comp):
            comp = first_num.group(0)
    parsed_comp = parse(f"${comp}$")
    parsed_gold = parse(f"${example['answer']}$")
    try:
        return verify(parsed_gold, parsed_comp)
    except TimeoutException:
        print(f"Verification timed out for {comp=} and {example['answer']=}")
        return False


def eval_loop(model, dataset, tokenizer, agrpo_config):
    num_correct = num_examples = total_length = 0

    ans_col = "target" if agrpo_config.dataset.startswith("countdown") else "answer"
    wandb_table = wandb.Table(columns=["prompt", "completion", "true_ans", "is_correct"])

    for i, batch in enumerate(tqdm(dataset, desc="Evaluating...", disable=not dist_state.is_main_process)):
        prompts = batch["prompt"].copy()
        if conversational := isinstance(prompts[0], list):
            prompts = [p[-1]["content"] for p in prompts]
        answers = batch[ans_col].copy()
        B = len(prompts)        
        start_time = perf_counter()
        with dist_state.split_between_processes(batch, apply_padding=True) as local_batch:
            if conversational:
                local_inputs = tokenizer.apply_chat_template(
                    local_batch["prompt"],
                    add_generation_prompt=True,
                    tokenize=True,
                    padding=True,
                    return_tensors="pt",
                    return_dict=True,
                )
            else:
                local_inputs = tokenizer(local_batch["prompt"], padding=True, return_tensors="pt")
            input_ids = local_inputs["input_ids"].to(dist_state.device)
            prompt_mask = local_inputs["attention_mask"].to(dist_state.device)
            
            local_generated_ids = generate(model, input_ids, agrpo_config, attention_mask=prompt_mask, mode="ids_only")

            completion_ids = local_generated_ids[:, input_ids.size(1):]
            lengths = (completion_ids != tokenizer.eos_token_id).sum(dim=1).tolist()
            completions = tokenizer.batch_decode(completion_ids, skip_special_tokens=False)

            # ignore padded examples created by split_between_processes
            if (extras := B % dist_state.num_processes) and dist_state.process_index >= extras:
                completions = completions[:-1]
                lengths = lengths[:-1]

            correct = []
            for j in range(len(completions)):
                comp = parse_ans(completions[j])
                example = {k: v[j] for k, v in batch.items()}
                is_correct = grade_completion(comp, example, agrpo_config.dataset)
                correct.append(is_correct)
        
        # gather results from all processes
        completions = gather_object(completions)
        total_length += sum(gather_object(lengths))
        correct = gather_object(correct)
        num_correct += sum(correct)
        num_examples += B
        assert B == len(completions) == len(correct)
        end_time = perf_counter()

        if dist_state.is_main_process:
            for j in range(B):
                wandb_table.add_data(
                    prompts[j],
                    completions[j],
                    answers[j],
                    correct[j]
                )

            if "wandb" in (agrpo_config.report_to or []):      # LFPO-repro: no wandb.log without wandb.init (report_to none)
                wandb.log({
                    "accuracy": (sum(correct) / B) * 100,
                    "gen_time_per_response": (end_time - start_time) / B,
                    **({"completions": wandb_table} if i == 0 else {})
                })
            elif i % 5 == 0:
                print(f"[eval] batch {i}: acc {100.0 * sum(correct) / B:.1f}% ({sum(correct)}/{B}), running {100.0 * num_correct / num_examples:.2f}% over {num_examples}, {(end_time - start_time) / B:.2f}s/example", flush=True)
    
    return {
        "final_accuracy": (num_correct / num_examples) * 100,
        "num_correct": num_correct,
        "num_examples": num_examples,
        "avg_response_length": total_length / num_examples,
        "completions": wandb.Table(wandb_table.columns, wandb_table.data),
    }


def main(agrpo_config, model_config):
    if not dist_state.is_main_process:
        disable_progress_bar()

    set_random_seed(agrpo_config.seed)
    model, tokenizer = get_model_and_tokenizer(model_config, device_map=dist_state.device)

    if agrpo_config.resume_from_checkpoint:
        model = PeftModel.from_pretrained(model, agrpo_config.resume_from_checkpoint)
    # PACT decoupled order head: LFPO_ORDHEAD=<checkpoint dir> loads pact_ordhead.pt and (with --unmasking confidence_head)
    # decodes ranking by confidence + g (PACT.md Part V #3). Without the env var nothing changes.
    if os.environ.get("LFPO_ORDHEAD"):
        import torch.nn as _nn
        from fast_paths import find_transformer as _ft
        _sd = __import__("torch").load(os.path.join(os.environ["LFPO_ORDHEAD"], "pact_ordhead.pt"), map_location="cpu")
        _tr = _ft(model)
        _oh = _nn.Linear(_sd["weight"].shape[1], 1)
        _oh.load_state_dict(_sd); _oh.to(dist_state.device)
        _tr.add_module("pact_ordhead", _oh)
        if dist_state.is_main_process:
            print(f"[eval] loaded PACT order head from {os.environ['LFPO_ORDHEAD']} (unmasking={agrpo_config.unmasking})")
    model.eval()
    if agrpo_config.torch_compile:
        model = torch.compile(model)

    dataset = get_dataset(agrpo_config, tokenizer)
    # LFPO-repro: optional deterministic sharding of the eval set over independent 1-GPU jobs (≤2 h rule):
    #   LFPO_SHARD=k LFPO_NUM_SHARDS=n keeps examples with index % n == k; combine with scripts/combine_eval_shards.py.
    _shard, _nshards = int(os.environ.get("LFPO_SHARD", "0")), int(os.environ.get("LFPO_NUM_SHARDS", "1"))
    if _nshards > 1:
        _keep = [i for i in range(len(dataset)) if i % _nshards == _shard]
        dataset = dataset.select(_keep)
        if dist_state.is_main_process:
            print(f"[eval] shard {_shard}/{_nshards}: {len(dataset)} examples")
    dataset = dataset.batch(agrpo_config.per_device_eval_batch_size * dist_state.num_processes)

    if dist_state.is_main_process and "wandb" in agrpo_config.report_to:
        wandb.init(
            project="agrpo-eval",
            config={**vars(agrpo_config), **vars(model_config)},
            name=agrpo_config.run_name
        )
        
    res = eval_loop(model, dataset, tokenizer, agrpo_config)

    if dist_state.is_main_process:
        if "wandb" in agrpo_config.report_to:
            wandb.log(res)
            wandb.finish()
        print("-" * 30 + " Evaluation finished " + "-" * 30)
        print(f"Final accuracy: {res['final_accuracy']:.2f}%")
        print(f"Correct predictions: {res['num_correct']}")
        print(f"Total examples evaluated: {res['num_examples']}")
        print(f"Average response length: {res['avg_response_length']:.2f}")
        print("-" * 81)
        # LFPO-repro: machine-readable per-shard results (+ per-example rows) for scripts/combine_eval_shards.py
        if os.environ.get("LFPO_EVAL_OUT"):
            import json
            rows = [dict(zip(res["completions"].columns, r)) for r in res["completions"].data]
            out = {"final_accuracy": res["final_accuracy"], "num_correct": int(res["num_correct"]), "num_examples": int(res["num_examples"]),
                   "avg_response_length": res["avg_response_length"], "shard": _shard, "num_shards": _nshards,
                   "dataset": agrpo_config.dataset, "max_completion_length": agrpo_config.max_completion_length,
                   "sampling_steps": agrpo_config.sampling_steps, "block_length": agrpo_config.block_length,
                   "temperature": agrpo_config.temperature, "unmasking": agrpo_config.unmasking,
                   "checkpoint": str(agrpo_config.resume_from_checkpoint), "model": model_config.model_name_or_path,
                   "samples": rows}
            with open(os.environ["LFPO_EVAL_OUT"], "w") as f:
                json.dump(out, f)
            print(f"[eval] wrote {os.environ['LFPO_EVAL_OUT']}")


if __name__ == "__main__":
    import sys
    from legacy_keys import translate_argv
    sys.argv = translate_argv(sys.argv)  # research-era dofb_* keys -> pact_*
    parser = TrlParser((AGRPOConfig, ModelConfig))
    agrpo_config, model_config = parser.parse_args_and_config()
    main(agrpo_config=agrpo_config, model_config=model_config)
