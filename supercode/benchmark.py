# libraries
import torch
import ast, re
from datasets import load_dataset # load datasets from Hugging Face

#from human_eval.data import read_problems

# importing my functions from other files
from supercode.src.agent import Agent
from supercode.src.tools.completion_processing import *
from supercode.src.tools.tools import *

# importing variables from the config file
from supercode.src.configs.parse_config import *
from supercode.src.configs.system_prompts import *


# ---------------------------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------------------------- #
# ---------------------------------------------------------------------------------------------- #
def run_benchmark(agent, model_id, benchmark_args):
    # ----------------------------------------------------------------------------------------------
    # load vars
    benchmark_path = benchmark_args["name"]
    bench_name = benchmark_path[benchmark_path.find("/")+1:] # NB: benchmark_path="openai/openai_humaneval")
    baseline = benchmark_args["baseline"]
    bench_subset = benchmark_args["subset"] # optional argument, some benchmarks are divided in subsets
    check_single_task = benchmark_args["check_single_task"]

    num_samples = coder_multi_sampl_args["num_return_sequences"] # this is for parallel sampling
    model_name = model_id[model_id.find("/")+1:]

    bench_keys = benchmark_keys(benchmark_path)
    # split, id_key, prompt_key, entry_point_key, test_key, canon_key, examples {type, key}, problem_type

    # files names
    baseline_file, benchmark_file = get_filenames(model_name, bench_name, bench_subset, num_samples)

    # ----------------------------------------------------------------------------------------------
    # print info
    if baseline:
        if verbose>-1: print(f">> benchmark-results baseline and agent for {bench_name}; num_samples = {num_samples}")
    else:
        if verbose>-1: print(f">> benchmark-results agent for {bench_name}; num_samples = {num_samples}")
    if check_single_task is not None: print(f"\n>> WARNING: mode check_single_task, i_task = {check_single_task}\n")

    # ----------------------------------------------------------------------------------------------
    # importing the benchmark-results from hugging face,
    if bench_subset is None: dataset = load_dataset(benchmark_path)
    else: dataset = load_dataset(benchmark_path, bench_subset)
    # add the second argument when the dataset has multiple subsets

    problems = dataset[bench_keys["split"]] ; n_tasks = len(problems)
    id_key = bench_keys["id_key"] ; prompt_key = bench_keys["prompt_key"]
    entry_point_key = bench_keys["entry_point_key"] ; test_key = bench_keys["test_key"]
    #print("\nDataset structure:\n", dataset, sep="")


    # ---------------------------------------------------------------------------------------------- #
    # ---------------------------------------------------------------------------------------------- #
    # ---------------------------------------------------------------------------------------------- #
    # first check if the results for the baseline are available, then load them for later
    if not baseline:  # load the baseline functions
        baseline_samples = get_baseline_samples(baseline_file)
        if len(baseline_samples) != n_tasks:
            print(f">> WARNING: baseline file does not match the expected number of samples: n_baseline={len(baseline_samples)} while n_samples={n_tasks}")
            print(">> Evaluating baseline first")
            #raise ValueError("ERROR in baseline!!!!!")
            baseline=True

    # ----------------------------------------------------------------------------------------------
    # create an empty file (or overwrite if the file exists)
    if baseline:
        with open(baseline_file, "w") as f: f.close()
    with open(benchmark_file, "w") as f: f.close()

    # ----------------------------------------------------------------------------------------------
    start_time = datetime.now()
    for i, sample in enumerate(problems):
        if check_single_task is not None:
            i=int(check_single_task)
            sample = problems[i]

        # extract task
        task_id = sample[id_key]
        prompt = sample[prompt_key]
        entry_point = sample[entry_point_key]
        unit_tests = sample[test_key]
        print("\n======================================")
        print(i, task_id, model_name)
        print(prompt)

        # ----------------------------------------------------------------------------------------------
        # manual fix for error in humaneval prompt...
        if bench_name=="openai_humaneval" and i == 47 : prompt = prompt.replace("15.0", "8.0")
        # IMPORTANT: task/47: has an error in the prompt, it should be:
        # median([-10, 4, 6, 1000, 10, 20]) = 8.0 (instead of 15.0)

        # ----------------------------------------------------------------------------------------------
        for phase in ["baseline", "benchmark"]:
            if phase=="baseline":
                if not baseline: continue # skip generation and load from files
                baseline_code=None; language=None; compiler_output=None
                filename = baseline_file
            else: # before running the benchmark get the baseline code
                filename = benchmark_file
                if baseline:
                    if not benchmark_args["use_baseline_best"]: index = 0  # use the first result
                    # use results genereted the previous round
                    baseline_code = completions_results[index]["code"]
                    language = completions_results[index]["language"]
                    compiler_output = completions_results[index]["code_output"]
                else:
                    if verbose > 0: print(">> loading baseline code from files")
                    # load results from previously saved file
                    baseline_code = baseline_samples[i]["code"]
                    language = baseline_samples[i]["language"]
                    compiler_output = baseline_samples[i]["code_output"]
            
            if verbose > 0: print("\n......................................")
            call_args = {
                "user_prompt": bench_prompt(prompt, benchmark_args["subset"], baseline),
                "baseline_code": baseline_code, "code_language": language, "baseline_output": compiler_output,
                "reset_memory": True, "baseline": False
            }
            """ index, completions_results = agent.call(**call_args) """
            func_results, agent_resources = resource_tracking(agent.call, **call_args)
            index, completions_results = func_results

            if verbose>0: print(">> evaluating test set")
            test_results = []
            for sample in completions_results:
                language = sample["language"]
                code = sample["code"]
                test_code = test_task(language, code, entry_point, unit_tests)
                compiler_output, test_result = get_code_results(test_code, language, k=1) # I only need to run it once
                test_results.append(test_result)

            save_completion(task_id, agent_resources, index, completions_results, test_results, filepath=filename)

        print(f"start time: {start_time}, elapsed since: {datetime.now()-start_time}")
        if check_single_task is not None:
            if verbose > 4: print("\n>> chat history:") ; agent.print_chat_history()
            break


##############################################################################
def benchmark_keys(bench_name):
    """
    Given the benchmark name returns the keys to retrieve:
     - task_id
     - description/prompt
     - entry_point
     - tests
     - canon solution
     - type of problem (may be None)
    """

    if   bench_name == "openai/openai_humaneval":
        return {
            "split": "test", # either test or eval, depending on the benchmark (usually test)
            "id_key" : "task_id",
            "prompt_key" : "prompt",
            "entry_point_key" : "entry_point", # name of the function
            "test_key" : "test", # function to test the code
            "canon_key" : "canonical_solution",
            "problem_type" : None, # type of problem, if applicable
        }
    elif bench_name == "bigcode/humanevalpack":
        return {
            "split": "test",
            "id_key" : "task_id",
            "prompt_key" : "prompt",
            "entry_point_key" : "entry_point",
            "test_key" : "test",
            "canon_key" : "canonical_solution",
            "problem_type" : None,
        }
    elif bench_name == "EffiBench/effibench-x":
        return {
            "split": "test",
            "id_key" : "id",
            "prompt_key" : "description",
            "entry_point_key" : None,
            "test_key" : "evaluator", # generated_tests is just input/output
            "canon_key" : "solutions",
            "problem_type" : "type",
        }
    elif bench_name == "bigcode/bigcodebench":
        return {
            "split": "v0.1.4",
            "id_key" : "task_id",
            "prompt_key" : "complete_prompt",
            "entry_point_key" : "entry_point",
            "test_key" : "test",
            "canon_key" : "canonical_solution",
            "problem_type" : None,
        }
    else:
        raise ValueError(f"Benchmark not supported: {bench_name}\nPlease add keys in benchmark_keys() from benchmark.py")

    # dataset looks like this:
    #    HumanEval/HumanEvalPack: DatasetDict({
    #        test: Dataset({
    #            features: ['task_id', 'prompt', 'canonical_solution', 'test', 'entry_point'],
    #            num_rows: 164
    #        })
    #    })
    #
    #    EffiBench-x: DatasetDict({
    #        test: Dataset({
    #            features: ['id', 'title', 'title_slug', 'description', 'description_md', 'difficulty', 'tags', 'source', 'url', 'type', 'release_timestamp', 'release_date', 'time_limit_nanos', 'memory_limit_bytes', 'starter_code', 'solutions', 'test_case_generator', 'evaluator', 'generated_tests', 'test_runners'],
    #            num_rows: 623
    #        })
    #    })

# ----------------------------------------------------------------------------------------------
def test_task(language, code, entry_point, unit_tests):
    if unit_tests is not None:
        if language == "python":
            code = f"{code}\n\n{unit_tests}\n\ncheck({entry_point})"
        elif language == "cpp":
            pattern = r'((.*\n)*)int main\(\)\{((\n.*)+)\}'
            match = re.search(pattern, unit_tests)
            if match:
                idx = code.find("check_examples();") + len("check_examples();")
                imports = match.group(1)
                asserts = match.group(3)

                code = imports+code[:idx]+asserts+code[idx:]

        return code