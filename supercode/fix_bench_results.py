print("start...")
import numpy as np
import subprocess, os
import ast
import tempfile
import math
from scipy import stats


# importing my functions from other files
from supercode.benchmark import *
from supercode.src.tools.completion_processing import *
from supercode.src.tools.tools import *

# importing variables from the config file
from supercode.src.configs.parse_config import *

# importing the dataset from hugging face
from datasets import load_dataset # load datasets from Hugging Face


# ----------------------------------------------------------------------------------------------
# load vars
benchmark_path = benchmark_args["name"]
bench_name = benchmark_path[benchmark_path.find("/") + 1:]  # NB: benchmark_path="openai/openai_humaneval")
baseline = benchmark_args["baseline"]
bench_subset = benchmark_args["subset"]  # optional argument, some benchmarks are divided in subsets
model_list = benchmark_args["model_list"]
n_samples = coder_multi_sampl_args["num_return_sequences"]  # this is for parallel sampling

# ----------------------------------------------------------------------------------------------
# importing the benchmark-results from hugging face
if verbose>0 : print(">> reading the problems")
bench_keys = benchmark_keys(benchmark_path)
dataset = load_dataset("openai/openai_humaneval")
problems = dataset[bench_keys["split"]]
n_tasks = len(problems)

tot_samples = n_tasks * n_samples

# ----------------------------------------------------------------------------------------------
if verbose>0 : print(">> loading benchmark-results")

file_list = []
for model_id in model_list:
    model_name = model_id[model_id.find("/")+1:]
    model_files = get_filenames(model_name, bench_name, bench_subset, n_samples) # baseline and benchmark
    file_list.extend(model_files)

performance_plot = {}

for file_path in file_list:
    path = file_path[:file_path.rfind("/")+1]
    file_name = file_path[file_path.rfind("/")+1:]
    old_file_path = path+"old-"+file_name

    print("\n-----------------------------------------------------------------\n>> "+file_name)
    with open(old_file_path) as f:
        #print(f">> opened baseline file:\n{file_path}")
        # each line is a json object
        for i, line in enumerate(f, start=1):  # read the file line-by-line
            try:
                # IMPORTANT NOTE:
                # load() expects a file-like object (something with a .read() method, like an open file)
                # loads() expects a string, they're not interchangeable!!!
                task = json.loads(line)
            except ValueError as e:
                raise ValueError(f"\n>> ERROR in the baseline file at line {i}:\n{e}")

            #if i%41 == 0 : print(f">> task: {i}")

            task_id = task["task_id"]
            index = task["index"]

            # llm stats
            agent_resources = {
                "tot_time": task["tot_time"],  # in seconds
                "cpu_time": task["cpu_time"],  # in seconds
                "energy": task["energy"],  # in kWh
                "emissions": task["emissions"],  # in g CO2eq, calculated as energy*PUE
                "psutil_memory": task["psutil_memory"],  # in MiB
            }

            samples = task["samples"]
            test_results = task["tests"]

            for j in range(n_samples):
                sample = samples[j]
                # test = test_results[j]

                # index, completions_results = select_response(responses)

                fixed_compiler_output, fixed_code_result = get_code_results(f"#include <assert.h>\n{sample["code"]}", sample["language"], k=k_runtimes)
                # code_result = {
                #     "resources": resources,
                #     "code_output": compiler_output,
                #     "language": language,
                #     "code": code,
                # }

                # replace the returncode and terminal output
                samples[j]["resources"] = fixed_code_result["resources"]
                samples[j]["code_output"] = {
                    "returncode": fixed_compiler_output["returncode"],
                    "compiler_output": fixed_compiler_output["compiler_output"],
                }
                samples[j]["runtime"] = fixed_compiler_output["runtime"]
                samples[j]["docker_stats"] = fixed_compiler_output["docker_stats"]

            save_completion(task_id, agent_resources, index, samples, test_results, file_path)

