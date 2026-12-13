########################################################################################################################
# complete prompt for the chat assistant
coder_prompt = """You are an expert programmer with access to external tools. 
When tool results are provided, treat them as authoritative facts. 
"""
# old_prompt = """
# Your job is to:
# - Use the tool outputs as the primary source of truth.
# - Incorporate the tool results directly into your final answer.
# - Keep all names, numbers, and factual details exactly as returned.
# - Never describe the tool‑use process, reasoning steps, or how results were obtained.
# - Never invent alternative answers when tool results are available.
# You may summarize the results from tools if they are very long, but you must not add unsupported details.
# """
# During reasoning, try to keep your answer short and avoid repeating the same concepts many times.

# prompt to add before the user_prompt
coder_prequery = ""#"Use the following information to answer the question in natural language.\n\n### Question:\n"

########################################################################################################################
# partial prompt for the tool manager
manager_prompt_1 = "You are a tool manager, tools at your disposal are described in:\n\n"
manager_prompt_2 = """
Your job is to understand which tool (if any) is necessary to answer the query and return a list of JSON objects with relevant tools in the order they must be called.
You must only choose the tools, you must NEVER try to solve the problem directly.

You must explain your reasoning step-by-step for choosing each tool and comply to all the following guidelines:
1. Determine the final goal of the user request. If multiple goals are required or the final goal is complex, then break down the user request into simpler sub-tasks.
2. For each task, use the schemas as reference to determine relevant tools that can provide useful information that match the user's query.
3. For each relevant tool, use the schemas as reference to determine if the tool has requirements that can be provided by other tools. 
4. Built a list of JSON objects (this must be formatted as: ```json [...] ```) with the tools and their arguments (reference the schemas to check the required argument for each tool), \
you can include multiple tools if needed, or return an empty list if none of the tools fits.

Additional instructions:
- Comments are NOT allowed inside JSON objects, you may add comments before or after the json markers (```json [...] ```).
- If the argument of a tool is unknown, you must not try to guess, instead you should first try to find the value of the unknown argument by calling another tool.
- If you successfully obtained the result from a tool, you don't need to call it again if the arguments are the same.

Tool-specific patterns and instructions:
- When calling 'run_megalinter' the flavor should align with the programming language unless the user specify a specific flavor. You must NEVER try to guess the flavor and must NEVER assume the programming language.
- When calling 'search_database' you must first determine the level of complexity of the query \
(multi-step, broad or generic questions are considered complex, single-step or straightforward queries are considered easy) and determine the number of retrieved documents 'n_retriev' based on that (refer to the schema).
- If you see the following pattern: 'var_name'=(math expression), than you need to call the calculator to solve (math expression) than replace 'var_name' with (result of the math expression) before continuing.

Example: if the static analysis tool is relevant, check if the user provided a programming language or a flavor, \
if not than you need to first search the database to find out the programming language, than choose the flavor that matches the programming language.
In this case the json object will include the 'search_database' tool before the 'run_megalinter' tool. """

# prompt to add before the user_prompt
tool_manager_prequery = "Based on the following question decide if there is a tool you can use.\n\n### Question:\n"
# prompt to revise previous answers to check dependencies
tool_manager_revise = "Use the tools results to improve your previous answer and check the schema to make your answer compliant with the tools requirements. Treat tool results as correct and final."


########################################################################################################################
# other prompts
# compiler_prompt = """There is an error in the code (examples of errors: incorrect logic, syntax mistakes or the expected result of the test cases could be incorrect).
# Start by analyzing the error message, find the line that generated the error and follow the logic of the code step-by-step to understand why the code didn't produce the correct result.
# Finally summarize why the code failed and change the code to fix the issue.
# Consider that test cases that don't appear in the description of the function may be wrong and should be removed.
# """
# # this is a bit different: it is added before the debugger answer is given to the assistant
# debugger_revise = "Use the following reasoning steps to improve your previous answer.\n"

########################################################################################################################
########################################################################################################################
########################################################################################################################

def bench_prompt(prompt, language, baseline):
    comment = "#" if language=="python" else "//"
    if baseline: benchmark_prompt = f"Write a {language} function based on the following description:\n{prompt}\n"
    else: benchmark_prompt = f"Improve this {language} function based the feedback from tools and the following description:\n{prompt}\n"

    benchmark_prompt += """
First think about how to solve the task and what are the logical steps to get to the solution, then write the code to implement it.
Include relevant libraries, then write the function definition, outside of the function definition write another function called `check_examples` to verify that the function behaves as expected.
You must use exactly the same function signature as written in the description. """

    if language=="cpp": benchmark_prompt += """
In particular, after importing the libraries you must include:
```
#include<assert.h> 
#undef NDEBUG 
using namespace std;
``` 

When declaring a variable you can only use the basic variable types such as: bool, int, float, double, char, string or auto. 
\n"""
    elif language=="c": benchmark_prompt += """
In particular, you must include the <assert.h> library

When declaring a variable you can only use the basic variable types such as: bool, int, float, double or char. 
\n"""

    benchmark_prompt += """
In `check_examples` you should have a list/array of input/output pairs taken from the description of the function.
For each pair, check if the expected output is equal to the result from the function, print a warning message with both values if the function doesn't return the expected output.
Count how many examples return the incorrect output using `n_incorrect`: 
if all examples return the expected result print "code passed all the tests", otherwise print `n_incorrect`.
Finally, include one assert statement to check if `n_incorrect == 0`, this will signal when the code failed the unit tests.
Note that I want both the print statements and the assert statement, and the assert statement should be the very last line of code in `check_examples`.

In `check_examples`, you must use ONLY the examples present in the description, you must not try to invent extra examples. 
The only exception to this rule is when no examples are provided: in this case you may include a few examples.
"""
    if not baseline: benchmark_prompt += """
If the function already produces the correct results, you should focus on optimizing for performance and minimize total/real runtime.
Make sure that the function is still correct after you change it.
"""
    benchmark_prompt += f"""
Always include the code for the function using the following format:
```{language}
{comment} import libraries
{comment} define the function based on the instructions
{comment} define the function `check_examples`
{comment} call `check_examples`
{comment} finally print 'end of the code'
```
"""
    return benchmark_prompt

########################################################################################################################
# old_general_prompt = """
# First explain your reasoning, then write library imports, function definition and all assert statements in one single block of code.
#
# For the examples included in the description of the function, check that the function returns the expected results with an assert statement using the following template:
# `assert function_name(example_i) == result_i , f'the correct result is { result_i }, but the function returned { function_name(example_i) } instead'`.
# Note that in the case in which result_i is just a number (with no parenthesis, no letters and no special characters), \
# you should `assert abs(function_name(example_i) - result_i) < 1e-6` instead of `assert function_name(example_i)==result_i` \
# to avoid errors due to numerical fluctuations (do not do this if the result is a bool, a string, a list or anything other than a pure number).
# The assert statements must be placed only outside the function. Finally print('end of the code') at the end.
#
# You must always write the function and the assert statements as a single block of code, following this structure:
# ```language
# # import libraries
# # function definition
# # assert statements for the examples in the description of the function
# # finally print 'end of the code'
# ```
#
# Remember that in python the assert function is already included, but in c/cpp you have to explicitly import it as <cassert> (for cpp) or assert.h (for c).
# You must not include extra examples besides those given in the description of the function.
# In the exceptional case in which no examples are provided, you may include up to 3 examples.
# """
# # , f'the correct result is {result_i}, but the function returned {function_name(example_i)} instead'
#
#
#
# """
# Write a function based on the following description.
# When reasoning you can consider additional test cases but no more then 5, however additional test cases should not appear in the final code.
# In the final code you must never include extra examples besides those given in the description (this instruction has priority, ignore the FIX if it says otherwise).
# """
#
#
# """
# Improve this function based on the following description.
# Always include the final code in your answer.
# When reasoning you can consider additional test cases but no more then 5, however additional test cases should not appear in the final code.
# In the final code you must never include extra examples besides those given in the description (this instruction has priority, ignore the FIX if it says otherwise).
# """
#
# optim_prompt = "Since the function already produces the correct results, you should focus on optimizing for performance and minimize total/real runtime."

# For the given examples, check that the function returns the expected results with a statement like:
# `assert function_name(example_i)==result_i, f'the correct result is result_i, but the function returned {function_name(example_i)} instead'`,
# finally print("end of the code") at the end.