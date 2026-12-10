import matplotlib.pyplot as plt
import matplotlib, json
import numpy as np

import pprint
import numpy as np

# ---------------------------------------------------------------------------------------- #
plot_stats_path = "supercode/paper-plots/plot_stats.jsonl"
plot_path = "supercode/paper-plots/"
plot_format = "png"

# ---------------------------------------------------------------------------------------- #
# convert data in a more convenient format
model_names = []
plot_vals = {
    "llm stats": {}, "code correctness": {}
}
# = {'group': {'metric': {'vals': [...], 'stds': [...]}, ... }, ... }
# group can be one of ["llm stats", "code correctness", "code stats"]

with open(plot_stats_path) as f:
    try:
        # IMPORTANT NOTE:
        # load() expects a file-like object (something with a .read() method, like an open file)
        # loads() expects a string, they're not interchangeable!!!
        model_stats = json.load(f)
    except ValueError as e:
        raise ValueError(f"\n>> ERROR in the recovery results: {e}")

for model, stats in model_stats.items():
    model_names.append(model)
    for group_key, group in stats.items():






for m, model in enumerate(benchmark_results.keys()):
    # print(f"m = {m}")
    model_names.append(
        model
        #r"\begin{flushright} " + model + r" \end{flushright}"
    )

    for (group_key, group) in benchmark_results[model].items():
        if m == 0: plot_vals[group_key] = {}

        for (key, val_std) in group.items():
            if m == 0: plot_vals[group_key][key] = {"vals": [], "stds": []}
            plot_vals[group_key][key]["vals"].append(val_std[0])
            plot_vals[group_key][key]["stds"].append(val_std[1])

    # if m == 0: plot_vals["gain"] = {}
    # for k, key in enumerate(plot_vals["baseline score"].keys()):
    #     # print(f"k = {k}, key = {key}")
    #     plot_vals["gain"][key] = {"vals": [], "stds": []}
    #     plot_vals["gain"][key]["vals"] = np.subtract(
    #         plot_vals["agent score"][key]["vals"],
    #         plot_vals["baseline score"][key]["vals"]
    #     )
# pprint.pp(plot_vals)

# ---------------------------------------------------------------------------------------- #
plt.rc('font', family='serif')
matplotlib.rc('text')#, usetex=True)
matplotlib.rc('legend')
#matplotlib.rcParams['text.latex.preamble'] = r'\boldmath' # makes the numbers bold




#############################################################################################
n_groups = 0
n_metrics = 0
for metric_key, metric in plot_vals.items():
    if "agent" in metric_key: continue
    n_groups+=1
    n_metrics = max(n_metrics, len(metric))
print(f"{n_groups}:{n_metrics}")

models_ax = np.arange(len(model_names))
fig, axs = plt.subplots(nrows=n_metrics, ncols=n_groups, sharex=True, figsize=(8.5, 4))

grp = 0
for (group_key, group) in plot_vals.items():
    mtr = 0
    if "agent" in group_key: grp-=1

    for (metric_key, metric) in group.items():
        print(f"grp = {grp}, mtr = {mtr},\tgroup = {group_key},\tmetric = {metric_key}")
        axs[mtr, grp].errorbar(models_ax, metric["vals"], yerr=metric["stds"], label=group_key[:group_key.find(" ")], fmt='--o')
        axs[mtr, grp].set_title(metric_key)

        axs[mtr, grp].grid(alpha=0.5, axis='y')
        mtr+=1

    #axs[n_metrics-1].spines.right.set_visible(False)
    #axs[n_metrics-1].tick_params(axis="x", length=0, labeltop=False)  # remove ticks and labels for the left plot
    #axs[n_metrics-1].set_xticks([]) # remove ticks from ax1 entirely
    axs[n_metrics-1, grp].set_xticks(models_ax, model_names)
    grp +=1


axs[0, 0].legend(
    # bbox_to_anchor=(0, -0.5),
    # loc='upper left'
)
fig.tight_layout() # tighten everything
fig.subplots_adjust(wspace=0.3, hspace=None)  # adjust space between Axes w= between colums, h= between rows

#plt.show()
plt.savefig(plot_path+"multi-metric_plot."+plot_format, dpi=500)

