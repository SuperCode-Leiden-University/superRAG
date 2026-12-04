import matplotlib.pyplot as plt
import matplotlib
import numpy as np

import pprint
import numpy as np

# ---------------------------------------------------------------------------------------- #
plot_path = "supercode/paper-plots/"
plot_format = "png"

# data in readable format
benchmark_results = {
    "QCI-2.5-3B": {
        "llm stats": {
            "baseline": {
                "llm runtime (s)": (142.06, 20.46),
                # "llm cputime (s)": (4159.48, 484.89),
                "llm energy (Wh)": (5.92, 0.70),
                # "llm emissions (g CO2eq)": (1.59, 0.19),
            },
            "agent": {
                "llm runtime (s)": (295.09, 32.52),
                # "llm cputime (s)": (5109.90, 1147.88),
                "llm energy (Wh)": (10.28, 1.24),
                # "llm emissions (g CO2eq)": (2.75, 0.33),
            },
        },
        "correctness": {
            "baseline": {
                "val pass@1 (%) ": (43.29, 4.68),
                "test pass@1 (%)": (32.56, 2.33),
                "val pass@best (%) ": (61.22, 10.61),
                "test pass@best (%)": (43.29, 6.42),
            },
            "agent": {
                "val pass@1 (%) ": (41.22, 1.66),
                "test pass@1 (%)": (27.80, 0.83),
                "val pass@best (%) ": (46.71, 2.13),
                "test pass@best (%)": (30.98, 1.56),
            },
        },
    },
    "QCI-2.5-7B": {
        "llm stats": {  # values and std
            "baseline":{
                "llm runtime (s)": (170.70, 16.51),
                #"llm cputime (s)": (6269.61, 622.32),
                "llm energy (Wh)": (8.73, 1.18),
                #"llm emissions (g CO2eq)": (2.34, 0.32),
            },
            "agent": {  # values and std
                "llm runtime (s)": (345.82, 30.24),
                #"llm cputime (s)": (7145.77, 1393.01),
                "llm energy (Wh)": (13.89, 2.17),
                #"llm emissions (g CO2eq)": (3.72, 0.58),
            },
        },
        "correctness": {
            "baseline": {
                "val pass@1 (%) ": (41.46, 3.49),
                "test pass@1 (%)": (26.10, 2.45),
                "val pass@best (%)": (62.44, 10.58),
                "test pass@best (%)": (38.41, 5.91),
            },
            "agent": {
                "val pass@1 (%) ": (61.71, 1.61),
                "test pass@1 (%)": (41.95, 1.24),
                "val pass@best (%) ": (67.80, 2.68),
                "test pass@best (%)": (45.85, 2.02),
            },
        }
    },
    "QCI-2.5-14B": {
        "llm stats": {
            "baseline": {  # values and std
                "llm runtime (s)": (439.83, 39.49),
                # "llm cputime (s)": (12510.36, 1123.37),
                "llm energy (Wh)": (22.56, 2.09),
                # "llm emissions (g CO2eq)": (6.04, 0.56),
            },
            "agent": {  # values and std
                "llm runtime (s)": (519.34, 72.95),
                # "llm cputime (s)": (16748.24, 2699.28),
                "llm energy (Wh)": (27.80, 3.99),
                # "llm emissions (g CO2eq)": (7.44, 1.07),
            },
        },
        "correctness": {
            "baseline score": {
                "val pass@1 (%) ": (68.41, 2.48),
                "test pass@1 (%)": (48.54, 1.75),
                "val pass@best (%) ": (80.12, 6.77),
                "test pass@best (%)": (54.76, 5.11),
            },
            "agent score": {
                "val pass@1 (%) ": (56.34, 1.99),
                "test pass@1 (%)": (37.20, 1.93),
                "val pass@best (%) ": (73.54, 9.15),
                "test pass@best (%)": (48.29, 5.43),
            },
        },
    },
    "QCI-2.5-32B": {
        "llm stats": {
            "baseline": {  # values and std
                "llm runtime (s)": (583.83, 56.80),
                # "llm cputime (s)": (22675.66, 2016.16),
                "llm energy (Wh)": (28.38, 2.44),
                # "llm emissions (g CO2eq)": (7.59, 0.65),
            },
            "agent": {  # values and std
                "llm runtime (s)": (915.90, 292.01),
                # "llm cputime (s)": (34320.02, 14050.39),
                "llm energy (Wh)": (42.56, 15.21),
                # "llm emissions (g CO2eq)": (11.39, 4.07),
            },
        },
        "correctness": {
            "baseline score": {
                "val pass@1 (%) ": (53.29, 2.24),
                "test pass@1 (%)": (41.71, 1.62),
                "val pass@best (%) ": (64.39, 8.15),
                "test pass@best (%)": (48.05, 4.93),
            },
            "agent score": {
                "val pass@1 (%) ": (69.88, 2.63),
                "test pass@1 (%)": (44.88, 1.99),
                "val pass@best (%) ": (76.46, 5.25),
                "test pass@best (%)": (49.27, 4.03),
            },
        },
    },
}

# ---------------------------------------------------------------------------------------- #
# convert data in a more convenient format
model_names = []
plot_vals = {}
# = {'group': {'metric': {'vals': [...], 'stds': [...]},
#               ...
#             },
#     ... }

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

