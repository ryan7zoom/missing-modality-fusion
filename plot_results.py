# json lets me read the results file I saved earlier.
import json

# statistics gives me mean (average) and stdev (spread) for my 3 seeds.
import statistics

# matplotlib draws the picture (the chart).
# I import pyplot and rename it "plt" because "plt" is shorter to type.
import matplotlib.pyplot as plt

# ---------- STEP 1: READ MY SAVED NUMBERS ----------

# I open results.json in read mode ("r") and load its contents into a dictionary.
# The dictionary has two keys: "results" and "weight_counts".
# I only need "results" for the chart.
with open("results.json", "r") as f:
    saved = json.load(f)

results = saved["results"]

# The rates I tested, in the same order as run_experiment.py.
# I write them as text ("0.0") because json stores keys as text.
RATES = ["0.0", "0.25", "0.5", "0.75", "1.0"]

# The three models, in the order I want them to appear in the legend.
MODEL_NAMES = ["Early", "Late", "Intermediate"]

# ---------- STEP 2: TURN 3 SEEDS INTO ONE POINT AND ONE ERROR BAR ----------

# For every model, I build two lists:
#   means -> the average accuracy at each missing rate
#   stds  -> how much the 3 seeds disagreed at each missing rate
# Example for Early at 0.0:
#   seeds = [0.8547, 0.8524, 0.8445]
#   mean  = 0.8505   (the middle of the three)
#   stdev = 0.0054   (a small number, so the seeds agreed)
means_per_model = {}
stds_per_model = {}

for name in MODEL_NAMES:
    means = []
    stds = []
    for rate in RATES:
        values = results[name][rate]
        means.append(statistics.mean(values))
        # stdev needs at least 2 numbers to measure spread. I have 3, so it is fine.
        stds.append(statistics.stdev(values))
    means_per_model[name] = means
    stds_per_model[name] = stds

# ---------- STEP 3: DRAW THE CHART ----------

# figsize=(7, 4.5) is the picture size in inches (width, height).
fig, ax = plt.subplots(figsize=(7, 4.5))

# One marker style per model so the lines are easy to tell apart,
# even in black and white print.
MARKERS = {"Early": "o", "Late": "s", "Intermediate": "^"}

for name in MODEL_NAMES:
    # The x values are just 0, 1, 2, 3, 4 (the positions of my 5 rates).
    # I use positions instead of the raw numbers 0.0 to 1.0 so the points
    # are spaced evenly, even though 0.0 to 0.25 is a smaller jump than 0.5 to 1.0.
    x = range(len(RATES))

    # errorbar draws a line WITH vertical bars.
    # The bars show stdev: how far the 3 seeds were from the mean.
    # Short bars = my result is steady. Long bars = my result depends on the seed.
    # capsize=3 puts a small horizontal cap on the top and bottom of each bar,
    # which is the usual clean style.
    ax.errorbar(
        x,
        means_per_model[name],
        yerr=stds_per_model[name],
        marker=MARKERS[name],
        capsize=3,
        label=name,
        linewidth=1.8,
    )

# The x tick labels are the real missing rates, not the positions.
# rotation=0 keeps them flat and readable.
ax.set_xticks(range(len(RATES)))
ax.set_xticklabels(RATES)

# Label the two axes so a reader knows what they are looking at.
ax.set_xlabel("Fraction of test images missing one view")
ax.set_ylabel("Test accuracy")

# A title that states the finding, not just the topic.
ax.set_title("Accuracy drops as a view goes missing (Fashion-MNIST, mean of 3 seeds)")

# A light grid makes it easy to read a value off the picture.
ax.grid(True, alpha=0.3)

# The legend names the three lines.
ax.legend(title="Fusion")

# I fix the y range so the three charts I make all use the same scale.
ax.set_ylim(0.25, 0.95)

# tight_layout stops the axis labels from being cut off at the edges.
fig.tight_layout()

# Save the picture as a file. I do this BEFORE plt.show(), because show() clears it.
# dpi=150 makes the text sharp enough to read on GitHub.
fig.savefig("accuracy_vs_missing.png", dpi=150)

# Print a note so I know the file was written.
print("Saved accuracy_vs_missing.png")
