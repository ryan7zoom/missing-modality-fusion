# json lets me read the two results files.
import json

# statistics gives me mean (average) and stdev (spread) for my 3 seeds.
import statistics

# matplotlib draws the picture.
import matplotlib.pyplot as plt


# ---------- STEP 1: READ BOTH EXPERIMENTS ----------
#
# results.json          -> Project 1: trained WITHOUT dropout (0.0)
# results_dropout.json  -> Project 2: trained WITH modality dropout (0.3)
#
# Two files, because these are two different experiments.
# I read both so I can put them side by side in one picture.

with open("results.json", "r") as f:
    before = json.load(f)["results"]

with open("results_dropout.json", "r") as f:
    after = json.load(f)["results"]

# I only compare ONE missing rate here: 0.5 (half of the test pictures lose a view).
# Why this rate? It is the middle case. Not too easy, not too broken.
# At 0.0 both models see everything, so there is nothing to compare.
# At 1.0 a whole view is gone in every picture, which is the extreme case.
RATE = "0.5"

MODEL_NAMES = ["Early", "Late", "Intermediate"]


# ---------- STEP 2: GET MEAN AND SPREAD FOR EACH BAR ----------

def mean_and_std(results, name):
    # Pull the 3 seed values for this model at 50% missing.
    # Example: [0.6166, 0.6093, 0.6121]
    values = results[name][RATE]

    # mean  = the average of the 3 seeds.
    # stdev = how much they disagreed, drawn later as a small bar.
    return statistics.mean(values), statistics.stdev(values)


# Four lists, one for each bar I will draw.
before_means, before_stds = [], []
after_means, after_stds = [], []

for name in MODEL_NAMES:
    m, s = mean_and_std(before, name)
    before_means.append(m)
    before_stds.append(s)

    m, s = mean_and_std(after, name)
    after_means.append(m)
    after_stds.append(s)


# ---------- STEP 3: DRAW GROUPED BARS ----------

# figsize=(7, 4.5) is the picture size in inches (width, height).
fig, ax = plt.subplots(figsize=(7, 4.5))

# I need to place bars at positions along the x axis.
# I use 0, 1, 2 for the three models.
positions = range(len(MODEL_NAMES))

# Each model gets TWO bars, so each bar must be narrower than a full slot.
# Here each bar is 0.36 wide, and the two bars sit side by side inside the slot.
width = 0.36

# For the left bar (Before), I shift it a little to the left: position - width/2.
# For the right bar (After),  I shift it a little to the right: position + width/2.
# This is how two bars share one slot without overlapping.
left_positions = [p - width / 2 for p in positions]
right_positions = [p + width / 2 for p in positions]

# The before bars. yerr draws the stdev bar on top. capsize=3 adds a small cap.
ax.bar(
    left_positions,
    before_means,
    width=width,
    yerr=before_stds,
    capsize=3,
    label="Trained without dropout (Project 1)",
    color="#c44e52",
)

# The after bars.
ax.bar(
    right_positions,
    after_means,
    width=width,
    yerr=after_stds,
    capsize=3,
    label="Trained with 30% dropout (Project 2)",
    color="#4c72b0",
)

# I print the exact accuracy on top of every bar.
# Why: a reader should not have to guess a value from the height of a bar.
# "for bar, value in zip(...)" walks through both lists together,
# pairing the first bar with the first mean, and so on.
for bar, value in zip(ax.patches, before_means + after_means):
    ax.text(
        # Middle of the bar, left to right.
        bar.get_x() + bar.get_width() / 2,
        # Just above the top of the bar.
        bar.get_height() + 0.012,
        # The number itself, as a percentage with one decimal: 0.6166 -> "61.7%"
        f"{value:.1%}",
        # ha="center" means the text is centred on that point.
        ha="center",
        va="bottom",
        fontsize=9,
    )

# The x tick labels are the model names, placed at the model positions.
ax.set_xticks(list(positions))
ax.set_xticklabels(MODEL_NAMES)

ax.set_xlabel("Fusion method")
ax.set_ylabel("Test accuracy at 50% missing")

# I keep the title short on purpose.
# A long title runs off the right edge of the picture, and a cut title looks careless.
# The "mean of 3 seeds" detail goes in the README instead.
ax.set_title("Dropout during training: before vs after (50% missing)")

ax.grid(True, axis="y", alpha=0.3)

# The legend tells the reader which colour is which experiment.
# I put it in the upper left corner because that corner is empty here
# (the bars are tallest on the right side, and the axis starts at 0.4).
# framealpha=0.9 makes the legend box slightly see-through.
ax.legend(loc="upper left", framealpha=0.9)

# I start the y axis above 0 on purpose.
# If I started at 0, all three bars would look almost the same height.
# Starting near 0.4 shows the real difference. I must say so in the README,
# because a cut axis makes small gaps look big, and I do not want to mislead anyone.
# The top is 0.98, not 0.9, so the legend has empty space to sit in
# and does not cover the "80.6%" number printed above the tallest bars.
ax.set_ylim(0.4, 0.98)

# tight_layout stops labels from being cut off.
fig.tight_layout()

# dp=150 keeps the text sharp on GitHub.
fig.savefig("comparison_at_50.png", dpi=150)

print("Saved comparison_at_50.png")
