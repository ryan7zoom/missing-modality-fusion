# **What I actually did, from the beginning**

The experiment is about testing how well different machine learning models recognize clothing when parts of their input images are missing, and whether I can improve their performance by teaching them to handle missing information during training.

Here is the complete flow, in chronological order, including the actual accuracy results from both experiments.

# **Phase 1: Preparing and understanding the data**

**Step 1. I loaded Fashion-MNIST.**

I downloaded Fashion-MNIST, containing:

- 60,000 training images.
- 10,000 testing images.
- 10 clothing categories.
- Each image is 28 × 28 pixels.

**Step 2. I inspected the dataset.**

Before building the actual models, I created scripts to look at the images and understand their structure.

I checked:

- What the images looked like.
- Their dimensions.
- Their labels.
- How the training data was organized.

**Step 3. I divided the images into two views.**

This is where the actual experiment began.

I took every 28 × 28 image and divided it horizontally:



- Top view: rows 0 to 13, dimensions 14 × 28.
- Bottom view: rows 14 to 27, dimensions 14 × 28.

I did not remove any pixels at this stage. I simply separated the image into two pieces.

# **Phase 2: Building the models**

**Step 4. I implemented three architectures.**

I built three different ways of processing those two views.

1. Early Fusion.
2. Late Fusion.
3. Intermediate Fusion.

All three models received the top and bottom views and produced 10 class scores, one for each clothing category.

**Step 5. I checked that the models worked.**

Before running the full experiments, I created small testing scripts to check that:

- The models could receive the two views.
- Their output dimensions were correct.
- Training batches were working.
- The models could produce predictions.

These were development checks, not a separate full image classification experiment.

# **Phase 3: First actual experiment**

**Step 6. I trained all three models with complete views.**

The models initially received both the top and bottom views during training.

There was no missing information during this training stage.

I trained for three epochs using Adam, a learning rate of 0.001 and a batch size of 128.

**Step 7. I tested the models with complete views.**

I first evaluated them with 0% missing information.

This gave us their normal performance when both views were available.

**Results: 0% missing views**

| Model               | Accuracy |
| ------------------- | -------- |
| Early Fusion        | 85.05%   |
| Late Fusion         | 85.61%   |
| Intermediate Fusion | 86.44%   |

Intermediate Fusion performed best, with 86.44% accuracy.

**Step 8. I introduced missing information during testing.**

Now I wanted to investigate what happens when one view disappears.

I did not retrain the models.

I took the already trained models and changed the test inputs.

For selected test images, I randomly chose either the top or bottom view and replaced all its pixels with zeros.

I repeated this at five missing rates:

| Missing rate | What happened                         |
| ------------ | ------------------------------------- |
| 0%           | Both views available                  |
| 25%          | One view removed from 25% of examples |
| 50%          | One view removed from 50% of examples |
| 75%          | One view removed from 75% of examples |
| 100%         | One view removed from every example   |

**Step 9. I recorded the accuracy.**

These were the actual results from Experiment 1:

**Experiment 1: Without Modality Dropout**

| Missing rate | Early Fusion | Late Fusion | Intermediate Fusion |
| ------------ | ------------ | ----------- | ------------------- |
| 0%           | 85.05%       | 85.61%      | 86.44%              |
| 25%          | 73.17%       | 75.64%      | 78.88%              |
| 50%          | 61.27%       | 65.57%      | 71.36%              |
| 75%          | 48.75%       | 55.09%      | 63.53%              |
| 100%         | 36.80%       | 44.72%      | 55.58%              |

**What did I discover?**

As more examples had a missing view, accuracy decreased for all three models.

Intermediate Fusion performed best across all five conditions.

For example, at 100% missing views:

- Early Fusion achieved 36.80%.
- Late Fusion achieved 44.72%.
- Intermediate Fusion achieved 55.58%.

This completed Experiment 1.

# **Phase 4: Second actual experiment**

After Experiment 1, I noticed something important.

All three models struggled when one of their views was missing.

I asked myself:

What if the models learned to handle missing views during training instead of encountering them for the first time during testing?

That was the motivation for Experiment 2.

**Step 10. I changed the training process.**

I introduced Modality Dropout.

**Step 11. I randomly removed views during training.**

This time, during training:

- 70% of examples had both views.
- 30% of examples had one randomly selected view removed.

I replaced the missing view with zeros.

The important difference was that the models now experienced missing information while learning.

**Step 12. I retrained the three models.**

I used the same three architectures and the same general training settings.

| Setting          | Value         |
| ---------------- | ------------- |
| Dataset          | Fashion-MNIST |
| Epochs           | 3             |
| Batch size       | 128           |
| Optimizer        | Adam          |
| Learning rate    | 0.001         |
| Modality Dropout | 30%           |
| Random seeds     | 0, 1, 2       |

The only major experimental change was Modality Dropout.

**Step 13. I tested them again.**

I repeated the same five missing rate conditions used in Experiment 1.

The models were now familiar with missing views because they had experienced them during training.

**Step 14. I recorded the new accuracy results.**

**Experiment 2: With 30% Modality Dropout**

| Missing rate | Early Fusion | Late Fusion | Intermediate Fusion |
| ------------ | ------------ | ----------- | ------------------- |
| 0%           | 84.83%       | 85.10%      | 85.27%              |
| 25%          | 82.66%       | 82.79%      | 83.12%              |
| 50%          | 80.56%       | 80.62%      | 80.95%              |
| 75%          | 78.25%       | 78.26%      | 78.67%              |
| 100%         | 76.06%       | 76.20%      | 76.60%              |

**What did I discover?**

All three models became significantly more robust to missing information.

For example, at 50% missing views:

| Model               | Before | After  | Improvement   |
| ------------------- | ------ | ------ | ------------- |
| Early Fusion        | 61.27% | 80.56% | +19.29 points |
| Late Fusion         | 65.57% | 80.62% | +15.05 points |
| Intermediate Fusion | 71.36% | 80.95% | +9.59 points  |

Intermediate Fusion still achieved the highest accuracy, at 80.95%.

However, the difference between the three models became very small.

At 100% missing views, the improvement was even more impressive:

| Model               | Before | After  | Improvement   |
| ------------------- | ------ | ------ | ------------- |
| Early Fusion        | 36.80% | 76.06% | +39.26 points |
| Late Fusion         | 44.72% | 76.20% | +31.48 points |
| Intermediate Fusion | 55.58% | 76.60% | +21.02 points |

This completed Experiment 2.

# **The complete experiment in chronological order**

## **My complete experiment**

1. Download Fashion-MNIST.
2. Inspect images, labels and dimensions.
3. Split images into top and bottom views.
4. Build Early, Late and Intermediate Fusion models.
5. Check model inputs, outputs and training batches.
6. Train all three models with both views available.
7. Test with 0% missing views.
8. Test with 25%, 50%, 75% and 100% missing views.
9. Record Experiment 1 results.
10. Introduce 30% Modality Dropout during training.
11. Retrain all three models.
12. Repeat the missing view tests.
13. Record Experiment 2 results.
14. Compare both experiments and generate result charts.

# **Final comparison: What did I achieve?**

Accuracy improvement with Modality Dropout

Comparison of all three architectures before and after dropout. Results at each missing rate.

Early beforeEarly afterLate beforeLate afterIntermediate beforeIntermediate after

3047.56582.51000%25%50%75%100%

My main findings were:

1. Without Modality Dropout, Intermediate Fusion was the strongest architecture.
2. As more test examples had missing views, all three models lost accuracy.
3. Introducing Modality Dropout significantly improved all three models.
4. At 50% missing views, all three models achieved approximately 80.5% to 81% accuracy.
5. At 100% missing views, all three models still achieved approximately 76% accuracy.
6. Modality Dropout reduced the performance gap between the three fusion strategies.

**One important detail:** The results are averages across three random seeds. Also, 100% missing means one view is missing from every image, not that both views disappear.

The central research question was:

**Does training with missing information improve the robustness of different fusion architectures when one of their input views becomes unavailable?**

My results strongly support the answer: yes.

Source: [GitHub repository, README and experimental result files](https://github.com/ryan7zoom/missing-modality-fusion?utm_source=chatgpt.com).