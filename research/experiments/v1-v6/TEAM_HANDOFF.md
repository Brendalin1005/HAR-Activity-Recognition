# Start here

Hi! This is our activity-recognition project. The first version is finished. Your job: **make the
CNN and LSTM models more accurate.**

## Your goal

Beat these scores. They are **validation** scores, shown in Section 10.1 (higher is better):

| Model | Score now |
|---|---|
| CNN | 0.9300 |
| LSTM | 0.9158 |

The models make the most mistakes telling **sitting** and **standing** apart. That is a good place to look.

## How to run the notebook

1. Unzip the folder and upload `HAR_project` to your Google Drive (top level, `My Drive`).
2. Open `har_project.ipynb` in Google Colab.
3. Menu **Runtime → Change runtime type → GPU** (L4 or T4).
4. In the first code cell (**1.1**) set `SAVE_TO_DRIVE = True`.
5. Click the first cell of **Section 12**, then **Runtime → Run before**.
   This runs everything up to Section 11. It is fast because old results are saved.

Every code cell starts with a `# WHAT:` comment that explains what it does.

## What you can change

- The models: **Section 5**
- Which settings are tried: **Sections 8 and 9**
- Training settings (learning rate, epochs, …): `TRAIN_CFG` in **Section 1.3**

After you change code in Section 5, also add 1 to `CACHE_VERSION` in Section 1.3 (for example
`"v1"` → `"v2"`). Otherwise the notebook reuses old saved results.

## 3 important rules

1. **Only look at validation scores while you work.** Run up to Section 11 only (step 5 above).
   Section 12 is the final test. We run it **one time**, at the very end.
2. **Keep CNN and LSTM the same size.** Use the code that sets the model size automatically
   (`solve_width`). Give both models the same training settings.
3. **Don't change** how the data is split or normalized (Sections 2–4).

## Keep a small table

Write down each idea you try:

| What I changed | CNN score | LSTM score |
|---|---|---|
| example: dropout 0.1 → 0.3 | 0.931 | 0.917 |

## When you are done

1. **Runtime → Run all** (one time; this also runs the final test).
2. Send back:
   - `har_project.ipynb` (with the results inside)
   - the `outputs` folder from your Drive
   - your table

## Using an AI assistant?

Tell it first: **"Read AGENTS.md."** That file explains the project and the rules to the AI.
