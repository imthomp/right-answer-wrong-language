# Your part of the pilot

Two short tasks, about 10–15 minutes each. The point is to find anything confusing in the instructions
before the main round, so **write down every moment of hesitation** (the "note" column, or a list of row
numbers). Pilot labels do not go into the paper, and none of these items appear in the main batches.

**Don't open** `key_pilot_harness.json` or `key_pilot_xmrc.json` (or any `key_*.json`) until you're done:
they say which model wrote each answer and what the automatic scores said.

## Task 1: is this answer correct? (30 rows)

1. Read `../INSTRUCTIONS_harness.md` (2 minutes).
2. Label `pilot_harness.tsv`, choosing **one** way:
   - **mteval:** upload `pilot_harness.tsv` as a batch in **adequacy** mode, add yourself as the evaluator,
     open your rating link, and set the adequacy slider for each row (4 correct, 3 partly correct,
     2 wrong, 1 not an answer; ignore fluency). Then download the results and save them as
     `../results/pilot_harness_<yourname>.tsv`.
   - **Spreadsheet:** open `pilot_harness_sheet.csv`, fill the `score 1-4` column (and `note` where unsure),
     and save it in place (keep CSV format).

## Task 2: rank three answers (30 items)

1. Read `../INSTRUCTIONS_xmrc.md` (2 minutes).
2. Label `pilot_xmrc.tsv`, choosing **one** way:
   - **mteval:** upload `pilot_xmrc.tsv` in **rank** mode (three systems, ties allowed), rank each item
     (1 best; equal answers get the same number), download the results and save them as
     `../results/pilot_xmrc_<yourname>.tsv`.
   - **Spreadsheet:** open `pilot_xmrc_sheet.csv` and fill `rank A`, `rank B`, `rank C` (and `note`).

## When you're done

Tell Claude. It will:
- compare your labels with the automatic scores, to see which kinds of answers you found hard;
- read your notes and tighten the instructions where they caused hesitation;
- then give you the main batches (`../batch_harness_strat.tsv`, `../batch_xmrc.tsv`) and a short message
  for the other annotators.

Optional but recommended before the main round: write one or two sentences in `../prediction.md` saying
which score you expect humans to agree with most, and roughly how strongly. Writing it down before
labelling makes the result more credible whichever way it comes out.
