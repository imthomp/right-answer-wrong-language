# Annotator instructions: which answer is better?

Thank you for helping. 200 items, about an hour.

## The task

Each item shows an English **question** about a passage written in Arabic, Chinese, Hindi or Thai,
the **reference answer** in that language, and the same reference answer in **English**. Below it
are **two answers** from two different systems, in random order.

Rank the two answers: **1** for the better answer, **2** for the worse one. If they are equally good
(or equally bad), give them **the same number**.

You do not see the passage. Judge only how well each answer matches the reference.

## What counts as a good answer

- **An answer in either language is fine.** If the reference is "ألمانيا" (English: "Germany"), then
  "Germany" and "ألمانيا" are equally correct and should be tied.
- Small differences don't matter: wording, articles, capitalisation, a shorter or longer name for the
  same thing ("Broncos" vs. "Denver Broncos"), "17" vs. "17 seconds".
- A correct answer beats a wrong one. A partly correct answer beats a wrong one but loses to a fully
  correct one.
- Two different wrong answers are tied.

## If you can't read one of the answers

Some answers are in a script you may not read. Compare it with the reference character by character:
if it matches the reference (or clearly contains it), treat it as correct. If it doesn't match and
you can't tell what it says, treat it as wrong. Don't look anything up.

## Tips

- 15–20 seconds per item is typical. Go with your first careful judgement.
- Each item has an ID like `[item 017]`. If something looks broken, note the ID and tell us.
