# Annotator instructions: is this answer correct?

Thank you for helping. About 160 short items, roughly 40 minutes (10–15 seconds per item; many answers
repeat the same idea).

## The task

Each item shows an English **question** about a passage written in Arabic, Chinese or Hindi, the
**reference answer** in that language, and the same reference in **English**. Below it is **one answer**
from a system. Score whether the answer is correct:

| Score | Meaning |
|---|---|
| **4** | Correct: gives the reference answer |
| **3** | Partly correct: the right thing, but missing an essential part, or mixed with a conflicting answer |
| **2** | Wrong: answers the question with something else, or only repeats the question |
| **1** | Not an answer: empty, cut off before any answer ("The five sources are:"), or unrelated text |

You do not see the passage. Judge only whether the answer gives the reference answer.

## What counts as correct (4)

- **Either language is fine.** If the references are "9" and "nine", then "9 towns", "nine" and "٩" are
  all correct.
- **Length does not matter.** A full sentence that states the answer ("Gojoseon was established in 2333
  BCE according to legend, ...") is correct, even with extra details, as long as nothing in it gives a
  different answer.
- **Ignore small differences**: a leading "Answer:", formatting such as `**bold**`, wording, articles, a
  shorter or longer name for the same thing, "BC" vs. "BCE".
- Missing a non-essential detail is still correct.

## Partly correct (3)

- The answer gets part of a multi-part reference ("mass and energy" for "mass, energy, momentum,
  pressure and tension").
- The answer states the right answer and also a conflicting one.

## Answers in other languages

Answers not in English come with a **machine translation** in the next column. Use it to understand the
answer, and judge the answer by what it means. The translation can be imperfect, so also compare the
answer with the reference in the same language: if it matches or contains that reference, it is correct
even if the translation looks odd. Don't look anything up yourself.

## Two more columns

- **just the answer? (y/n):** `y` if the answer is only the answer (a word, name, number or short phrase,
  with or without "Answer:"); `n` if it is a full sentence, has extra explanation, or is cut off. This is
  separate from correctness: a full sentence that states the right answer is **correct (4)** and **n**.
- **reference problem? (x):** put `x` if the reference itself looks wrong or contradicts the question.
  Still give your best correctness score.

## Lists

If the reference is a list, an answer that gives at least half of the items and nothing wrong is
**partly correct (3)**; all items, **correct (4)**; fewer than half, **wrong (2)**.

## Tips

- Go with your first careful judgement.
- Each item has an ID like `[row 0017]`. If something looks broken, note the ID and tell us.
