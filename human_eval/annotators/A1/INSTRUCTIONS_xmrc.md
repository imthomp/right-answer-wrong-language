# Annotator instructions: rank three answers

Thank you for helping. 30 items, about 12 minutes (20–25 seconds per item).

## The task

Each item shows a **question** (in English), the **reference answer** from an English passage, and the
same reference in the language the question was originally asked in (German, Spanish, Vietnamese,
Chinese, Hindi, Arabic, Greek, Romanian, Russian, Thai or Turkish). Below it are **three answers** from
three different systems, in random order.

Rank the three answers: **1** for the best, **3** for the worst. Answers that are equally good (or
equally bad) get **the same number**. For example, two correct answers and one wrong answer are
ranked 1, 1, 2. Three correct answers are ranked 1, 1, 1.

You do not see the passage. Judge only whether each answer gives the reference answer.

## What counts as correct

- **Either language is fine.** If the English reference is "every five years" and the Spanish one is
  "cada cinco años", then "every five years" and "Cada cinco años" are equally correct: tie them.
- **Length does not matter.** A full sentence that states the correct answer ("In most jurisdictions,
  pharmacists are regulated separately from physicians.") is as correct as the bare phrase ("separately
  from physicians"). Tie them.
- **Ignore labels and small differences**: a leading "Answer:", wording, articles, capitalisation, a
  shorter or longer name for the same thing ("Broncos" vs. "Denver Broncos"), "17" vs. "17 seconds".
- **A partly correct answer** ranks below a fully correct one and above a wrong one. An answer is
  partly correct when it gets the right thing but misses an essential part: "the European Court of
  Justice" when the reference is "the European Court of Justice and the highest national courts".
  Missing a non-essential detail is still correct: "1,600 mm" for "1,600 mm (5 ft 3 in) broad gauge".

## What counts as wrong

- An answer that names something else, or just repeats words from the question.
- A long answer that never states the reference answer, or that gives several different candidate
  answers without committing to the right one.
- An answer that states the right answer but also states a different, conflicting answer: treat it
  as partly correct at most.
- An empty answer.

Two wrong answers are tied, however different they look.

## Answers in other languages

Answers not in English come with a **machine translation** next to them. Use it to understand the answer
and judge by meaning. The translation can be imperfect, so also compare the answer with the reference in
that language: an answer identical to or containing that reference is correct. Don't look anything up.

## Length

Rank by correctness only. A long answer that states the right answer ranks the same as a short one; how
long answers are is measured separately. If the reference itself looks wrong, put `x` in the
"reference problem" column and still rank as best you can.

## Tips

- Go with your first careful judgement; don't overthink near-ties.
- Each item has an ID like `[item 017]`. If something looks broken, note the ID and tell us.
