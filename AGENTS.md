# Instructions for coding agents

- Start at notes/HANDOFF.md (CURRENT STATE block; private, gitignored). Append to notes/research_log.md every session.
- Follow BYU_ORC_AGENTS.md (cluster rules). Never use /tmp; scratch goes under /nobackup/autodelete/usr/it238/raww_scratch/
  and is deleted when done.
- Git: local `main` holds the full private history (paper, answer keys, labels). It has no upstream and must NEVER be
  pushed. The public repo (origin/main) receives code-only changes, copied file by file into a temporary worktree
  from origin/main, committed there, and pushed. Never force-push. No AI attribution in commits.
- Layout: legacy entry points live at the repo root (evaluate*.py, qa_utils.py, ...). Do not move them before the
  ARR submission unless every reference (scripts, sbatch, harness_tasks, tests) is updated and tested in the same commit.
- Every bug fix gets a regression test. Run `pytest` and `uvx ruff check .` before committing.
- Run `~/tools/repokit/bin/repokit check --run .` before ending a session and drive errors to zero
  (justified exceptions go in repokit.toml with a reason).
- Paper numbers come from analysis/generate_macros_v2.py -> latex/macros_v2.{json,tex}, never hand-typed;
  analysis/scan_hardcoded_numbers.py must report 0 unexplained literals.
