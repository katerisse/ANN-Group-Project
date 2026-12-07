---
name: Experiment
about: Propose an experiment whose outcome is not yet known
title: ''
labels: ''
assignees: ''

---

## Goal
What question should this experiment answer, and why does it matter?

## Definition of Done
- [ ] Dataset/path, split protocol, seeds, preprocessing, architecture, optimizer,
      learning rate, batch size, training budget, package versions, and git SHA recorded
- [ ] Baseline and comparison models use identical settings except for the tested variable
- [ ] Metrics saved as produced by the evaluation code
- [ ] Failed, negative, or inconclusive results included
- [ ] Results documented in the location named in the Plan

## Hypothesis
What do you expect to happen, and why?

## Plan
1. Set up the experiment and record its settings
2. Run the baseline and comparison under identical settings
3. Evaluate and document the results, including limitations

## Out of Scope
What will this experiment not test or change?

## Planning Model
Which AI model or agent helped plan this issue (for example `opencode/big-pickle`)?

## Planning Chat
Link or summarize the planning session where this issue was scoped.

## Results
What actually happened? Record the measured outcomes and links to the PR.
Use `TODO` until the experiment is complete.
