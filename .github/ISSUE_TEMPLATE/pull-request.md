---
name: Pull Request
about: Describe a pull request and record the evidence reviewers need
title: ''
labels: ''
assignees: ''

---

## Linked Issue
Closes #

## Summary of Changes
What changes were made, and why?

## Implementation
How were the changes implemented? Were any important decisions made during development?

## How to Test
List the exact commands a reviewer should run and the results you observed.

```bash
# command
```

Observed result:

## Coding Model
Which AI model or agent produced or assisted with the code? Write `none` if no AI was
used.

## Agent Session
Link or summarize the agent session(s) used, including the harness and any relevant
session ID.

## Known Limitations
Are there any limitations, known issues, or follow-ups reviewers should know about?

## Reviewer Checklist
- [ ] PR is linked to an existing issue with `Closes #<issue number>`
- [ ] The issue's Definition of Done has been met
- [ ] Tests/checks were run and the actual results are recorded above
- [ ] The diff is limited to the issue scope and contains no unrelated files
- [ ] No datasets, images, secrets, credentials, or model binaries were added
- [ ] Documentation was updated if behavior, setup, or dependencies changed
- [ ] At least one other team member has reviewed and approved the PR
