# Conventions

## Comments
- Comment only the non-obvious *why*: a constraint, a trap, a reason a simpler version fails.
- No change history ("previously", "added after", "used to"); that belongs in git and commit messages.
- No measurement write-ups; put numbers in `docs/` or an experiment's `FINDINGS.md` and link them.
- Don't restate the code. Docstrings are one line unless the contract is subtle.
- Cap a comment at about three lines; if it needs more, it belongs in `docs/`.
