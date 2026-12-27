# Working on this repository

`main` is protected. Nobody can push to it directly, force-push it or delete it.
Every change goes through a pull request. An approval is not required, so you can merge your own.

## Making a change

```bash
git switch main && git pull --ff-only
git switch -c fix/short-description      # or feat/..., docs/..., chore/...
# edit, then:
python -m pytest -q
git add <the files you changed>
git commit -m "Say what changed"
git push -u origin fix/short-description
gh pr create --base main
gh pr merge --merge --delete-branch
```

Keep pull requests small and merge them within a few days. Long-lived branches cause most conflicts.
Do not reformat files you are not otherwise changing.

If you already committed on your local `main`, move the work to a branch:

```bash
git switch -c fix/short-description
git push -u origin fix/short-description
```

## Handling conflicts

The author of the pull request resolves its conflicts, on their own branch, never on `main`.

```bash
git fetch origin
git merge origin/main
git status                               # lists the files in conflict
# edit each file and remove the <<<<<<<, ======= and >>>>>>> lines
git add <file>
git commit
python -m pytest -q
git push
```

`git merge --abort` returns to where you were before the merge.

1. Read both sides before choosing. Keep both changes when they do different things.
2. If you do not understand the other side, ask the person who wrote it (`git log origin/main -- <file>`).
3. Do not accept "ours" or "theirs" for a whole source file.
4. Do not merge generated files by hand, such as metrics, reports and lockfiles. Take the version from `main`, then run the script that creates them again.
5. For the word lists in `src/amner/resources/`, keep the lines from both sides and remove duplicates.
6. Run the tests after resolving. A merge without conflict markers can still be wrong.
7. Do not force-push a branch that someone else is using.

## Undoing a merged change

Open a pull request with the revert:

```bash
git switch main && git pull --ff-only
git switch -c revert/short-description
git revert -m 1 <merge commit>
```
