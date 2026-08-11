# Two-Researcher Collaboration Workflow

This repository is designed for asynchronous, multi-device collaboration between two researchers. 

## The Core Rule
**Never directly perform experimental development on `main`. `main` must remain the stable, tested baseline.**

## Standard Workflow

1. **Synchronize**: Before starting work, always pull the latest stable baseline.
   ```bash
   git checkout main
   git pull origin main
   ```
2. **Branch**: Create an isolated workspace.
   ```bash
   git checkout -b research/my-new-idea
   ```
3. **Develop & Test**: Work locally on your branch. Run `uv run pytest tests/` to ensure nothing is broken.
4. **Commit**: Keep commits small and logical.
   ```bash
   git add .
   git commit -m "research: add isolation forest baseline"
   ```
5. **Push**: Send your branch to GitHub.
   ```bash
   git push -u origin research/my-new-idea
   ```
6. **Review**: Open a Pull Request on GitHub. Your partner must review the code, verify there are no leaked API keys, and approve the PR.
7. **Merge**: Once approved, merge the PR into `main` and delete the branch.
8. **Re-synchronize**: Both researchers run `git checkout main && git pull origin main` to sync their local environments.

## Resolving Common Git Scenarios

### Scenario A: Both modified different files in parallel branches.
**Solution**: Create Pull Requests normally. Git will merge them cleanly into `main` without conflict.

### Scenario B: Both modified the exact same file.
**Solution**: The second person to open a Pull Request will see a "Merge Conflict" warning. Resolve the conflict manually locally or in the GitHub UI, ensuring both logic streams are preserved, and re-run the tests.

### Scenario C: You forgot to pull `main` before branching.
**Solution**: While on your branch, run `git rebase main` (if you haven't pushed yet) or `git merge main` to integrate the upstream changes. Never use `git push --force` on `main`.

### Scenario D: Local changes are unfinished, but you need to switch branches.
**Solution**: Do not commit broken code. Use `git stash` to save your work, switch branches, and later use `git stash pop` to restore it.

### Scenario E: A bad commit entered `main`.
**Solution**: Do not force-push `main` backwards. Use `git revert <commit_sha>` to create a new commit that safely undoes the bad changes.
