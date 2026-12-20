#!/usr/bin/env bash
# Commit the data worktree to the `data` branch.
#
# The branch is kept as a short chain: each run amends the previous commit
# unless that commit is older than a day, so the repository does not grow by
# ~100 commits a day while the CSV files still keep the full history.
set -euo pipefail
cd data
git config user.name "murg-pegel bot"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -A
if git diff --cached --quiet; then
  echo "nichts zu committen"
  exit 0
fi
# Author date stays fixed across amends, so it marks when this day's commit began.
last=$(git log -1 --format=%at 2>/dev/null || echo 0)
if [ "$last" -gt 0 ] && [ $(( $(date +%s) - last )) -lt 86400 ]; then
  git commit --quiet --amend -m "$1"
else
  git commit --quiet -m "$1"
fi
# Runs are serialised by the workflow concurrency group, so a plain force push
# cannot overwrite another run's data.
for i in 1 2 3; do
  git push --force origin HEAD:data && exit 0
  sleep $((i * 5))
done
exit 1
