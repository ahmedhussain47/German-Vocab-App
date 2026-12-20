#!/usr/bin/env bash
# Commit data/vocabulary.db back to the repo if it changed, then push with retries.
# Exits non-zero if the state could not be pushed (the caller then refuses to send).
set -euo pipefail

message="${1:-chore: update vocabulary state}"
db="data/vocabulary.db"
branch="${GITHUB_REF_NAME:-main}"

export GIT_AUTHOR_NAME="github-actions[bot]"
export GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME"
export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"

feed="data/widget.json"  # small public word list for the phone widget
git add -- "$db"
[ -f "$feed" ] && git add -- "$feed"
if git diff --cached --quiet; then
  echo "Vocabulary state unchanged; nothing to commit."
  exit 0
fi

git commit --quiet -m "$message"

for attempt in 1 2 3 4 5; do
  if git pull --quiet --rebase origin "$branch" && git push --quiet origin "HEAD:$branch"; then
    echo "Vocabulary state pushed ($(git rev-parse --short HEAD))."
    exit 0
  fi
  git rebase --abort >/dev/null 2>&1 || true
  echo "Push attempt $attempt failed; retrying."
  sleep $((attempt * 5))
done

echo "::error::Could not push vocabulary state after 5 attempts."
exit 1
