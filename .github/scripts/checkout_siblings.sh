#!/usr/bin/env bash
# Clone the sibling repositories next to l2co, for the pull request jobs.
#
# The name that counts is the branch name of the l2co pull request (its head
# branch). To test a change that spans two repositories, give the branch in the
# sibling repository exactly the same name. The rule, for each sibling:
#
#   1. A pull request into 'main' uses 'main'.
#   2. Otherwise, use the sibling branch with the name of the pull request
#      branch, if it exists.
#   3. Otherwise, use 'develop'.
#
# GitHub sets GITHUB_BASE_REF and GITHUB_HEAD_REF on a pull request. Run this
# from the directory that contains l2co/.
set -euo pipefail

base=${GITHUB_BASE_REF:?not a pull request}
head=${GITHUB_HEAD_REF:?not a pull request}
echo "l2co pull request: '$head' into '$base'"

for repo in l2co-tasks l2co-optimizers f3dasm bessaplots; do
  url=https://github.com/bessagroup/$repo.git
  if [ "$base" = main ]; then
    ref=main
    why="the pull request goes into main"
  else
    ref=develop
    why="no branch '$head' in $repo"
    # A pull request from 'main' (a back-merge) still tests against develop.
    if [ "$head" = main ]; then
      why="the pull request comes from main"
    else
      # Assigned on its own line, so that a network error stops the job
      # instead of looking like a missing branch.
      found=$(git ls-remote "$url" "refs/heads/$head")
      if [ -n "$found" ]; then
        ref=$head
        why="same name as the pull request branch"
      fi
    fi
  fi
  git clone --quiet --depth 1 --branch "$ref" "$url" "$repo"
  echo "$repo: branch '$ref' at $(git -C "$repo" rev-parse --short HEAD) ($why)"
done
