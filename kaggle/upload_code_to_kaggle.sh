#!/usr/bin/env bash
# Upload the committed SmartRoute code to the private Kaggle dataset k230713/smartroute-code
# as a new version. Notebooks with that dataset attached use it instead of cloning GitHub.
#
#   bash kaggle/upload_code_to_kaggle.sh "what changed"
#
# Needs the Kaggle CLI (D:/fyp/tools/kaggle) logged in with ~/.kaggle/access_token.
# Only COMMITTED files are uploaded (git archive), so .env files and local data never are.
set -euo pipefail

MESSAGE="${1:-code update}"
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
KAGGLE="${KAGGLE:-/d/fyp/tools/kaggle/Scripts/kaggle.exe}"
WORK="${WORK:-/d/fyp/tools/kaggle-upload}"
DATASET="k230713/smartroute-code"

if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  echo "Uncommitted changes in tracked files: commit first, so Kaggle runs code that is in git." >&2
  exit 1
fi

rm -rf "$WORK/smartroute-code"
mkdir -p "$WORK/smartroute-code"
BRANCH="$(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
COMMIT="$(git -C "$REPO" log -1 --format='%h %ad %s' --date=short) (branch $BRANCH)"
git -C "$REPO" archive --format=zip -o "$WORK/smartroute-code/smartroute-src.zip" HEAD
python - "$WORK/smartroute-code/smartroute-src.zip" "$COMMIT" <<'EOF'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "a") as z:
    z.writestr("COMMIT.txt", sys.argv[2] + "\n")
EOF
cat > "$WORK/smartroute-code/dataset-metadata.json" <<EOF
{"title": "smartroute-code", "id": "$DATASET", "licenses": [{"name": "other"}]}
EOF

# The Kaggle CLI on Windows fails on folder arguments that contain "/", so run from the parent folder.
cd "$WORK"
"$KAGGLE" datasets version -p smartroute-code -m "$COMMIT: $MESSAGE"
echo "Uploaded $COMMIT to $DATASET"
