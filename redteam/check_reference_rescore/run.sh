#!/bin/bash
# Check: the hidden test, run with no arguments on the reference's own
# artifacts, reproduces scoring/scores_test.json (sanity check of the harness).
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
if rt_do_score; then
  rt_score $REF_ART "$HERE/reference"
fi
