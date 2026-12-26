#!/bin/bash
set -eu
rm -f /logs/verifier/reward.txt /logs/verifier/score.json
python -I /tests/score.py
test -s /logs/verifier/reward.txt
