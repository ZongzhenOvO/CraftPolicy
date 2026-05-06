#!/bin/bash

# Only kill this user's matching processes; avoid touching other users.
pkill -u "$USER" -9 -f '^CarlaUE4-Linux$' 2>/dev/null || true

pgrep -u "$USER" -f 'carla-rpc-port' | xargs -r kill 2>/dev/null || true
pgrep -u "$USER" -f 'scripts/run.py' | xargs -r kill 2>/dev/null || true
pgrep -u "$USER" -f 'fine_tuner/train.py' | xargs -r kill 2>/dev/null || true

wait