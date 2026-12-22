#!/bin/bash
# Send a message to the Claude session that looks after the experiments: bash scripts/notify_owner.sh <subject> [session id] < body
# The session is the given id, or, when that is empty or no longer accepts messages, the id in data/full/queue/OWNER (local, never committed). Logged to queue/callback.log.
# To find a session's id: the bridgeSessionId in ~/.claude/sessions/<pid>.json of the session that should get the messages.
cd "$(dirname "$0")/.." || exit 0
export PATH="$PATH:$HOME/.local/bin"
Q=${YOMI_QUEUE:-data/full/queue}; subject=$1; body=$(cat); default=$(head -1 $Q/OWNER 2>/dev/null | tr -d '\r ')
command -v claude > /dev/null 2>&1 || { echo "$(date '+%F %T') $subject: no claude CLI" >> $Q/callback.log; exit 1; }
for to in $(printf '%s\n' "$2" "$default" | awk 'NF && !seen[$0]++'); do
  echo "$(date '+%F %T') sending $subject to $to (${#body} bytes)" >> $Q/callback.log
  out=$(timeout 180 claude -p "$subject. Automatic message from $(hostname)'s experiment queue; details follow." --cloud "$to" --output-format json <<< "$body" 2>&1)
  printf '%s\n' "$out" >> $Q/callback.log
  grep -q '"ok":true' <<< "$out" && exit 0
  echo "$(date '+%F %T') $subject: sending to $to failed" >> $Q/callback.log
done
exit 1
