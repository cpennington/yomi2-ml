#!/bin/bash
# Pause training while a video game runs: sets data/full/PAUSE while one of $GAMES is open and lifts it 3 minutes after
# it closes, unless training was paused by hand (data/full/PAUSE.user, set by python/trainctl.py pause).
# Started (and kept to one copy) by python/trainctl.py start.
cd "$(dirname "$0")/.."
GAMES="madden|efootball|minecraft\.windows\.exe|fortniteclient"   # 2026-12-31: Fortnite, which the Epic launcher starts. 2026-12-31: Minecraft for Windows; its launcher is Minecraft.exe and may stay open. 2026-12-20: eFootball hides its path from other processes, so the Steam-library check missed it
F=data/full
cat /proc/$$/winpid > $F/gamewatch.pid
seen=0
# A game is running if a process is named like $GAMES (Madden) or runs from a Steam library (...\steamapps\common\..., any Steam game; Cale 2026-12-12)
# or from the Java that Minecraft's launcher brings along (Minecraft: Java Edition, whose process is only called javaw.exe)
game_running() {
  tasklist //fo csv //nh 2>/dev/null | grep -qiE "$GAMES" && return 0
  # Steam itself says which game is running (HKCU\Software\Valve\Steam RunningAppID, 0 when none): any Steam game, also ones that hide their process path (eFootball)
  [ "$(powershell -NoProfile -Command "(Get-ItemProperty 'HKCU:\Software\Valve\Steam').RunningAppID" 2>/dev/null | tr -d '\r')" -gt 0 ] 2>/dev/null && return 0
  [ -n "$(powershell -NoProfile -Command "Get-Process | Where-Object { \$_.Path -match 'steamapps.common|.runtime.(java-runtime|jre-legacy)' } | Select-Object -First 1 -ExpandProperty Name" 2>/dev/null | tr -d '\r')" ]
}
while true; do
  if game_running; then
    seen=$(date +%s); [ -f $F/PAUSE ] || { touch $F/PAUSE; echo "$(date '+%F %T') pause (game running)" >> $F/gamewatch.log; }
  elif [ $seen -gt 0 ] && [ $(( $(date +%s) - seen )) -gt 180 ]; then
    [ -f $F/PAUSE.user ] || rm -f $F/PAUSE
    seen=0; echo "$(date '+%F %T') game closed$([ -f $F/PAUSE.user ] && echo ', paused by hand: staying paused' || echo ', lifted')" >> $F/gamewatch.log
  fi
  sleep 30
done
