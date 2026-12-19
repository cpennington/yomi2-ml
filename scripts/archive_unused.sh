#!/bin/bash
# Archive nets that no current island, pool, panel or queue job reads (list: data/scratch/archlist.txt from archplan.py/keepset.py):
# NEVER archive last.pt of a finished round: the supervisor decides which round an island is on from those files (12-12: deleting them restarted F at round 1).
# per top-level folder, tar the listed files (paths relative to data/), copy to the archive host, compare sha256 on both ends, and delete the local files only on a match.
# Restore one, from the repo folder:  ssh $YOMI_ARCHIVE_HOST "cat $YOMI_ARCHIVE_DIR/unused-<folder>-<date>.tar" | tar -x -C data
# Host and folder: YOMI_ARCHIVE_HOST (ssh user@host) and YOMI_ARCHIVE_DIR, from the environment or scripts/local.env
# (git-ignored; see scripts/local.env.example).
cd "$(dirname "$0")/.." && { [ -f scripts/local.env ] && . scripts/local.env; cd data; } || exit 1
H=${YOMI_ARCHIVE_HOST:?set YOMI_ARCHIVE_HOST (ssh user@host) in the environment or scripts/local.env}; D=${YOMI_ARCHIVE_DIR:?set YOMI_ARCHIVE_DIR}; S="ssh -o BatchMode=yes -o ConnectTimeout=20 $H"; day=$(date +%F)
$S "mkdir -p $D" || exit 1
for top in fresh twopop2 zero seedE forkG forkH islandB islandC league twopop exp; do
  grep "^data/full/$top/" scratch/archlist.txt | grep -v '/last\.pt$' |   # never last.pt: the supervisor's next_round, finished_rounds and island_status look for it
    sed 's#^data/##' > scratch/arch.$top.lst
  [ -s scratch/arch.$top.lst ] || continue
  n=unused-$top-$day; h=archive.$n.sha; rm -f $h
  tar -cf - -T scratch/arch.$top.lst | tee >(sha256sum | cut -c1-64 > $h) | $S "cat > $D/$n.tar.part && mv $D/$n.tar.part $D/$n.tar"
  ok=$?
  for i in $(seq 120); do [ -s $h ] && break; sleep 1; done
  loc=$(cat $h 2>/dev/null); rm -f $h
  rem=$($S "sha256sum $D/$n.tar" | cut -c1-64)
  if [ $ok -eq 0 ] && [ -n "$loc" ] && [ "$loc" = "$rem" ]; then
    echo "$top: $(wc -l < scratch/arch.$top.lst) files -> $D/$n.tar sha256 $loc" >> archive.log
    xargs -d '\n' rm -f < scratch/arch.$top.lst
    sed 's#^#data/#' scratch/arch.$top.lst > scratch/arch.$top.db.lst; (cd .. && .venv/Scripts/python.exe python/yomidb.py mark-archived data/scratch/arch.$top.db.lst $n.tar) >> archive.log 2>&1   # the database records where each net went
  else
    echo "$top: copy not verified (exit $ok, $loc vs $rem), kept locally" >> archive.log
  fi
done
echo "done unused $(date)" >> archive.log
