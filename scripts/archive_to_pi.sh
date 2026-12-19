# Cold storage: copy old training folders to an archive host over ssh ($YOMI_ARCHIVE_HOST:$YOMI_ARCHIVE_DIR/<name>.tar),
# check the checksum on both ends, and only then delete the local copy. Restore one, from the repo folder:
#   ssh $YOMI_ARCHIVE_HOST "cat $YOMI_ARCHIVE_DIR/full_value.tar" | tar -x -C data/full
# Host and folder: YOMI_ARCHIVE_HOST (ssh user@host) and YOMI_ARCHIVE_DIR, from the environment or scripts/local.env
# (git-ignored; see scripts/local.env.example).
cd "$(dirname "$0")/.." && { [ -f scripts/local.env ] && . scripts/local.env; cd data; } || exit 1
H=${YOMI_ARCHIVE_HOST:?set YOMI_ARCHIVE_HOST (ssh user@host) in the environment or scripts/local.env}; D=${YOMI_ARCHIVE_DIR:?set YOMI_ARCHIVE_DIR}; S="ssh -o BatchMode=yes -o ConnectTimeout=20 $H"
$S "mkdir -p $D"
for p in ${@:-full/value-hist full/imit2 full/imit full/league1 full/league3 full/pol-hist full/polh-hist full/polh-summ full/pol-old full/sp4 full/sp5 mini}; do   # or the folders given as arguments (relative to data/)
  [ -d $p ] || continue
  n=$(echo $p | tr / _); h=archive.$n.sha
  rm -f $h
  tar -C $(dirname $p) -cf - $(basename $p) | tee >(sha256sum | cut -c1-64 > $h) | $S "cat > $D/$n.tar.part && mv $D/$n.tar.part $D/$n.tar"
  ok=$?
  for i in $(seq 60); do [ -s $h ] && break; sleep 1; done
  loc=$(cat $h 2>/dev/null); rm -f $h
  rem=$($S "sha256sum $D/$n.tar" | cut -c1-64)
  if [ $ok -eq 0 ] && [ -n "$loc" ] && [ "$loc" = "$rem" ]; then
    echo "$p -> $D/$n.tar  $(du -sh $p | cut -f1)  sha256 $loc" >> archive.log
    rm -rf $p
  else
    echo "$p: copy not verified (exit $ok, $loc vs $rem), kept locally" >> archive.log
  fi
done
echo "done $(date)" >> archive.log
