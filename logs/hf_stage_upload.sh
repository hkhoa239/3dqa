#!/bin/bash
# Stage data/ for the private HF dataset hk239/3dqa (user choices, 2026-12-16: everything except raw ScanNet scans;
# symlinked folders as real copies; frames_square as one tar per scene) and upload it with the resumable
# large-folder uploader. Staging uses hardlinks (same filesystem), so it costs no extra space except the tars.
set -u
cd /mnt/data1/cover
LOG=logs/hf_upload.log
S=/mnt/data1/cover/.hf_stage/3dqa
D=/mnt/data1/cover/data
echo "STAGE start $(date '+%m-%d %H:%M') pid $$" >> $LOG
mkdir -p $S/scannetv2/frames_square
for x in ScanQA SQA referIt sr3d openeqa habitat_data; do [ -e $S/$x ] || cp -al $D/$x $S/$x; done
rm -f $S/openeqa/hm3d_states_dl/dropbox_page.html $S/openeqa/hm3d_states_dl/rgb_probe.bin $S/openeqa/hm3d_states_dl/open-eqa-hm3d-states-v0.tgz
rm -rf $S/sr3d/.cache $S/sr3d/.gitattributes
for l in hm3d habitat-test-scenes; do
  if [ -L $S/habitat_data/scene_datasets/$l ]; then rm $S/habitat_data/scene_datasets/$l; cp -rlL $D/habitat_data/scene_datasets/$l $S/habitat_data/scene_datasets/$l; fi
done
for x in ScanQA_uniform12 SQA_uniform12; do [ -e $S/scannetv2/$x ] || cp -al $D/scannetv2/$x $S/scannetv2/$x; done
for x in ScanQA_dev12 ScanQA_devL12; do [ -e $S/scannetv2/$x ] || cp -rlL $D/scannetv2/$x $S/scannetv2/$x; done
ls $D/scannetv2/frames_square | xargs -P 8 -I{} sh -c '[ -s "'$S'/scannetv2/frames_square/{}.tar" ] || tar -cf "'$S'/scannetv2/frames_square/{}.tar.part" -C "'$D'/scannetv2/frames_square" "{}" && mv "'$S'/scannetv2/frames_square/{}.tar.part" "'$S'/scannetv2/frames_square/{}.tar"'
cp logs/hf_README.md $S/README.md
# checks: no symlinks, no partial tars, every scene packed, flagged pages absent
nl=$(find $S -type l | wc -l); np=$(find $S -name "*.part" | wc -l)
nt=$(ls $S/scannetv2/frames_square/*.tar | wc -l); ns=$(ls $D/scannetv2/frames_square | wc -l)
nf=$(find $S -type f ! -path "*/.cache/*" | wc -l); sz=$(du -sh $S | cut -f1)
echo "STAGE checks: symlinks $nl, partial tars $np, tars $nt of $ns scenes, files $nf, size $sz" >> $LOG
if [ "$nl" -ne 0 ] || [ "$np" -ne 0 ] || [ "$nt" -ne "$ns" ] || [ -e $S/openeqa/hm3d_states_dl/dropbox_page.html ]; then echo "STAGE FAILED $(date '+%m-%d %H:%M')" >> $LOG; exit 1; fi
echo "UPLOAD start $(date '+%m-%d %H:%M')" >> $LOG
source .venv/bin/activate
for attempt in 1 2 3 4 5; do
  if hf upload-large-folder hk239/3dqa $S --repo-type dataset --num-workers 8 --no-bars >> logs/hf_upload_detail.log 2>&1; then echo "UPLOAD DONE $(date '+%m-%d %H:%M')" >> $LOG; exit 0; fi
  echo "UPLOAD attempt $attempt failed $(date '+%m-%d %H:%M'); retrying (resumable)" >> $LOG; sleep 300
done
echo "UPLOAD FAILED after 5 attempts $(date '+%m-%d %H:%M')" >> $LOG
