#!/bin/sh
# no GPU kernel: which processes are in the KFD list when a program under rocprofv3 has started a child command?
echo "me $$"; for p in $(ls /sys/class/kfd/kfd/proc); do echo "entry $p comm $(cat /proc/${p%%_*}/comm 2>/dev/null) parent $(awk '/PPid/{print $2}' /proc/${p%%_*}/status 2>/dev/null)"; done
