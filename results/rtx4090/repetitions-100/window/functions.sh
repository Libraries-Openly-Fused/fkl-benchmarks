# guard functions of the official RTX 4090 attention window script (sha256 cff6f4f0649d82a704b3e024e63ce839bbf184b064d41b9fadb8de3688d662cf), each one unchanged
foreign_gpu() { $NVSMI --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'; }
remote_desktop() { local n; n=$($SS -Htn state established '( sport = :3389 )' | grep -c .); [ "$n" -gt 0 ] && echo "$n open"; }
stop_helpers() {
  [ -n "$MONITOR_PID" ] && { kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""; }
  kill $SAMPLER_PID 2> /dev/null; wait $SAMPLER_PID 2> /dev/null
  kill $LOGGER_PID 2> /dev/null; wait $LOGGER_PID 2> /dev/null
}
finish() {   # finish <message>: stops the helpers, writes the environment after, logs the end
  trap - INT TERM HUP
  stop_helpers
  { date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150; } > $OUT/environment-after.txt 2>&1
  echo "# $(date -Iseconds) GPU window $NAME $1" | tee -a $LOG
  echo "$NAME window end $(date -Iseconds)"
}
helpers_alive() { kill -0 $SAMPLER_PID 2> /dev/null && kill -0 $LOGGER_PID 2> /dev/null; }
busy_cores() { local a b; a=$(head -1 /proc/stat); sleep $IDLE_SECONDS; b=$(head -1 /proc/stat); awk -v a="$a" -v b="$b" -v n=$(nproc --all) 'BEGIN { split(a, x); split(b, y); for (i = 2; i <= 9; i++) { d = y[i] - x[i]; t += d; if (i != 5 && i != 6) s += d }; printf "%.2f", (t > 0 ? n * s / t : 99) }'; }
wait_idle() {
  local name=$1 t0=$(date +%s) load busy gpu rdp cores
  while :; do
    cores=$(busy_cores); load=$(cut -d' ' -f1 /proc/loadavg); busy=$(busy_processes); gpu=$(foreign_gpu); rdp=$(remote_desktop)
    if [ -z "$busy" ] && [ -z "$gpu" ] && [ -z "$rdp" ] && [[ $cores =~ ^[0-9]+[.][0-9]+$ ]] && awk -v l=$cores -v m=$IDLE_CORES 'BEGIN { exit !(l < m) }'; then
      IDLE_NOTE="idle after $(( $(date +%s) - t0 )) s ($cores cores busy, 1-minute load $load)"; return 0
    fi
    if [ $(( $(date +%s) - t0 )) -ge $IDLE_MAX ]; then
      echo "# $(date -Iseconds) $name: the machine is not idle after $IDLE_MAX s ($cores cores busy, 1-minute load $load; busiest: $(ps -eo pcpu,comm --sort=-pcpu | sed -n 2,5p | tr -s ' ' | tr '\n' ','); busy: $(echo $busy | cut -c1-150); GPU: $gpu; remote desktop: $rdp)"
      return 1
    fi
  done
}
own_pids() {
  ps -eo pid=,ppid=,comm=,args= | awk -v f="$1" -v adir="$AGENT_DIR" '
    BEGIN { while ((getline l < f) > 0) { split(l, a, " "); if (a[1] ~ /^[0-9]+$/) own[a[1]] = 1 }; close(f) }
    { n++; pid[n] = $1; ppid[n] = $2; comm[n] = $3; exe[n] = $4; line[n] = $0 }
    END {
      do {
        c = 0
        for (i = 1; i <= n; i++) {
          if (pid[i] in own) continue
          how = ""
          if (ppid[i] in own) how = "descendant"
          else if (adir != "" && comm[i] == "nsys" && index(exe[i], adir "/") == 1 && line[i] ~ / --start-agent( |$)/ && match(line[i], / --session-name profile-[0-9]+( |$)/)) {
            s = substr(line[i], RSTART, RLENGTH); gsub(/[^0-9]/, "", s)
            if (s in own) how = "nsys agent of " s
          }
          if (how != "") { own[pid[i]] = 1; l = line[i]; sub(/^ +/, "", l); print pid[i], how ":", l >> f; c = 1 }
        }
      } while (c)
      for (p in own) print p
    }'
}
others() {
  local g b own d
  own_pids $1 > /dev/null
  g=$(foreign_gpu); b=$(busy_processes); d=$(remote_desktop)
  own=" $(own_pids $1 | tr '\n' ' ') "
  g=$(echo "$g" | awk -F', ' -v own="$own" 'NF && index(own, " " $1 " ") == 0')
  b=$(echo "$b" | awk -v own="$own" 'NF && index(own, " " $1 " ") == 0 && index(own, " " $2 " ") == 0')
  [ -n "$b$g$d" ] && echo "busy: $(echo $b | cut -c1-200); GPU: $g; remote desktop: $d"
}
monitor() { while :; do local o; o=$(others $2); [ -n "$o" ] && echo "$(date -Iseconds) $o" >> $1; sleep 2; done; }
still_quiet() {
  local name=$1 dir=$OUT/$1 o
  o=$(others $dir/run-pids.txt)
  [ -z "$o" ] && [ ! -s $dir/monitor.txt ] && return 0
  echo "# $(date -Iseconds) $name: another job ran during or after the run (now: ${o:-nothing}; during: $(head -3 $dir/monitor.txt 2> /dev/null | tr '\n' ';')): this run is affected"
  return 1
}
csv_ok() {   # csv_ok <file>: present, not empty, complete, no nan field
  [ -s $1 ] && ! grep -q '^# INCOMPLETE' $1 && ! grep -q -i -E '(^|,)[+-]?nan(,|$)' $1
}
IDLE_NOTE=""
