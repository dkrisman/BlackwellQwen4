#!/usr/bin/env bash
# Host-RAM breakdown of an engine container (ours, 2026-12-04): cgroup totals + every mapping >= 1 GiB per process
# (Size/Rss/Shmem/AnonHugePages from smaps, read inside the container as root). Usage: hostmem.sh CONTAINER
C=$1
id=$(docker inspect -f '{{.Id}}' "$C") || exit 1
cg=/sys/fs/cgroup/system.slice/docker-$id.scope
echo "== $C $(date -Is)"
awk '/^(anon|shmem|file|anon_thp|unevictable) /{printf "  cgroup %-11s %6.2f GiB\n",$1,$2/2^30}' $cg/memory.stat
awk '{printf "  cgroup current     %6.2f GiB\n",$1/2^30}' $cg/memory.current
docker exec "$C" sh -c 'for p in /proc/[0-9]*; do
  [ -r $p/smaps ] || continue
  awk -v pid=${p#/proc/} -v cmd="$(tr "\0" " " < $p/cmdline | cut -c1-60)" "
    /^[0-9a-f]+-[0-9a-f]+ /{name=\$6\" \"\$7}
    /^Size:/{sz=\$2} /^Rss:/{rss=\$2} /^Shared_Clean:|^Shared_Dirty:/{sh+=\$2}
    /^AnonHugePages:/{thp=\$2}
    /^VmFlags:/{ if (sz>=1048576 && rss>=524288) printf \"  pid %s %-20s size %6.2f rss %6.2f thp %6.2f GiB %s [%s]\\n\",pid,substr(cmd,1,20),sz/2^20,rss/2^20,thp/2^20,name,(\$0~/ lo /?\"locked\":\"\"); sh=0 }
  " $p/smaps 2>/dev/null
done'
