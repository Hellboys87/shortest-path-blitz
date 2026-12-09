import os
from heapq import heappush, heappop
from itertools import islice

INF = 1 << 62


def main():
    for name in os.listdir("/input"):
        if name.endswith(".in"):
            break
    else:
        return
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    it = iter(map(int, data.split()))
    n = next(it)
    m = next(it)
    q = next(it)

    ans = [-1] * q

    if m == 0:
        # No edges: only s == t is reachable, at distance 0.
        for qi, (s, t) in enumerate(islice(zip(it, it), q)):
            if s == t:
                ans[qi] = 0
        _write(name[:-3], ans)
        return

    adj = [[] for _ in range(n)]
    cmax = 0
    for u, v, w in islice(zip(it, it, it), m):
        adj[u].append((v, w))
        if w > cmax:
            cmax = w

    # Group queries by source; within a source, group by target so
    # repeated (s, t) pairs cost nothing and each source's search stops
    # as soon as its distinct targets are all settled.
    by_src = {}
    for qi, (s, t) in enumerate(islice(zip(it, it), q)):
        tg = by_src.get(s)
        if tg is None:
            by_src[s] = {t: [qi]}
        else:
            lst = tg.get(t)
            if lst is None:
                tg[t] = [qi]
            else:
                lst.append(qi)

    push = heappush
    pop = heappop
    use_dial = cmax <= 64
    if use_dial:
        nb = cmax + 1
        full_mask = (1 << nb) - 1
    for s, tg in by_src.items():
        same = tg.pop(s, None)
        if same is not None:
            for qi in same:
                ans[qi] = 0
            if not tg:
                continue
        dist = [INF] * n
        dist[s] = 0
        if not use_dial:
            heap = [(0, s)]
            while heap:
                d, u = pop(heap)
                if d != dist[u]:
                    continue
                lst = tg.pop(u, None)
                if lst is not None:
                    for qi in lst:
                        ans[qi] = d
                    if not tg:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
            continue
        # Dial's algorithm: circular buckets of width cmax + 1, with a
        # bitmask tracking which buckets are non-empty (O(1) advance).
        # Buckets hold bare node ids, not (distance, node) pairs: every
        # entry in the bucket for distance cur was relaxed to exactly
        # cur, since all queued distances lie in [cur, cur + cmax] and
        # so none can wrap a full bucket cycle. That saves one tuple
        # allocation per relaxation and one unpack per pop.
        buckets = [[] for _ in range(nb)]
        buckets[0].append(s)
        mask = 1
        cur = 0
        done = False
        while mask:
            b = buckets[cur % nb]
            while b:
                u = b.pop()
                if dist[u] != cur:
                    continue
                lst = tg.pop(u, None)
                if lst is not None:
                    for qi in lst:
                        ans[qi] = cur
                    if not tg:
                        done = True
                        break
                for v, w in adj[u]:
                    nd = cur + w
                    if nd < dist[v]:
                        dist[v] = nd
                        bi = nd % nb
                        bb = buckets[bi]
                        if not bb:
                            mask |= 1 << bi
                        bb.append(v)
            if done:
                break
            mask &= ~(1 << (cur % nb))
            if not mask:
                break
            k = (cur + 1) % nb
            mm = ((mask >> k) | (mask << (nb - k))) & full_mask
            cur += 1 + ((mm & -mm).bit_length() - 1)

    _write(name[:-3], ans)


def _write(case_id, ans):
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + case_id + ".out", "wb") as fh:
        fh.write("\n".join(map(str, ans)).encode())
        fh.write(b"\n")


main()
