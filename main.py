"""Exact minimum vertex cover sizes for a batch of undirected graphs.

Reads the single batch file in /input and writes one answer per graph to
the matching file in /output.  Vertices are held as bits in Python ints
(at most 40 per graph), and each graph is routed to whichever exact
kernel fits its shape best:

* bipartite graphs -- Koenig's theorem: the answer is the size of a
  maximum matching, found with augmenting paths;
* sparse or leafy graphs -- branch-and-reduce on a maximum independent
  set (take every vertex of degree <= 1, otherwise branch on a vertex
  of maximum degree), answer = n - alpha;
* everything else -- a Tomita-style maximum-clique search on the
  complement graph with greedy colouring bounds (bit-parallel colour
  classes), seeded by a few greedy cliques, answer = n - omega.

All three kernels are exact; the routing only changes the CPU time.
"""

import os


def _alpha_branch(adj, mask):
    """Size of a maximum independent set inside `mask` (branch-reduce)."""

    def rec(mask):
        taken = 0
        while mask:
            scan = mask
            branch = -1
            branch_deg = -1
            leaf = -1
            while scan:
                bit = scan & -scan
                v = bit.bit_length() - 1
                scan ^= bit
                deg = (adj[v] & mask).bit_count()
                if deg <= 1:
                    leaf = v
                    break
                if deg > branch_deg:
                    branch_deg = deg
                    branch = v
            if leaf >= 0:
                # A vertex of degree <= 1 is in some maximum independent
                # set together with neither of its neighbours.
                taken += 1
                mask &= ~((1 << leaf) | adj[leaf])
                continue
            v = branch
            with_v = 1 + rec(mask & ~((1 << v) | adj[v]))
            without_v = rec(mask & ~(1 << v))
            return taken + (with_v if with_v > without_v else without_v)
        return taken

    return rec(mask)


def _alpha_clique(adj, n):
    """Size of a maximum independent set, as a max clique of the complement."""
    full = (1 << n) - 1
    comp = [full & ~adj[v] & ~(1 << v) for v in range(n)]
    best = [0]

    # Seed the bound with a few greedy cliques from spread-out starts.
    for start in range(4):
        cand = full
        size = 0
        if start:
            v = (start * 7) % n
            size = 1
            cand = comp[v]
        while cand:
            bit = cand & -cand
            size += 1
            cand &= comp[bit.bit_length() - 1]
        if size > best[0]:
            best[0] = size

    def expand(cand, depth):
        # Greedy colouring of the complement candidates into classes;
        # class i (0-based) bounds any clique here by depth + i + 1.
        classes = []
        rest = cand
        while rest:
            cls = 0
            avail = rest
            while avail:
                bit = avail & -avail
                cls |= bit
                rest &= ~bit
                avail &= ~bit
                avail &= ~comp[bit.bit_length() - 1]
            classes.append(cls)
        for ci in range(len(classes) - 1, -1, -1):
            if depth + ci + 1 <= best[0]:
                return
            cls = classes[ci]
            while cls:
                bit = cls & -cls
                cls ^= bit
                if depth + ci + 1 <= best[0]:
                    return
                deeper = cand & comp[bit.bit_length() - 1]
                if deeper:
                    expand(deeper, depth + 1)
                elif depth + 1 > best[0]:
                    best[0] = depth + 1
                cand &= ~bit

    expand(full, 0)
    return best[0]


def _bipartite_cover(adj, n):
    """Maximum matching size if the graph is bipartite, else None."""
    colour = [0, 0]
    seen = 0
    full = (1 << n) - 1
    rest = full
    while rest:
        frontier = rest & -rest
        side = 0
        while frontier:
            if frontier & colour[side]:
                return None
            colour[side] |= frontier
            seen |= frontier
            neighbours = 0
            scan = frontier
            while scan:
                bit = scan & -scan
                v = bit.bit_length() - 1
                scan ^= bit
                if adj[v] & frontier:
                    return None  # edge inside one frontier: odd cycle
                neighbours |= adj[v]
            frontier = neighbours & full & ~seen
            side ^= 1
        rest = full & ~seen

    match_right = {}

    def augment(u, visited):
        neighbours = adj[u]
        while neighbours:
            bit = neighbours & -neighbours
            w = bit.bit_length() - 1
            neighbours ^= bit
            if w in visited:
                continue
            visited.add(w)
            if w not in match_right or augment(match_right[w], visited):
                match_right[w] = u
                return True
        return False

    matching = 0
    left = colour[0]
    while left:
        bit = left & -left
        left ^= bit
        if augment(bit.bit_length() - 1, set()):
            matching += 1
    return matching


def solve_one(n, adj):
    """Exact minimum vertex cover size of one graph given as bitmask rows."""
    if n == 0:
        return 0
    deg_sum = 0
    leaves = 0
    for row in adj:
        deg = row.bit_count()
        deg_sum += deg
        if deg <= 1:
            leaves += 1
    edges = deg_sum // 2
    if edges == 0:
        return 0
    if edges <= 6 * n:
        cover = _bipartite_cover(adj, n)
        if cover is not None:
            return cover
    if edges < 2 * n or (leaves and edges < 3.5 * n):
        return n - _alpha_branch(adj, (1 << n) - 1)
    return n - _alpha_clique(adj, n)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    answers = []
    pos = 1
    for _ in range(numbers[0]):
        n = numbers[pos]
        m = numbers[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = numbers[pos]
            v = numbers[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(solve_one(n, adj)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    os.makedirs("/output", exist_ok=True)
    path = "/output/" + out_name
    with open(path, "w") as handle:
        handle.write("\n".join(answers) + "\n")
    os.chmod(path, 0o644)


if __name__ == "__main__":
    main()
