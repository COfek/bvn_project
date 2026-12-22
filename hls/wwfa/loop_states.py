"""Number of FSM states inside the main loop of a Bambu design (largest strongly connected set of states in fsm-mini.dot)."""
import re, sys
edges = re.findall(r"(S_\d+) -> (S_\d+)", open(sys.argv[1]).read())
g = {}
for a, b in edges:
    g.setdefault(a, set()).add(b)
    g.setdefault(b, set())
def reach(s):
    seen, st = {s}, [s]
    while st:
        for y in g[st.pop()]:
            if y not in seen:
                seen.add(y); st.append(y)
    return seen
R = {s: reach(s) for s in g}
best = max((len({t for t in R[s] if s in R[t]}) if any(s in R[y] for y in g[s]) else 0) for s in g)
print(best)
