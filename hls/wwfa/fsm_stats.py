"""Print, per FSM state of a Bambu run (--print-dot), how many operations it holds and which arrays it writes."""
import re, sys
t = open(sys.argv[1]).read()
for line in t.split("\n"):
    m = re.match(r"(S_\d+) \[label=< S_\d+ \| \{(.*)\}", line)
    if not m:
        continue
    body = m.group(2).replace("&lt;", "<").replace("&gt;", ">")
    ops = [o for o in body.split('<br align="left"/>') if o.strip()]
    writes = re.findall(r"\b(out\d+)\b", body)
    stores = [o for o in ops if re.search(r"\*\(.*\) =|STORE|store", o)]
    print(m.group(1), "ops", len(ops), "stores", len(stores), "arrays", sorted(set(writes))[:6], "|", re.sub(r"\s+", " ", ops[0])[:70] if ops else "")
