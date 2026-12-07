"""Remote side of the example: out/<name>.sha for every todo item, progress.json as it goes."""
import hashlib, json, os

with open("todo.json") as f:
    todo = json.load(f)
p = {"phase": "hashing", "done": 0, "total": len(todo)}
def save():                                                 # atomically: the runner may read it at any moment
    with open("progress.json.tmp", "w") as f: json.dump(p, f)
    os.replace("progress.json.tmp", "progress.json")
os.makedirs("out", exist_ok=True); save()
for out in todo:
    dst = os.path.join("out", out)
    if not os.path.exists(dst):                            # resume: skip what is already there
        with open(os.path.join("in", out[:-4]), "rb") as f: digest = hashlib.sha256(f.read()).hexdigest()
        with open(dst + ".tmp", "w") as f: f.write(digest + "\n")
        os.replace(dst + ".tmp", dst)                      # temp name, then rename: a file that exists is complete
    p["done"] += 1; save()
p["phase"] = "finished"; save()
