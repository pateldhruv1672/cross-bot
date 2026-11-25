
import json, hashlib
R="/home/digital-twin-admin/Dhruv/data/crossbot-serve100-rgb-train"; O="/home/digital-twin-admin/Dhruv/train/cmp_v1/smolvla_lora60"
sp=json.load(open(O+"/split_train60.json")); used=set(sp["runs"])
eps=[json.loads(l) for l in open(R+"/meta/crossbot_episodes.jsonl")]
runs={}
for e in eps: runs.setdefault(e["index"],{})[e["skill"]["name"]]=e["episode_index"]
rest=sorted((i for i,v in runs.items() if len(v)==4 and i not in used), key=lambda i: hashlib.sha1(f"crossbot-val60:{i}".encode()).hexdigest())
vr=sorted(rest[:4]); ve=sorted(e for i in vr for e in runs[i].values())
json.dump({"doc":"Held-out runs for validation LOSS only (not in split_train60); 4 runs x 4 skills; sha1(crossbot-val60:<index>)","val_runs":vr,"val_episodes":ve},open("/home/digital-twin-admin/Dhruv/train/cmp_v1/pi05_lora60/val_heldout.json","w"),indent=1)
json.dump({"val_episodes":ve[:2]},open("/home/digital-twin-admin/Dhruv/train/cmp_v1/pi05_lora60/val_smoke.json","w"))
print(vr, ve, len(rest))
