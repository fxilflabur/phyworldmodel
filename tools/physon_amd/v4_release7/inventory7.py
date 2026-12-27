"""Read every scored shard and model blob, independently of the exported tables."""
from build7 import A,B,C,D,KA,KB,KC,KD,SEALS,W,S,sha,read,save,Path


def main():
    inventory={}
    for w,s,stage,arm,family,h in zip((A,B,C,D),(KA,KB,KC,KD),("FT7","FT7B","FT7C","FT7D"),
                ("score7","checkB","scoreC","scoreD"),("observer","trial","transfer","final"),SEALS):
        root=w/"records"
        assert sha(root/"lock.json")==h
        q=read(root/"lock.json")
        for f,digest in q["programs"].items():
            assert sha(w/f)==digest
        panel=read(root/"panel.json")
        assert panel["lock"]==h and not read(root/"tables/summary.json")["violations"]
        todo={}
        for name,meta in panel["files"].items():
            todo["data/"+name]=meta["sha"]
        if stage in ("FT7","FT7C"):
            for name,digest in q["weights"].items():
                todo["models/"+name]=digest
        tasks=read(root/"score/queue.json")
        for j in range(len(tasks["jobs"])):
            r=read(root/f"score/{arm}_{j}.json")["result"]
            assert r["panel"]==sha(root/"panel.json")
            todo[f"stats/{family}_{j}.npz"]=r["score_hash"]
        total=0
        for relative,digest in todo.items():
            path=s/relative
            assert sha(path)==digest,relative
            total+=path.stat().st_size
        inventory[stage]=dict(sha=todo,bytes=total,files=len(todo),lock=h,panel=sha(root/"panel.json"),
                              summary=sha(root/"tables/summary.json"))
        print(stage,len(todo),total,flush=True)
    save(W/"records/inventory.json",dict(stages=inventory,files=sum(v["files"] for v in inventory.values()),
             bytes=sum(v["bytes"] for v in inventory.values()),program=sha(Path(__file__))))


if __name__=="__main__":
    main()
