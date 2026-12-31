"""BIM-Edit Final score: mean of three component similarities."""
import json
def score(prediction, item, root):
    try:
        obj=json.loads(prediction)
        vals=obj.get("final_score") if isinstance(obj,dict) else obj
        vals=[float(x) for x in vals]
        if len(vals)!=3: return 0.0
    except Exception:
        return 0.0
    gold=[float(x) for x in item["gold"]]
    sims=[max(0.0,1.0-abs(a-b)) for a,b in zip(vals,gold)]
    return max(0.0,min(1.0,sum(sims)/3.0))
