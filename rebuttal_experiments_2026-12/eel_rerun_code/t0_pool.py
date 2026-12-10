"""Same-repository T0 distractors drawn exactly as evaluate.py --repo-pool draws them."""
import random

from data.entailment_dataset import _render_hunk
from data.tier_labeler import label_instance_inplace


class T0Pool:
    def __init__(self, instances, max_per_issue=50):
        self.max = max_per_issue
        self.pool = {}
        for inst in instances:
            iid = inst.get("instance_id", "")
            label_instance_inplace(inst)
            for hunk in inst.get("gold_hunks", []):
                text = _render_hunk(hunk)
                if text.strip():
                    self.pool.setdefault(iid.split("__")[0], []).append((iid, text))
        self.rng = random.Random(42)

    def draw(self, iid):
        pool = [t for (eid, t) in self.pool.get(iid.split("__")[0], []) if eid != iid]
        if len(pool) > self.max:
            pool = self.rng.sample(pool, self.max)
        return pool
