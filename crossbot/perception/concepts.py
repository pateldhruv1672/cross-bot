"""Text concepts for SAM 3. From a task string via the shared VLM (crossbot.vlm, vLLM on the Spark) when available,
else from configured defaults. Authored scene priors are NOT used to choose or place concepts here."""
from __future__ import annotations

import json
import re
from typing import List, Optional

COFFEE_DEFAULT = ["coffee cup", "mug", "serving tray", "person", "door", "door handle", "card reader", "coffee machine",
                  "chair", "table"]

PROMPT = ("You choose short noun phrases for an open-vocabulary segmenter on a robot. Task: {task}\n"
          "Return JSON {{\"concepts\": [...]}} with at most {k} concrete, visible object categories (1-3 words, no "
          "actions, no positions) the robot must perceive to do the task.")


def clean(c: str) -> Optional[str]:
    c = re.sub(r"[^a-z0-9 \-]", "", c.lower()).strip()
    return c if 0 < len(c) <= 40 and len(c.split()) <= 4 else None


def concepts_from_task(task: str, vlm=None, k: int = 10, default: Optional[List[str]] = None) -> dict:
    """Returns {"concepts": [...], "source": "vlm" | "default", "error": ...}."""
    default = list(default or COFFEE_DEFAULT)
    if vlm is None:
        return {"concepts": default[:k], "source": "default", "error": None}
    try:
        d = vlm.json(PROMPT.format(task=task, k=k), kind="perception_concepts")
        cs = [clean(str(c)) for c in (d.get("concepts") or [])]
        cs = [c for c in dict.fromkeys(cs) if c][:k]
        if cs:
            return {"concepts": cs, "source": "vlm", "error": None}
        return {"concepts": default[:k], "source": "default", "error": "vlm returned no usable concepts"}
    except Exception as e:  # network / parse: fall back, but say so
        return {"concepts": default[:k], "source": "default", "error": f"{type(e).__name__}: {e}"}
