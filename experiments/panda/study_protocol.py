"""Fixed single-demonstration protocol, shared by planning, workers and report checks."""

EVAL = {"approach": 46, "closure": 68, "lift": 90}
TRAIN = {"approach": [40, 54], "closure": [66, 69], "lift": [84, 98]}


FAMILIES = {"transport": ["lift", "constrained"], "direct": ["direct"], "shooting": ["shooting"]}
# First entry selects the training target, remaining entries restrict membership.
POOLS = {
    "lift": ("lift",),
    "constrained": ("constrained",),
    "direct": ("direct",),
    "shooting": ("shooting",),
    "copy": ("constrained",),
    "duplicate": ("constrained",),
    "shared_lift": ("lift", "direct"),
    "shared_direct": ("direct", "lift"),
    "paired_constrained": ("constrained", "shooting"),
    "paired_shooting": ("shooting", "constrained"),
}


POLICIES = ["frozen", "continued", *POOLS]
