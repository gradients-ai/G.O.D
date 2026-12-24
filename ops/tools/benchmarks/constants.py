"""Every tunable of the benchmark gates, in one place. Scores are per-item values in [0, 1]; margins are in score units."""

# D6 default, waits on WanderingWeights
TB2_RUNS_PER_TASK = 5
# D6 default, waits on WanderingWeights
TB2_MARGIN = 0.03  # 3 points
# D6 default, waits on WanderingWeights
MATHS_PROBLEMS = 60
# D6 default, waits on WanderingWeights
MATHS_SAMPLES_PER_PROBLEM = 16
# D6 default, waits on WanderingWeights
MATHS_MARGIN = 0.02  # 2 points
# D6 default, waits on WanderingWeights
LCB_PROBLEMS = 100
# D6 default, waits on WanderingWeights
LCB_MARGIN = 0.02
# D6 default, waits on WanderingWeights
IFEVAL_PROMPTS = 300
# D6 default, waits on WanderingWeights
IFEVAL_MARGIN = 0.02
# D6 default, waits on WanderingWeights
TB2_TASKS = 30  # tasks drawn from the pool for one final

# The gate: paired lower bound of (challenger - boss) must be > -margin. The bootstrap itself (99%, seeded) is
# validator.side_tournament.advance.accuracy_gap_lower_bound.

# Item pools. Dataset ids are constants; nothing downloads at import time. None are verified from this box (no network).
TB2_DATASET = "laude-institute/terminal-bench-2"  # tasks live in a git repo; the loader expects a list of task ids
LCB_DATASET = "livecodebench/code_generation_lite"
LCB_RELEASE = "release_latest"  # D6 default: newest release window
LCB_MIN_CONTEST_DATE = "2025-02-01"  # D6 default: only problems released after this date (contamination window)
MATHS_DATASET = "MathArena/aime_2025"  # AIME-style, fields: problem, answer
IFEVAL_DATASET = "google/IFEval"  # D6 default; allenai/IFBench_test is preferred but needs its own checker library

# Generation.
MATHS_TEMPERATURE = 0.6
MATHS_MAX_TOKENS = 16_384
LCB_MAX_TOKENS = 8_192
IFEVAL_MAX_TOKENS = 2_048
LCB_TEST_TIMEOUT_S = 6.0
LCB_MEMORY_BYTES = 1 << 30
TB2_CONCURRENCY = 4
GENERATION_CONCURRENCY = 16
