"""Short-horizon path prediction (the trained CANARY model).

Given the last 1 s of a road user's motion, predict the next 3 s. The model
learns from tracked video without hand labels: each track's future positions
are its own training targets.
"""
