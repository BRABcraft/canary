"""CANARY Tier 3: portable intersection near-miss analysis.

Pipeline: video -> detect -> track -> map to ground -> trajectories -> measures,
conflicts (PET/TTC), risk summary, and a learned short-horizon path predictor.
"""

__version__ = "0.1.0"

# Road-user types CANARY reports. A fine-tuned detector should use these names.
ROAD_USER_CLASSES = ["pedestrian", "cyclist", "scooter", "motorcycle", "car", "truck", "bus"]
VEHICLE_CLASSES = {"motorcycle", "car", "truck", "bus"}
VRU_CLASSES = {"pedestrian", "cyclist", "scooter"}
