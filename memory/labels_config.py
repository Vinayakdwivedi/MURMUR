HAZARD_IDS = {
    "water": [6, 31],
    "mud": [33],
    "rubble": [34],
    "obstacle": [5, 8, 9, 12, 15, 17, 18, 27]
}

SAFE_IDS = {
    "dirt": [1],
    "grass": [3],
    "veg": [4, 19],
    "sky": [7],
    "road": [10, 23]
}

GROUP_IDS = {**HAZARD_IDS, **SAFE_IDS}