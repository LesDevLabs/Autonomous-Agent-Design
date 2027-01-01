# географія: міста і гори

CITIES = {
    "Kyiv": (50.4501, 30.5234), "Lviv": (49.8397, 24.0297), "Warsaw": (52.2297, 21.0122),
    "Berlin": (52.5200, 13.4050), "Paris": (48.8566, 2.3522), "London": (51.5074, -0.1278),
    "Tokyo": (35.6762, 139.6503),
}
# Пряма відстань між містами, км (mock-дані, як у прикладі з погодою в ТЗ)
DISTANCES = {
    ("Kyiv", "Warsaw"): 689, ("Kyiv", "Lviv"): 468, ("Kyiv", "Berlin"): 1204,
    ("Kyiv", "Paris"): 2023, ("Tokyo", "London"): 9559,
}
MOUNTAINS = {
    "Everest": 8849, "K2": 8611, "Kilimanjaro": 5895, "Elbrus": 5642,
    "Mont Blanc": 4806, "Hoverla": 2061,
}
