"""Runs the Step 7 notebook's code on small fake WSTS/NDWS data."""
import json, os, sys, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")

nbPath, work = sys.argv[1], sys.argv[2]
shutil.rmtree(work, ignore_errors=True)
inputRoot = f"{work}/input"
os.makedirs(f"{inputRoot}/step3/clean")
channels = ["elevation", "vs", "tmmn", "tmmx", "sph", "pr", "pdsi", "NDVI", "population", "erc",
            "windSin", "windCos", "fireToday", "noDataToday"]
stats = {"elevation": [0, 3533, 938, 847], "vs": [0, 9.4, 3.6, 1.27], "tmmn": [0, 300, 281.8, 18.1],
         "tmmx": [0, 317, 297.6, 19.1], "sph": [0, 0.0194, 0.00638, 0.00364], "pr": [-0.1, 24.1, 0.33, 1.6],
         "pdsi": [-6, 6.4, -0.79, 2.41], "NDVI": [-3783, 9258, 5318, 2188], "population": [0, 100, 10, 20],
         "erc": [0, 110, 60, 20]}
json.dump({"channels": channels,
           "stats": {k: dict(zip(["low", "high", "mean", "std"], v)) for k, v in stats.items()}},
          open(f"{inputRoot}/step3/clean/stats.json", "w"))
bandNames = ["M11", "I2", "I1", "NDVI", "EVI2", "precip", "windSpeed", "windDir", "tempMin", "tempMax",
             "erc", "humidity", "slope", "aspect", "elevation", "pdsi", "landCover", "precipForecastSum",
             "windSpeedForecast", "windDirForecast", "tempForecast", "humidityForecast", "activeFire"]
rng = np.random.default_rng(0)
typical = {"NDVI": 3000, "precip": 0.5, "windSpeed": 3, "windDir": 237, "tempMin": 283, "tempMax": 299,
           "erc": 74, "humidity": 0.006, "elevation": 1600, "pdsi": -2}
# 2018: one big fire (300x250 px at 375 m), one tiny fire (60x40 px = smaller than a tile); 2019: one fire with a date gap
fakeFires = {(2018, "fire_1"): (8, 300, 250, None), (2018, "fire_2"): (5, 60, 40, None),
             (2019, "fire_3"): (6, 200, 210, 3)}
for (year, fireId), (days, H, W, gapAt) in fakeFires.items():
    folder = f"{inputRoot}/wsts-{year}/wsts/{year}"
    os.makedirs(folder, exist_ok=True)
    stack = np.full((days, 23, H, W), np.nan, np.float32)
    for name, value in typical.items():
        stack[:, bandNames.index(name)] = value * (1 + 0.1 * rng.standard_normal((days, H, W)))
    stack[:, bandNames.index("windDir")] = 90.0           # wind from the east everywhere
    stack[0, bandNames.index("NDVI"), :10, :10] = np.nan   # some missing values
    fire = np.zeros((days, H, W), np.float32)
    for d in range(days):                                  # growing blob near the image middle
        r, c, s = H // 2, W // 2, 3 + 2 * d
        fire[d, r - s:r + s, c - s:c + s] = 1
    stack[:, bandNames.index("activeFire")] = fire
    np.save(f"{folder}/{fireId}.npy", stack.astype(np.float16))
    import datetime
    dates = []
    day = datetime.date(year, 7, 1)
    for d in range(days):
        if gapAt is not None and d == gapAt:
            day += datetime.timedelta(days=2)
        dates.append(day.isoformat())
        day += datetime.timedelta(days=1)
    datesFile = f"{folder}/dates.json"
    old = json.load(open(datesFile)) if os.path.exists(datesFile) else {}
    old[fireId] = dates
    json.dump(old, open(datesFile, "w"))
    json.dump(bandNames, open(f"{folder}/bands.json", "w"))

nb = json.load(open(nbPath, encoding="utf-8"))
scope = {"display": print}
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    code = "".join(cell["source"])
    code = code.replace('inputRoot = "/kaggle/input"', f'inputRoot = r"{inputRoot}"')
    code = code.replace('outDir = "/kaggle/working/wsts1km"', f'outDir = r"{work}/out"')
    code = code.replace("years = [2018, 2019, 2020, 2021]", "years = [2018, 2019]")
    code = code.replace("tileSets[(2020, \"random\")]", "tileSets[(2018, \"random\")]")
    code = code.replace("size=5, replace=False", "size=3, replace=False")
    exec(code, scope)

# Extra checks on the results
s = scope
x = np.load(f"{work}/out/2018/fire_1.npz")["x"]
print("\n--- extra checks ---")
print("fire_1 1 km shape:", x.shape, "(expect (8, 14, 112, 94))")
print("windSin mean (wind from east -> sin=1):", float(x[:, s['windSinIdx']].mean()))
print("windCos mean (expect 0):", round(float(x[:, s['windCosIdx']].mean()), 4))
print("population all zero:", float(np.abs(x[:, channels.index('population')]).max()) == 0)
print("NaN anywhere:", bool(np.isnan(x.astype(np.float32)).any()))
ty = np.load(f"{work}/out/2018/tiles-random-y.npy")
print("2018 random tiles:", ty.shape, "values:", np.unique(ty))
print("fire_2 tile has padding (-1):", bool((ty == -1).any()))
print("2019 pairs (gap at day 3 -> 4 consecutive pairs):", s["pairTable"].loc[2019, "pairs"])
