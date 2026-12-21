"""Stream a second set of public cubes, discarding each pair after scoring."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import requests
import tifffile

from bench import BASE, HERE, choose, predict, score


def fetch(pair):
    key, digest = pair
    for i in range(4):
        try:
            r = requests.get(BASE + key, timeout=110)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != digest:
                raise ValueError(key)
            return tifffile.imread(BytesIO(r.content), maxworkers=1)
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(2**i)


def run(out):
    pins = json.loads((HERE / "more.json").read_text())
    first = json.loads((HERE / "cubes.json").read_text())
    seen = {t["images"] for t in first.values()}
    results = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        for name in sorted(pins):
            if pins[name]["images"] in seen:
                raise ValueError("duplicate image")
            seen.add(pins[name]["images"])
            image, lbl = pool.map(
                fetch, [(k + "/" + name, pins[name][k]) for k in ("images", "labels")]
            )
            if image.shape != (320, 320, 320) or lbl.shape != image.shape:
                result = None
            else:
                seed = choose(lbl)
                result = (
                    None if seed is None else score(lbl, seed, predict(image, seed))
                )
            results[name] = result
            print(name, result, flush=True)
            out.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    run(Path("private/second.json"))
