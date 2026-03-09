from __future__ import annotations

from pathlib import Path
import pandas as pd

from data_source import load_generator


synthesizer = load_generator("saved_generators/gcw/bike_gcw.pkl")
df = synthesizer.sample(10)

print(df)
