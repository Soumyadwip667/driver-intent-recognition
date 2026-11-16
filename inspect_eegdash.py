import collections
from eegdash import EEGDashDataset

ds = EEGDashDataset(dataset="nm000243", cache_dir="./data/raw/cache")
print("recordings:", len(ds))

raw = ds.datasets[0].raw
print(raw.info)
print("channels:", raw.ch_names)
print("sfreq:", raw.info["sfreq"])
print(collections.Counter(raw.annotations.description))
