import numpy as np
from eegdash import EEGDashDataset

ds = EEGDashDataset(dataset="nm000243", cache_dir="./data/raw/cache")
print("recordings:", len(ds.datasets))
d = ds.datasets[0]
print("description:", getattr(d, "description", None))
raw = d.raw
ann = raw.annotations
print("channel types:", set(raw.get_channel_types()))
print("duration (min): %.1f" % (raw.times[-1] / 60))
print("n annotations:", len(ann))
for i in range(12):
    print(round(float(ann.onset[i]), 3), round(float(ann.duration[i]), 3), ann.description[i])
gaps = np.diff(np.array(ann.onset))
print("gap between events (s): min %.2f, median %.2f, max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
