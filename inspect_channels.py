from eegdash import EEGDashDataset

ds = EEGDashDataset(dataset="nm000243", cache_dir="./data/raw/cache")
raw = ds.datasets[0].raw
print("n channels:", len(raw.ch_names))
print(raw.ch_names)
print("types:", raw.get_channel_types(unique=True, only_data_chs=False))
