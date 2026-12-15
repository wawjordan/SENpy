import h5py
from pathlib import Path

def read_hdf5_dict(filename):
  with h5py.File(Path(filename).resolve(), 'r') as f:
    dic = h5_to_dict(f)
  return dic

def h5_to_dict(h5_object):
  """
  Recursively converts an h5py File or Group into a Python dictionary.
  """
  dic = {}
  for key, item in reversed(h5_object.items()):
    if isinstance(item, h5py.Dataset):
      # Load dataset as a NumPy array
      dic[key] = item[:]  # or item[:]
    elif isinstance(item, h5py.Group):
      # Recursively read the subgroup
      dic[key] = h5_to_dict(item)
  return dic