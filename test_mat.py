import scipy.io
import sys

filepath = r"C:\Users\aryan\Downloads\DREAMER.mat"
try:
    print("Trying to load with scipy.io.loadmat...")
    mat = scipy.io.loadmat(filepath)
    print("Success with scipy!")
    print(list(mat.keys()))
except Exception as e:
    print(f"Scipy failed: {e}")
    try:
        import h5py
        print("Trying to load with h5py...")
        f = h5py.File(filepath, 'r')
        print("Success with h5py!")
        print(list(f.keys()))
    except Exception as e2:
        print(f"h5py failed: {e2}")
