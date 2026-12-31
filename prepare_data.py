"""Load the UCI Forest CoverType dataset, normalize numeric features, save as .npy."""
import numpy as np

COLS = 54  # 10 numeric + 4 wilderness binary + 40 soil-type binary

def main():
    data = np.loadtxt("covtype.data", delimiter=",", dtype=np.float32)
    X = data[:, :COLS]
    y = data[:, COLS].astype(np.int32)

    # z-normalize only the first 10 continuous columns (rest are already 0/1 binary indicators)
    Xn = X.copy()
    mu = Xn[:, :10].mean(axis=0)
    sigma = Xn[:, :10].std(axis=0) + 1e-9
    Xn[:, :10] = (Xn[:, :10] - mu) / sigma

    np.save("covtype_X.npy", Xn)
    np.save("covtype_y.npy", y)
    print("Saved", Xn.shape, "labels", y.shape, "classes", np.unique(y))

if __name__ == "__main__":
    main()
