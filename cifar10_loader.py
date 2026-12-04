import os
import pickle
import tarfile
import numpy as np


def ensure_cifar10_extracted(
    archive_path: str = "cifar-10-python.tar.gz",
    extract_dir: str = ".",
) -> str:
    batches_dir = os.path.join(extract_dir, "cifar-10-batches-py")
    if os.path.isdir(batches_dir):
        return batches_dir

    if not os.path.exists(archive_path):
        raise FileNotFoundError(
            f"Missing '{archive_path}' and '{batches_dir}'. "
            "Download cifar-10-python.tar.gz into this folder first."
        )

    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=extract_dir)

    return batches_dir


def load_cifar_batch(filepath: str):
    with open(filepath, "rb") as f:
        batch = pickle.load(f, encoding="bytes")

    raw_data = batch[b"data"]  # (10000, 3072) -> [R(1024), G(1024), B(1024)]
    labels = np.array(batch[b"labels"], dtype=np.int64)
    images = raw_data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # (10000, 32, 32, 3)
    return images, labels


def load_cifar10(archive_path: str = "cifar-10-python.tar.gz", extract_dir: str = "."):
    batches_dir = ensure_cifar10_extracted(archive_path, extract_dir)

    x_train_list, y_train_list = [], []
    for i in range(1, 6):
        imgs, lbls = load_cifar_batch(os.path.join(batches_dir, f"data_batch_{i}"))
        x_train_list.append(imgs)
        y_train_list.append(lbls)

    x_train = np.concatenate(x_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    x_test, y_test = load_cifar_batch(os.path.join(batches_dir, "test_batch"))
    return x_train, y_train, x_test, y_test


if __name__ == "__main__":
    x_tr, y_tr, x_te, y_te = load_cifar10()
    print("Loaded CIFAR-10:", x_tr.shape, y_tr.shape, x_te.shape, y_te.shape)
