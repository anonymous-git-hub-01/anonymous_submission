import os
import tarfile
import shutil
from torchvision.datasets.utils import download_url

def download_and_prepare_cub(root: str) -> str:
    dataset_name = "CUB_200_2011"
    cub_root = os.path.join(root, dataset_name)
    tgz_path = os.path.join(root, f"{dataset_name}.tgz")

    if os.path.exists(os.path.join(cub_root, "train")):
        return cub_root

    url = "https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz"
    if not os.path.exists(tgz_path) and not os.path.exists(cub_root):
        print("Downloading CUB-200-2011...")
        try:
            download_url(url, root, filename=f"{dataset_name}.tgz")
        except Exception:
            # In some environments download_url can fail due to SSL / network limits
            pass

    if not os.path.exists(os.path.join(cub_root, "images")):
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=root)

    nested = os.path.join(root, "CUB_200_2011", "CUB_200_2011")
    if os.path.exists(nested):
        for item in os.listdir(nested):
            shutil.move(os.path.join(nested, item), cub_root)
        os.rmdir(nested)

    images_txt = os.path.join(cub_root, "images.txt")
    split_txt = os.path.join(cub_root, "train_test_split.txt")
    if not os.path.exists(images_txt):
        return cub_root

    id2path = {}
    with open(images_txt, "r") as f:
        for line in f:
            parts = line.strip().split()
            id2path[parts[0]] = parts[1]

    id2train = {}
    with open(split_txt, "r") as f:
        for line in f:
            parts = line.strip().split()
            id2train[parts[0]] = int(parts[1])

    os.makedirs(os.path.join(cub_root, "train"), exist_ok=True)
    os.makedirs(os.path.join(cub_root, "test"), exist_ok=True)
    src_dir = os.path.join(cub_root, "images")

    for idx, rel_path in id2path.items():
        split = "train" if id2train.get(idx, 0) == 1 else "test"
        src = os.path.join(src_dir, rel_path)
        dst = os.path.join(cub_root, split, rel_path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(src):
            shutil.move(src, dst)

    return cub_root
