import os
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder, Food101, OxfordIIITPet

from .cub import download_and_prepare_cub

def get_dataloaders(name: str, root: str, input_size: int, batch_size: int):
    print(f"Loading {name} @ {input_size}x{input_size}...")
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_tf = transforms.Compose([
        transforms.Resize(int(input_size * 1.14)),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    os.makedirs(root, exist_ok=True)

    if name == "cub200":
        cub_root = download_and_prepare_cub(root)
        train_ds = ImageFolder(os.path.join(cub_root, "train"), transform=train_tf)
        test_ds = ImageFolder(os.path.join(cub_root, "test"), transform=test_tf)
        num_classes = 200

    elif name == "pets":
        train_ds = OxfordIIITPet(
            root=root,
            split="trainval",
            target_types="category",
            download=True,
            transform=train_tf,
        )
        test_ds = OxfordIIITPet(
            root=root,
            split="test",
            target_types="category",
            download=True,
            transform=test_tf,
        )
        num_classes = 37
        print(f"   -> Oxford Pets: train={len(train_ds)} test={len(test_ds)} classes={num_classes}")

    elif name in ("food", "food101", "food-101"):
        food_root = os.path.join(root, "food101")
        train_ds = Food101(root=food_root, split="train", download=True, transform=train_tf)
        test_ds = Food101(root=food_root, split="test", download=True, transform=test_tf)
        num_classes = 101
        print("   -> Food-101 classes:", num_classes, flush=True)

    else:
        raise ValueError(f"Unknown DATASET_NAME: {name}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size,
        shuffle=False, num_workers=4, pin_memory=True
    )

    return train_loader, test_loader, num_classes
