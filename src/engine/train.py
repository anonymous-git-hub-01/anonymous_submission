import torch
import torch.nn.functional as F
from ..analysis.metrics import evaluate_accuracy

def train_engine(model, train_loader, test_loader, optimizer, scheduler, device, epochs, name="Model"):
    history = {"train_loss": [], "test_acc": [], "mean_mask": []}
    print(f"--- Starting Training: {name} ---")

    for ep in range(epochs):
        model.train()
        t_loss = 0.0
        mask_sum = 0.0
        batches = 0
        saw_aux = False

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            logits, aux = model(imgs)
            loss = F.cross_entropy(logits, labels)

            if aux is not None:
                saw_aux = True
                reg = (aux["keep_mask"] * aux["energy"]).mean()
                loss = loss + reg
                mask_sum += aux["keep_prob"].mean().item()

            loss.backward()
            optimizer.step()

            t_loss += loss.item()
            batches += 1

        scheduler.step()

        avg_loss = t_loss / max(1, batches)
        avg_mask = (mask_sum / max(1, batches)) if saw_aux else 0.0
        test_acc = evaluate_accuracy(model, test_loader, device)

        history["train_loss"].append(avg_loss)
        history["test_acc"].append(test_acc)
        history["mean_mask"].append(avg_mask)

        print(f"[{name}] Ep {ep+1:02d} | Loss: {avg_loss:.4f} | Test Acc: {test_acc:.2f}% | Mean Mask: {avg_mask:.2f}")

    return history
