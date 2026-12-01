import os
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

import argparse

from mul_model import CosineProtoNet
from mini_imagenet import MiniImageNetDataset
from torchvision import transforms


def inter_intra_margin_loss(logits, labels, margin=0.2):
    """
    Encourage larger inter-class gap and tighter intra-class score:
      loss = relu(margin - (s_pos - s_neg_max))
    s_pos: logit of true class
    s_neg_max: largest logit among negative classes
    """
    pos = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    neg = logits.clone()
    neg.scatter_(1, labels.unsqueeze(1), float("-inf"))
    neg_max = neg.max(dim=1).values
    return F.relu(margin - (pos - neg_max)).mean()


# =========================================================
# 构建 class index
# =========================================================
def build_class_index(dataset):
    class_idx = {}
    for i, (_, label) in enumerate(dataset.samples):
        class_idx.setdefault(label, []).append(i)
    return class_idx


# =========================================================
# episodic sampling
# =========================================================
def sample_episode(dataset, n_way=5, k_shot=5, q_query=15):

    if not hasattr(dataset, "_class_index"):
        dataset._class_index = build_class_index(dataset)

    class_index = dataset._class_index
    classes = random.sample(list(class_index.keys()), n_way)

    support_images, query_images, labels = [], [], []

    for i, cls in enumerate(classes):
        indices = class_index[cls]
        total = k_shot + q_query

        chosen = random.sample(indices, total) if len(indices) >= total else \
                 random.choices(indices, k=total)

        support_ids = chosen[:k_shot]
        query_ids = chosen[k_shot:]

        for sid in support_ids:
            img, _ = dataset[sid]
            support_images.append(img)

        for qid in query_ids:
            img, _ = dataset[qid]
            query_images.append(img)

        labels += [i] * q_query

    return torch.stack(support_images), torch.stack(query_images), torch.tensor(labels)


# =========================================================
# 验证
# =========================================================
def evaluate(model, dataset, device, n_way=5, k_shot=5, q_query=15, episodes=200):

    model.eval()
    acc_list, auc_list = [], []

    with torch.no_grad():
        for _ in range(episodes):
            support, query, labels = sample_episode(dataset, n_way, k_shot, q_query)
            support, query, labels = support.to(device), query.to(device), labels.to(device)

            logits = model(support, query, n_way, k_shot)
            probs = F.softmax(logits, dim=1)

            pred = probs.argmax(dim=1)
            acc = (pred == labels).float().mean().item()
            acc_list.append(acc)

            # AUC
            labels_onehot = F.one_hot(labels, num_classes=n_way).cpu().numpy()
            try:
                auc = roc_auc_score(labels_onehot, probs.cpu().numpy(), multi_class='ovr')
                auc_list.append(auc)
            except:
                auc_list.append(np.nan)

    return float(np.mean(acc_list)), float(np.nanmean(auc_list))


# =========================================================
# 主训练
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="resnet18",
                        choices=["resnet18", "resnet34", "resnet50"],
                        help="backbone for ablation study")
    parser.add_argument("--n-way", type=int, default=5)
    parser.add_argument("--k-shot", type=int, default=5)
    parser.add_argument("--q-query", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()

    backbone = args.backbone
    print("Backbone:", backbone)

    # ========= seed =========
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # ========= 参数 =========
    n_way = args.n_way
    k_shot = args.k_shot
    q_query = args.q_query
    epochs = args.epochs
    episodes_per_epoch = 100
    early_stop_patience = 30
    # support_up 与 support 同类顺序一致，用交叉熵约束其 logits；权重可调
    support_up_loss_weight = 1.0
    # 类间拉开/类内收紧的间隔损失
    margin_loss_weight = 1
    margin_value = 0.1

    # ========= transform =========
    transform = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(224),
            # transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ]),
        "val": transforms.Compose([
            # transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
    }

    # ========= dataset =========
    train_dataset = MiniImageNetDataset("archive/mini-imagenet-cache-train.pkl",
                                        transform=transform["train"])
    val_dataset = MiniImageNetDataset("archive/mini-imagenet-cache-val.pkl",
                                      transform=transform["val"])

    # ========= model =========
    net = CosineProtoNet(backbone=backbone, pretrained=True,
                         tau_init=10.0, learnable_tau=True).to(device)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, net.parameters()), lr=1e-4, weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ========= log =========
    save_dir = f"weights/{backbone}"
    os.makedirs(save_dir, exist_ok=True)

    log = {
        "epoch": [],
        "loss": [],
        "loss_q": [],
        "loss_sup": [],
        "loss_margin": [],
        "train_acc": [],
        "val_acc": [],
        "val_auc": [],
        "tau": []
    }
    best_val_acc = -1.0
    best_epoch = -1
    no_improve_epochs = 0

    # =========================================================
    # training
    # =========================================================
    for epoch in range(1, epochs+1):

        net.train()
        avg_loss, avg_loss_q, avg_loss_sup, avg_loss_margin, avg_acc = 0, 0, 0, 0, 0

        print(f"\nEpoch {epoch}/{epochs}")

        for _ in tqdm(range(episodes_per_epoch)):

            support, query, labels = sample_episode(
                train_dataset, n_way, k_shot, q_query
            )

            support, query, labels = \
                support.to(device), query.to(device), labels.to(device)

            support_labels = torch.arange(n_way, device=device, dtype=torch.long).repeat_interleave(k_shot)

            logits_q, logits_sup = net(
                support, query, n_way, k_shot, return_support_up_logits=True
            )

            loss_q = F.cross_entropy(logits_q, labels)
            loss_sup = F.cross_entropy(logits_sup, support_labels)
            loss_margin = inter_intra_margin_loss(logits_q, labels, margin=margin_value)
            loss = loss_q + support_up_loss_weight * loss_sup + margin_loss_weight * loss_margin
            # loss = loss_q + support_up_loss_weight * loss_sup
            # loss = loss_q

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            acc = (logits_q.argmax(dim=1) == labels).float().mean().item()

            avg_loss += loss.item()
            avg_loss_q += loss_q.item()
            avg_loss_sup += loss_sup.item()
            avg_loss_margin += loss_margin.item()
            avg_acc += acc

        avg_loss /= episodes_per_epoch
        avg_loss_q /= episodes_per_epoch
        avg_loss_sup /= episodes_per_epoch
        avg_loss_margin /= episodes_per_epoch
        avg_acc /= episodes_per_epoch

        scheduler.step()

        # ========= validation =========
        val_acc, val_auc = evaluate(
            net, val_dataset, device,
            n_way, k_shot, q_query, episodes=200
        )

        tau_value = float(torch.clamp(net.tau, min=1e-3, max=100.0).detach().cpu().item())
        print(f"[Epoch {epoch}] Loss={avg_loss:.4f} "
              f"(q={avg_loss_q:.4f}, sup={avg_loss_sup:.4f}, m={avg_loss_margin:.4f}) "
              f"TrainAcc={avg_acc:.4f} "
              f"ValAcc={val_acc:.4f} "
              f"ValAUC={val_auc:.4f} "
              f"Tau={tau_value:.4f}")

        # ========= log =========
        log["epoch"].append(epoch)
        log["loss"].append(avg_loss)
        log["loss_q"].append(avg_loss_q)
        log["loss_sup"].append(avg_loss_sup)
        log["loss_margin"].append(avg_loss_margin)
        log["train_acc"].append(avg_acc)
        log["val_acc"].append(val_acc)
        log["val_auc"].append(val_auc)
        log["tau"].append(tau_value)

        # ========= save best by val_acc =========
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save(net.state_dict(), f"{save_dir}/model_best_000.pth")
        else:
            no_improve_epochs += 1

        # ========= save =========
        if epoch % 10 == 0 or epoch == epochs:
            torch.save(net.state_dict(), f"{save_dir}/model_epoch{epoch}.pth")
            json.dump(log, open(f"{save_dir}/log.json", "w"), indent=2)

        # ========= early stopping =========
        if no_improve_epochs >= early_stop_patience:
            print(f"Early stopping at epoch {epoch}. "
                  f"Best ValAcc={best_val_acc:.4f} (epoch {best_epoch}).")
            break

    # =========================================================
    # plot
    # =========================================================
    plt.figure(figsize=(10,5))

    plt.subplot(1,2,1)
    plt.plot(log["epoch"], log["loss"])
    plt.title("Loss")

    plt.subplot(1,2,2)
    plt.plot(log["epoch"], log["train_acc"], label="Train")
    plt.plot(log["epoch"], log["val_acc"], label="Val")
    plt.legend()

    plt.savefig(f"{save_dir}/curve.png")
    plt.close()

    print(f"Training done. Use checkpoint: {save_dir}/model_best_000.pth "
          f"(Best ValAcc={best_val_acc:.4f}, epoch {best_epoch})")


if __name__ == "__main__":
    main()