"""
Indian Food / Dance / Cultural Image Classification + Zero-Shot Extension  (single-file version)
Inspired by: Google Photos, Meta AI

Features
  - Fine-tuned CNN baseline (EfficientNet-B0 or ResNet-50, transfer learning)
  - CLIP zero-shot classifier (no training needed, works for unseen classes)
  - Grad-CAM explanations
  - Evaluation: accuracy, macro-F1, per-class report, confusion matrix, zero-shot comparison
  - Streamlit app showing both predictions and the Grad-CAM heatmap

INSTALL
    pip install torch torchvision open_clip_torch scikit-learn matplotlib pillow numpy streamlit

DATA LAYOUT (ImageFolder style, one folder per class)
    data/train/<class_name>/*.jpg
    data/val/<class_name>/*.jpg
    data/test/<class_name>/*.jpg
  Example datasets: Indian Food Images dataset (Kaggle), Indian Classical Dance dataset (Kaggle, 8 forms).

USAGE
    python indian_cultural_classifier.py train    --data data --out runs/food --arch efficientnet_b0 --epochs 15
    python indian_cultural_classifier.py evaluate --data data --out runs/food --domain food
    python indian_cultural_classifier.py predict  --out runs/food --domain food --image test.jpg
    streamlit run indian_cultural_classifier.py
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MODEL, CLIP_PRETRAINED = "ViT-B-32", "openai"
SEED = 42

DOMAIN_PROMPTS = {
    "food": ["a photo of {c}, an Indian dish", "a close-up photo of {c}, a traditional Indian food",
             "{c}, Indian cuisine served on a plate"],
    "dance": ["a photo of {c}, an Indian classical dance form", "a dancer performing {c}",
              "{c} dance costume and pose, Indian classical dance"],
    "culture": ["a photo of {c}, an Indian cultural item", "{c}, a traditional Indian art or festival"],
}


def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def pretty(name):
    return name.replace("_", " ").replace("-", " ").strip()


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def get_transforms():
    from torchvision import transforms as T
    train_tf = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2, 0.05),
        T.RandomRotation(10),
        T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.Resize(256), T.CenterCrop(IMG_SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train_tf, eval_tf


def get_loaders(data_dir, batch_size=32, workers=2):
    import torch
    from torchvision import datasets
    train_tf, eval_tf = get_transforms()
    d = Path(data_dir)
    train = datasets.ImageFolder(d / "train", train_tf)
    val = datasets.ImageFolder(d / "val", eval_tf)
    test = datasets.ImageFolder(d / "test", eval_tf) if (d / "test").exists() else None
    mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=sh, num_workers=workers)
    return train, val, test, mk(train, True), mk(val, False), (mk(test, False) if test else None)


# ----------------------------------------------------------------------------
# 2. Model
# ----------------------------------------------------------------------------
def build_model(arch, num_classes, pretrained=True):
    import torch.nn as nn
    from torchvision import models
    if arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        head = m.classifier
    elif arch == "resnet50":
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        head = m.fc
    else:
        raise ValueError("arch must be efficientnet_b0 or resnet50")
    return m, head


def target_layer(model, arch):
    """Last convolutional block, used by Grad-CAM."""
    return model.features[-1] if arch == "efficientnet_b0" else model.layer4[-1]


def load_trained(out_dir):
    import torch
    out = Path(out_dir)
    meta = json.loads((out / "meta.json").read_text())
    model, _ = build_model(meta["arch"], len(meta["classes"]), pretrained=False)
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu"))
    return model.to(get_device()).eval(), meta


# ----------------------------------------------------------------------------
# 3. Training
# ----------------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer, device, train):
    import torch
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
    return loss_sum / total, correct / total


def cmd_train(args):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, train_dl, val_dl, _ = get_loaders(args.data, args.batch_size)
    classes = train_ds.classes
    print(f"{len(classes)} classes, {len(train_ds)} train / {len(val_ds)} val images, device={device}")

    model, head = build_model(args.arch, len(classes))
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best, history = 0.0, []
    # Phase 1: train only the new head; Phase 2: fine-tune everything
    for epoch in range(1, args.epochs + 1):
        phase1 = epoch <= args.warmup
        for p in model.parameters():
            p.requires_grad = not phase1
        for p in head.parameters():
            p.requires_grad = True
        if epoch == 1 or epoch == args.warmup + 1:
            params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=args.lr * (3 if phase1 else 1), weight_decay=1e-4)
            remaining = args.epochs - epoch + 1
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(remaining, 1))
        t = time.time()
        tl, ta = run_epoch(model, train_dl, criterion, optimizer, device, True)
        vl, va = run_epoch(model, val_dl, criterion, optimizer, device, False)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
        print(f"epoch {epoch:02d} {'(head)' if phase1 else '(full)'} "
              f"train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f} | {time.time()-t:.0f}s")
        if va > best:
            best = va
            torch.save(model.state_dict(), out / "best.pt")

    (out / "meta.json").write_text(json.dumps({"arch": args.arch, "classes": classes}, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Best validation accuracy: {best:.3f}. Saved to {out}/")


# ----------------------------------------------------------------------------
# 4. CLIP zero-shot
# ----------------------------------------------------------------------------
_clip = {}


def load_clip():
    if "m" not in _clip:
        import open_clip
        device = get_device()
        m, _, pre = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained=CLIP_PRETRAINED)
        tok = open_clip.get_tokenizer(CLIP_MODEL)
        _clip.update(m=m.eval().to(device), pre=pre, tok=tok, device=device)
    return _clip


def clip_text_features(class_names, domain):
    import torch
    c = load_clip()
    templates = DOMAIN_PROMPTS.get(domain, DOMAIN_PROMPTS["culture"])
    feats = []
    with torch.no_grad():
        for name in class_names:
            toks = c["tok"]([t.format(c=pretty(name)) for t in templates]).to(c["device"])
            f = c["m"].encode_text(toks)
            f = f / f.norm(dim=-1, keepdim=True)
            f = f.mean(0)
            feats.append(f / f.norm())
    return torch.stack(feats)


def clip_predict(pil_images, text_feats):
    """Returns softmax probabilities (n_images, n_classes)."""
    import torch
    c = load_clip()
    x = torch.stack([c["pre"](im.convert("RGB")) for im in pil_images]).to(c["device"])
    with torch.no_grad():
        f = c["m"].encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
        probs = (100.0 * f @ text_feats.T).softmax(dim=-1)
    return probs.cpu().numpy()


# ----------------------------------------------------------------------------
# 5. Grad-CAM
# ----------------------------------------------------------------------------
def grad_cam(model, arch, tensor, class_idx=None):
    """tensor: (1,3,H,W) on the model device. Returns (heatmap[H,W] in 0..1, class_idx)."""
    import torch
    import torch.nn.functional as F
    acts, grads = {}, {}
    layer = target_layer(model, arch)
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad()
    logits = model(tensor)
    if class_idx is None:
        class_idx = int(logits.argmax(1))
    logits[0, class_idx].backward()
    h1.remove(); h2.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), class_idx


def overlay_heatmap(pil_img, cam, alpha=0.45):
    import matplotlib.cm as cm
    base = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    heat = (cm.jet(cam)[..., :3] * 255).astype("uint8")
    blended = (np.asarray(base) * (1 - alpha) + heat * alpha).astype("uint8")
    return Image.fromarray(blended)


# ----------------------------------------------------------------------------
# 6. Prediction helpers
# ----------------------------------------------------------------------------
def predict_cnn(model, meta, pil_img, topk=5):
    import torch
    _, eval_tf = get_transforms()
    x = eval_tf(pil_img.convert("RGB")).unsqueeze(0).to(get_device())
    with torch.no_grad():
        p = model(x).softmax(1)[0].cpu().numpy()
    idx = p.argsort()[::-1][:topk]
    return [(meta["classes"][i], float(p[i])) for i in idx], x


def predict_zero_shot(pil_img, class_names, domain, topk=5):
    tf = clip_text_features(class_names, domain)
    p = clip_predict([pil_img], tf)[0]
    idx = p.argsort()[::-1][:topk]
    return [(class_names[i], float(p[i])) for i in idx]


def cmd_predict(args):
    model, meta = load_trained(args.out)
    img = Image.open(args.image)
    top, x = predict_cnn(model, meta, img)
    print("Fine-tuned CNN:")
    for n, p in top:
        print(f"  {pretty(n):30s} {p:.3f}")
    print("CLIP zero-shot:")
    for n, p in predict_zero_shot(img, meta["classes"], args.domain):
        print(f"  {pretty(n):30s} {p:.3f}")
    cam, _ = grad_cam(model, meta["arch"], x)
    overlay_heatmap(img, cam).save(Path(args.out) / "gradcam_example.png")
    print(f"Grad-CAM saved to {Path(args.out) / 'gradcam_example.png'}")


# ----------------------------------------------------------------------------
# 7. Evaluation
# ----------------------------------------------------------------------------
def cmd_evaluate(args):
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    out = Path(args.out)
    model, meta = load_trained(out)
    _, _, test_ds, _, _, test_dl = get_loaders(args.data)
    if test_ds is None:
        sys.exit("No test folder found at data/test")
    classes, device = meta["classes"], get_device()

    # fine-tuned CNN
    y_true, y_pred = [], []
    t0 = time.time()
    with torch.no_grad():
        for x, y in test_dl:
            y_pred += model(x.to(device)).argmax(1).cpu().tolist()
            y_true += y.tolist()
    ms = (time.time() - t0) * 1000 / len(y_true)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Fine-tuned {meta['arch']}: accuracy {acc:.3f} | macro-F1 {f1:.3f} | {ms:.1f} ms/image")
    print(classification_report(y_true, y_pred, target_names=[pretty(c) for c in classes], zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    size = max(6, len(classes) * 0.25)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap="Greys")
    ax.set_title("Confusion matrix (fine-tuned CNN)")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    if len(classes) <= 30:
        ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([pretty(c) for c in classes], rotation=90, fontsize=7)
        ax.set_yticklabels([pretty(c) for c in classes], fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    # CLIP zero-shot on the same test set (no training)
    tf = clip_text_features(classes, args.domain)
    z_pred = []
    paths = [p for p, _ in test_ds.samples]
    for i in range(0, len(paths), 64):
        imgs = [Image.open(p) for p in paths[i:i + 64]]
        z_pred += clip_predict(imgs, tf).argmax(1).tolist()
    z_acc = accuracy_score(y_true, z_pred)
    z_f1 = f1_score(y_true, z_pred, average="macro")
    print(f"CLIP zero-shot            : accuracy {z_acc:.3f} | macro-F1 {z_f1:.3f}")

    # simple ensemble: average CNN softmax and CLIP softmax
    ens_pred = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            imgs = [Image.open(p).convert("RGB") for p in paths[i:i + 64]]
            _, eval_tf = get_transforms()
            xb = torch.stack([eval_tf(im) for im in imgs]).to(device)
            cnn_p = model(xb).softmax(1).cpu().numpy()
            clip_p = clip_predict(imgs, tf)
            ens_pred += ((cnn_p + clip_p) / 2).argmax(1).tolist()
    print(f"Ensemble (CNN + CLIP)     : accuracy {accuracy_score(y_true, ens_pred):.3f} "
          f"| macro-F1 {f1_score(y_true, ens_pred, average='macro'):.3f}")

    # Grad-CAM samples
    gdir = out / "gradcam_samples"
    gdir.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    _, eval_tf = get_transforms()
    for i in rng.choice(len(paths), size=min(8, len(paths)), replace=False):
        img = Image.open(paths[i]).convert("RGB")
        x = eval_tf(img).unsqueeze(0).to(device)
        cam, k = grad_cam(model, meta["arch"], x)
        overlay_heatmap(img, cam).save(gdir / f"{i}_{classes[k]}.png")
    print(f"Saved confusion matrix and Grad-CAM samples to {out}/")


# ----------------------------------------------------------------------------
# 8. Streamlit app (streamlit run indian_cultural_classifier.py)
# ----------------------------------------------------------------------------
def run_ui():
    import streamlit as st
    st.set_page_config(page_title="Indian Culture Image Classifier", layout="wide")
    st.title("Indian Food / Dance / Culture Image Classifier")
    st.caption("Fine-tuned CNN vs CLIP zero-shot, with Grad-CAM explanation.")

    run_dir = st.sidebar.text_input("Trained run folder", "runs/food")
    domain = st.sidebar.selectbox("Domain", ["food", "dance", "culture"])
    extra = st.sidebar.text_area("Extra zero-shot classes (one per line, optional)",
                                 help="CLIP can recognise classes the CNN was never trained on.")

    @st.cache_resource
    def _load(d):
        return load_trained(d)

    try:
        model, meta = _load(run_dir)
    except Exception as e:
        st.error(f"Could not load a trained model from '{run_dir}': {e}")
        return

    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if up is None:
        return
    img = Image.open(up).convert("RGB")
    top, x = predict_cnn(model, meta, img)
    cam, _ = grad_cam(model, meta["arch"], x)
    zs_classes = meta["classes"] + [c.strip() for c in extra.splitlines() if c.strip()]
    zs = predict_zero_shot(img, zs_classes, domain)

    c1, c2, c3 = st.columns(3)
    c1.image(img, caption="Input", use_container_width=True)
    c2.image(overlay_heatmap(img, cam), caption="Grad-CAM (where the model looked)", use_container_width=True)
    with c3:
        st.subheader("Fine-tuned CNN")
        for n, p in top:
            st.write(f"{pretty(n)}: {p:.1%}")
            st.progress(min(p, 1.0))
        st.subheader("CLIP zero-shot")
        for n, p in zs:
            st.write(f"{pretty(n)}: {p:.1%}")
            st.progress(min(p, 1.0))


def _in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


# ----------------------------------------------------------------------------
# 9. Command line
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Indian cultural image classification + zero-shot")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", default="data")
    t.add_argument("--out", default="runs/food")
    t.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--warmup", type=int, default=3, help="epochs training only the new head")
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--batch_size", type=int, default=32)
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate")
    e.add_argument("--data", default="data")
    e.add_argument("--out", default="runs/food")
    e.add_argument("--domain", default="food", choices=list(DOMAIN_PROMPTS))
    e.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("predict")
    p.add_argument("--out", default="runs/food")
    p.add_argument("--domain", default="food", choices=list(DOMAIN_PROMPTS))
    p.add_argument("--image", required=True)
    p.set_defaults(fn=cmd_predict)

    args = ap.parse_args()
    args.fn(args)


if _in_streamlit():
    run_ui()
elif __name__ == "__main__":
    main()
