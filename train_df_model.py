import os
import json
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torchvision import models, transforms
import face_recognition
import random


# ----------------------------
# Model definition (same as in FINAL_CHECK.py)
# ----------------------------

class Model(nn.Module):
    def __init__(self, num_classes, latent_dim=2048, lstm_layers=1, hidden_dim=2048, bidirectional=False):
        super(Model, self).__init__()
        base = models.resnext50_32x4d(pretrained=True)
        self.model = nn.Sequential(*list(base.children())[:-2])
        self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, bidirectional)
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(hidden_dim, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size, seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size, seq_length, 2048)
        x_lstm, _ = self.lstm(x, None)
        return fmap, self.dp(self.linear1(x_lstm[:, -1, :]))


class VideoTrainDataset(Dataset):
    """
    Training dataset using DFDC-style metadata.json.
    Expects:
      dataset/
        train_sample_videos/
          metadata.json   (with fields: label in {\"REAL\",\"FAKE\"})
          <video>.mp4
    """

    def __init__(self, root_dir: str, sequence_length: int = 20):
        self.root_dir = root_dir
        self.sequence_length = sequence_length

        metadata_path = os.path.join(root_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"metadata.json not found at {metadata_path}")

        with open(metadata_path, "r") as f:
            meta = json.load(f)

        # Build (video_path, label_index)
        self.samples: List[Tuple[str, int]] = []
        for filename, info in meta.items():
            label = info.get("label", "REAL")
            label_idx = 1 if label.upper() == "FAKE" else 0  # 0 = REAL, 1 = FAKE
            self.samples.append((os.path.join(root_dir, filename), label_idx))

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def _frame_extract(self, path: str):
        vid = cv2.VideoCapture(path)
        success, image = vid.read()
        while success:
            yield image
            success, image = vid.read()

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        frames = []

        # collect up to sequence_length frames with simple stride
        for i, frame in enumerate(self._frame_extract(video_path)):
            # simple face crop if detected
            faces = face_recognition.face_locations(frame)
            if faces:
                top, right, bottom, left = faces[0]
                frame = frame[top:bottom, left:right, :]
            frame = self.transform(frame)
            frames.append(frame)
            if len(frames) == self.sequence_length:
                break

        if not frames:
            # fallback: black frames if video can't be read
            frames = [torch.zeros(3, 112, 112) for _ in range(self.sequence_length)]

        # pad / truncate
        if len(frames) < self.sequence_length:
            last = frames[-1]
            while len(frames) < self.sequence_length:
                frames.append(last.clone())

        # (T, C, H, W) - DataLoader will add batch dimension -> (B, T, C, H, W)
        frames_tensor = torch.stack(frames[: self.sequence_length])
        return frames_tensor, torch.tensor(label, dtype=torch.long)


def train_model(
    data_root: str = "dataset/train_sample_videos",
    epochs: int = 1,
    batch_size: int = 2,
    lr: float = 1e-4,
    sequence_length: int = 20,
    model_out: str = "df_model.pt",
    max_videos: int | None = 80,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = VideoTrainDataset(data_root, sequence_length=sequence_length)
    print(f"Total videos found: {len(dataset)}")

    # Optionally limit to a smaller random subset for faster training
    if max_videos is not None and len(dataset) > max_videos:
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        subset_indices = indices[:max_videos]
        dataset = Subset(dataset, subset_indices)
        print(f"Using subset of {len(dataset)} videos for quick training")

    # simple 80/20 split
    val_size = max(1, int(0.2 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = Model(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for vids, labels in train_loader:
            vids = vids.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            _, logits = model(vids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            _, preds = torch.max(logits, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total if total else 0.0
        train_acc = correct / total if total else 0.0

        # validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for vids, labels in val_loader:
                vids = vids.to(device)
                labels = labels.to(device)
                _, logits = model(vids)
                _, preds = torch.max(logits, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / val_total if val_total else 0.0

        print(f"Epoch {epoch}/{epochs} - train_loss: {train_loss:.4f}, train_acc: {train_acc:.3f}, val_acc: {val_acc:.3f}")

    torch.save(model.state_dict(), model_out)
    print(f"Saved trained weights to {model_out}")


if __name__ == "__main__":
    """
    Usage (from project root, same place as FINAL_CHECK.py):

        python train_df_model.py

    This will:
      - read metadata + videos from dataset/train_sample_videos
      - train for a few epochs
      - overwrite / create df_model.pt

    After it finishes, restart your Flask app so the new model is used.
    """
    train_model()

