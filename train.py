
# ===============================
# STEP 3: train.py
# ===============================

import torch.optim as optim
from src.resnet12 import ResNet12
from src.dataset import WHURS19FewShotDataset

from src.model import ACLNet, FeatureDictionary, compute_total_loss

DATASET_PATH = "/content/drive/MyDrive/WHU-RS19"
EPISODES = 3000


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

encoder = ResNet12()
model = ACLNet(encoder).to(device)
dictionary = FeatureDictionary()

optimizer = optim.SGD(
    model.parameters(),
    lr=0.05,
    momentum=0.9,
    weight_decay=5e-4
)

scheduler = optim.lr_scheduler.StepLR(
    optimizer,
    step_size=1000,
    gamma=0.5
)


dataset = WHURS19FewShotDataset(DATASET_PATH)

model.train()

for episode in range(EPISODES):

    support_x, support_y, query_x, query_y = dataset.sample_episode()
    support_x = support_x.to(device)
    support_y = support_y.to(device)
    query_x = query_x.to(device)
    query_y = query_y.to(device)

    logits, s_feat, q_feat = model(support_x, support_y, query_x)

    loss = compute_total_loss(logits, query_y, q_feat, dictionary)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    dictionary.update(q_feat.detach(), query_y)

    pred = torch.argmax(logits, dim=1)
    acc = (pred == query_y).float().mean()

    if episode % 50 == 0:
        print(f"Episode {episode} | Loss {loss.item():.4f} | Acc {acc.item():.4f}")

    if episode % 1000 == 0 and episode != 0:
        scheduler.step()

print("Training Complete")
