# ===============================
# IMPROVED ACL-NET IMPLEMENTATION
# With ABFO (HSA + IIMA) + TRUE DBCL
# ===============================

import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------------
# HSA MODULE (Hybrid Self Attention)
# -------------------------------
class HSA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
            nn.ReLU(),
            nn.Sigmoid()
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(channels, 1, 3, padding=1),
            nn.Sigmoid()
        )
        self.local_attn = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        ch = self.channel_attn(x)
        sp = self.spatial_attn(x)
        loc = self.local_attn(x)
        return x * ch * sp * loc

# -------------------------------
# IIMA MODULE (Query-Support Cross Attention)
# -------------------------------
class IIMA(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.s_proj = nn.Linear(dim, dim)

    def forward(self, support, query):
        q = self.q_proj(query)
        s = self.s_proj(support)
        attn = torch.softmax(torch.matmul(q, s.T), dim=-1)
        enhanced_query = torch.matmul(attn, support)
        return enhanced_query

# -------------------------------
# TRUE DBCL MEMORY BANK
# -------------------------------
class FeatureDictionary:
    def __init__(self, max_size=1000):
        self.memory = {}
        self.max_size = max_size

    def update(self, features, labels):
        for f, l in zip(features, labels):
            l = int(l.item())
            if l not in self.memory:
                self.memory[l] = []
            self.memory[l].append(f.detach())
            if len(self.memory[l]) > self.max_size:
                self.memory[l].pop(0)

    def get_samples(self, label):
        return self.memory.get(label, [])

# -------------------------------
# DBCL LOSS
# -------------------------------
def dbcl_loss(features, labels, dictionary, temp=0.1):
    loss = 0
    count = 0
    for i in range(len(features)):
        anchor = features[i]
        label = int(labels[i].item())

        positives = dictionary.get_samples(label)
        negatives = []
        for k in dictionary.memory:
            if k != label:
                negatives += dictionary.memory[k]

        if len(positives) == 0 or len(negatives) == 0:
            continue

        pos_sim = torch.stack([
            F.cosine_similarity(anchor.unsqueeze(0), p.unsqueeze(0))
            for p in positives
        ]).mean()

        neg_sim = torch.stack([
            F.cosine_similarity(anchor.unsqueeze(0), n.unsqueeze(0))
            for n in negatives
        ]).mean()

        numerator = torch.exp(pos_sim / temp)
        denominator = numerator + torch.exp(neg_sim / temp)
        loss += -torch.log(numerator / denominator)
        count += 1

    return loss / (count + 1e-6)

# -------------------------------
# ACL-NET MODEL
# -------------------------------
class ACLNet(nn.Module):
    def __init__(self, encoder, feature_dim=512):
        super().__init__()
        self.encoder = encoder
        self.hsa = HSA(feature_dim)
        self.iima = IIMA(feature_dim)

    def forward(self, support_x, support_y, query_x):
        s_feat = self.encoder(support_x)
        q_feat = self.encoder(query_x)

        s_feat = self.hsa(s_feat.unsqueeze(-1).unsqueeze(-1)).squeeze()
        q_feat = self.hsa(q_feat.unsqueeze(-1).unsqueeze(-1)).squeeze()

        q_feat = self.iima(s_feat, q_feat)

        prototypes = []
        for label in torch.unique(support_y):
            cls_feat = s_feat[support_y == label]
            prototypes.append(cls_feat.mean(dim=0))
        prototypes = torch.stack(prototypes)

        logits = -torch.cdist(q_feat, prototypes)
        return logits, s_feat, q_feat

# ===============================
# TRAINING ADDITIONS
# ===============================

def compute_total_loss(logits, query_y, q_feat, dictionary):
    ce = F.cross_entropy(logits, query_y)
    dbcl = dbcl_loss(q_feat, query_y, dictionary)
    return ce + 0.05 * dbcl
