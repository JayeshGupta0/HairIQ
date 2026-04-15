"""
Generate synthetic dataset.csv — Haircut Recommendation System
5000 rows, 5 categorical features, 12 hairstyle classes (imbalanced)
Uses deterministic rules with small noise so models can actually learn.
"""

import pandas as pd
import numpy as np

np.random.seed(42)

N = 5000

face_shapes  = ["Heart", "Diamond", "Oval", "Round", "Square"]
hair_types   = ["Curly", "Wavy", "Straight"]
hair_lengths = ["Short", "Medium", "Long"]
age_groups   = ["Teen", "Adult", "Senior"]
hair_volumes = ["Low", "Medium", "High"]

# ── Deterministic rule table ─────────────────────────────────
# Primary mapping: (face_shape, hair_type, hair_length) → dominant hairstyle
PRIMARY_MAP = {
    # Oval face — suits almost any style
    ("Oval",    "Curly",    "Long")   : "Curly Layers",
    ("Oval",    "Curly",    "Medium") : "Layered Cut",
    ("Oval",    "Curly",    "Short")  : "Wolf Cut",
    ("Oval",    "Wavy",     "Long")   : "Long Waves",
    ("Oval",    "Wavy",     "Medium") : "Layered Cut",
    ("Oval",    "Wavy",     "Short")  : "Shag Cut",
    ("Oval",    "Straight", "Long")   : "Layered Cut",
    ("Oval",    "Straight", "Medium") : "Curtain Bangs",
    ("Oval",    "Straight", "Short")  : "Bob Cut",
    # Round face — elongating styles
    ("Round",   "Curly",    "Long")   : "Curly Layers",
    ("Round",   "Curly",    "Medium") : "Layered Cut",
    ("Round",   "Curly",    "Short")  : "Pixie Cut",
    ("Round",   "Wavy",     "Long")   : "Long Waves",
    ("Round",   "Wavy",     "Medium") : "Side Bangs",
    ("Round",   "Wavy",     "Short")  : "Pixie Cut",
    ("Round",   "Straight", "Long")   : "Layered Cut",
    ("Round",   "Straight", "Medium") : "Bob Cut",
    ("Round",   "Straight", "Short")  : "Pixie Cut",
    # Heart face — chin-length, width at chin
    ("Heart",   "Curly",    "Long")   : "Curly Layers",
    ("Heart",   "Curly",    "Medium") : "Curtain Bangs",
    ("Heart",   "Curly",    "Short")  : "Bob Cut",
    ("Heart",   "Wavy",     "Long")   : "Long Waves",
    ("Heart",   "Wavy",     "Medium") : "Curtain Bangs",
    ("Heart",   "Wavy",     "Short")  : "Bob Cut",
    ("Heart",   "Straight", "Long")   : "Side Bangs",
    ("Heart",   "Straight", "Medium") : "Curtain Bangs",
    ("Heart",   "Straight", "Short")  : "Bob Cut",
    # Square face — softening styles
    ("Square",  "Curly",    "Long")   : "Curly Layers",
    ("Square",  "Curly",    "Medium") : "Shag Cut",
    ("Square",  "Curly",    "Short")  : "Wolf Cut",
    ("Square",  "Wavy",     "Long")   : "Feather Cut",
    ("Square",  "Wavy",     "Medium") : "Shag Cut",
    ("Square",  "Wavy",     "Short")  : "Wolf Cut",
    ("Square",  "Straight", "Long")   : "Step Cut",
    ("Square",  "Straight", "Medium") : "Blunt Cut",
    ("Square",  "Straight", "Short")  : "Bob Cut",
    # Diamond face — width at cheekbones
    ("Diamond", "Curly",    "Long")   : "Curly Layers",
    ("Diamond", "Curly",    "Medium") : "Layered Cut",
    ("Diamond", "Curly",    "Short")  : "Side Bangs",
    ("Diamond", "Wavy",     "Long")   : "Feather Cut",
    ("Diamond", "Wavy",     "Medium") : "Side Bangs",
    ("Diamond", "Wavy",     "Short")  : "Bob Cut",
    ("Diamond", "Straight", "Long")   : "Step Cut",
    ("Diamond", "Straight", "Medium") : "Blunt Cut",
    ("Diamond", "Straight", "Short")  : "Bob Cut",
}

# Secondary modifiers: (age_group, hair_volume) nudge toward another class
SECONDARY_MAP = {
    ("Teen",   "High")  : "Wolf Cut",
    ("Teen",   "Medium"): "Shag Cut",
    ("Teen",   "Low")   : "Curtain Bangs",
    ("Adult",  "High")  : "Layered Cut",
    ("Adult",  "Medium"): None,           # keep primary
    ("Adult",  "Low")   : "Blunt Cut",
    ("Senior", "High")  : "Feather Cut",
    ("Senior", "Medium"): "Bob Cut",
    ("Senior", "Low")   : "Bob Cut",
}

# Class-level imbalance probs (used only for noisy samples)
HAIRSTYLES   = [
    "Layered Cut", "Bob Cut", "Curtain Bangs", "Curly Layers",
    "Shag Cut", "Feather Cut", "Long Waves", "Side Bangs",
    "Blunt Cut", "Pixie Cut", "Step Cut", "Wolf Cut"
]
NOISE_PROBS = [0.18, 0.13, 0.11, 0.10, 0.09, 0.09,
               0.08, 0.07, 0.06, 0.04, 0.03, 0.02]


rows = []
for _ in range(N):
    fs = np.random.choice(face_shapes)
    ht = np.random.choice(hair_types)
    hl = np.random.choice(hair_lengths)
    ag = np.random.choice(age_groups)
    hv = np.random.choice(hair_volumes)

    # 75% deterministic — from primary map
    # 15% secondary modifier
    # 10% pure noise (preserves class imbalance look)
    roll = np.random.random()

    if roll < 0.75:
        hairstyle = PRIMARY_MAP[(fs, ht, hl)]
    elif roll < 0.90:
        secondary = SECONDARY_MAP.get((ag, hv))
        hairstyle = secondary if secondary else PRIMARY_MAP[(fs, ht, hl)]
    else:
        hairstyle = np.random.choice(HAIRSTYLES, p=NOISE_PROBS)

    rows.append([fs, ht, hl, ag, hv, hairstyle])

df = pd.DataFrame(rows, columns=[
    "face_shape", "hair_type", "hair_length",
    "age_group", "hair_volume", "hairstyle"
])

df.to_csv("data/dataset.csv", index=False)
print("dataset.csv created — shape:", df.shape)
print("\nClass distribution:")
print(df["hairstyle"].value_counts().to_string())
