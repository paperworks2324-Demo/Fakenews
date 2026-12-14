"""Retrain MDD-MI-LAPINN on the clean raw dataset with a patient-level split.
Stage 1: frozen EfficientNetV2-B0 backbone features -> train CBAM + Physics + dense head.
Stage 2: assemble full model (with attention-map output) and evaluate on held-out test patients.
"""
import os, sys, json, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from PIL import Image

SRC = sys.argv[1]           # project folder
OUT = sys.argv[2]           # output folder
sys.path.insert(0, SRC)
import keras, tensorflow as tf
import models.attention, models.physics_layer
from models.physics_layer import PhysicsLayer
from keras import layers

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
os.makedirs(OUT, exist_ok=True)

# ---------------- data: patient-level split ----------------
raw = os.path.join(SRC, "dataset", "raw")
items = []
for label, cls in [(0, "real"), (1, "fake")]:
    for f in sorted(os.listdir(os.path.join(raw, cls))):
        items.append((os.path.join(raw, cls, f), label, f.split("_")[0]))
# remove "fakes" that are only a left-right mirror of the real image (not a detectable manipulation)
CAT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_categories.json")))
before = len(items)
items = [it for it in items if not (it[1] == 1 and CAT.get(os.path.basename(it[0])) == "mirror LR")]
print("removed mirror-only fakes:", before - len(items))
pids = sorted(set(p for _, _, p in items))
random.Random(SEED).shuffle(pids)
n = len(pids)
split_of = {}
for i, p in enumerate(pids):
    split_of[p] = "train" if i < 0.70 * n else ("val" if i < 0.85 * n else "test")
splits = {s: [(a, b) for a, b, p in items if split_of[p] == s] for s in ["train", "val", "test"]}
for s in splits:
    ys = [b for _, b in splits[s]]
    print(s, len(ys), "real", ys.count(0), "fake", ys.count(1))
json.dump({s: [[os.path.relpath(a, raw), b] for a, b in v] for s, v in splits.items()},
          open(os.path.join(OUT, "split.json"), "w"), indent=1)

def load(paths):
    return np.stack([np.asarray(Image.open(p).convert("RGB").resize((224, 224)), dtype=np.float32) for p in paths])

# ---------------- backbone from the saved model ----------------
saved = keras.models.load_model(os.path.join(SRC, "outputs/models/best_model.keras"), compile=False, safe_mode=False)
backbone = keras.Model(saved.input, saved.get_layer("top_activation").output, name="EfficientNetV2B0_backbone")
backbone.trainable = False

def feats(X):
    return backbone.predict(X, batch_size=32, verbose=0)

Xtr = load([a for a, _ in splits["train"]]); ytr = np.array([b for _, b in splits["train"]], np.float32)
Xva = load([a for a, _ in splits["val"]]);   yva = np.array([b for _, b in splits["val"]], np.float32)
Xte = load([a for a, _ in splits["test"]]);  yte = np.array([b for _, b in splits["test"]], np.float32)
print("extracting features...")
Ftr = np.concatenate([feats(Xtr), feats(Xtr[:, :, ::-1, :])]); ytr2 = np.concatenate([ytr, ytr])
Fva = feats(Xva); Fte = feats(Xte)
print("features", Ftr.shape)

# ---------------- LAPINN head (CBAM + Physics + dense) ----------------
def build_head():
    inp = keras.Input((7, 7, 1280), name="backbone_features")
    c = inp.shape[-1]
    d1 = layers.Dense(c // 8, activation="relu", name="ca_fc1"); d2 = layers.Dense(c, name="ca_fc2")
    avg = layers.GlobalAveragePooling2D(keepdims=True)(inp); mx = layers.GlobalMaxPooling2D(keepdims=True)(inp)
    ca = layers.Activation("sigmoid", name="channel_attention")(layers.Add()([d2(d1(avg)), d2(d1(mx))]))
    x = layers.Multiply()([inp, ca])
    sa_in = layers.Concatenate()([models.attention.ChannelMean()(x), models.attention.ChannelMax()(x)])
    sa = layers.Conv2D(1, 7, padding="same", activation="sigmoid", name="spatial_attention")(sa_in)
    att = layers.Multiply(name="cbam_out")([x, sa])
    phys = PhysicsLayer(name="physics_layer")(att)
    z = layers.Concatenate(name="Feature_Fusion")([att, phys])
    z = layers.GlobalAveragePooling2D()(z)
    z = layers.Dropout(0.3)(z)
    z = layers.Dense(512, activation="relu", name="Dense_512")(z); z = layers.BatchNormalization()(z); z = layers.Dropout(0.5)(z)
    z = layers.Dense(256, activation="relu", name="Dense_256")(z); z = layers.BatchNormalization()(z); z = layers.Dropout(0.3)(z)
    out = layers.Dense(1, activation="sigmoid", name="Prediction")(z)
    return keras.Model(inp, [out, sa], name="LAPINN_head")

head = build_head()
trainer = keras.Model(head.input, head.output[0])
trainer.compile(optimizer=keras.optimizers.Adam(3e-4), loss="binary_crossentropy",
                metrics=["accuracy", keras.metrics.AUC(name="auc")])
hist = trainer.fit(Ftr, ytr2, validation_data=(Fva, yva), epochs=60, batch_size=32, verbose=2,
                   callbacks=[keras.callbacks.EarlyStopping("val_auc", mode="max", patience=12, restore_best_weights=True),
                              keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=5)])
json.dump({k: [float(v) for v in vs] for k, vs in hist.history.items()}, open(os.path.join(OUT, "history.json"), "w"))

# ---------------- full model ----------------
inp = keras.Input((224, 224, 3), name="image")
p, amap = head(backbone(inp))
full = keras.Model(inp, [p, amap], name="MDD_MI_LAPINN")
full.save(os.path.join(OUT, "mdd_mi_lapinn_v3.keras"))

def evaluate(X, y, name):
    pr = full.predict(X, batch_size=32, verbose=0)[0].ravel()
    np.save(os.path.join(OUT, f"{name}_scores.npy"), pr); np.save(os.path.join(OUT, f"{name}_labels.npy"), y)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef, confusion_matrix
    yh = (pr >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh).ravel()
    m = dict(accuracy=accuracy_score(y, yh), precision=precision_score(y, yh), recall=recall_score(y, yh),
             specificity=tn / (tn + fp), f1=f1_score(y, yh), auc=roc_auc_score(y, pr), mcc=matthews_corrcoef(y, yh),
             tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), n=int(len(y)))
    print(name, {k: round(float(v), 4) for k, v in m.items()})
    return {k: float(v) for k, v in m.items()}

res = {"val": evaluate(Xva, yva, "val"), "test": evaluate(Xte, yte, "test")}
json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
