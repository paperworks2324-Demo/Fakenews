"""Robust MDD-MI-LAPINN: train on clean (raw/) AND preprocessing-damaged copies
(processed/, train/, val/, test/) of every image, with their true labels, so a genuine
image stays 'Real' even after faulty preprocessing (overflow noise, colour shifts, rotation).
Patient-level split from split.json is applied to EVERY folder: a test patient never
appears in training in any form. Mirror-only fakes are excluded (label noise)."""
import os, sys, json, re
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from PIL import Image
SRC, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
import keras, tensorflow as tf
import models.attention, models.physics_layer
from models.physics_layer import PhysicsLayer
from keras import layers
tf.random.set_seed(42); np.random.seed(42); os.makedirs(OUT, exist_ok=True)
DS = os.path.join(SRC, "dataset")
CAT = json.load(open(os.path.join(HERE, "fake_categories.json")))
split = json.load(open(os.path.join(HERE, "split.json")))
pid_split = {}
for s, v in split.items():
    for p, _ in v: pid_split[os.path.basename(p).split("_")[0]] = s

items = []   # (path, label, split, domain)
for dom in ["raw", "processed", "train", "val", "test"]:
    for label, cls in [(0, "real"), (1, "fake")]:
        d = os.path.join(DS, dom, cls)
        for f in sorted(os.listdir(d)):
            if not re.match(r"^\d{7}_\d\.png$", f): continue
            if label == 1 and CAT.get(f) == "mirror LR": continue
            pid = f.split("_")[0]
            items.append((os.path.join(d, f), label, pid_split.get(pid, "train"), dom))
y = np.array([i[1] for i in items], np.float32); sp = np.array([i[2] for i in items]); dom = np.array([i[3] for i in items])
for s in ["train", "val", "test"]:
    m = sp == s; print(s, int(m.sum()), "real", int((y[m] == 0).sum()), "fake", int((y[m] == 1).sum()), flush=True)

saved = keras.models.load_model(os.path.join(SRC, "outputs/models/best_model.keras"), compile=False, safe_mode=False)
backbone = keras.Model(saved.input, saved.get_layer("top_activation").output, name="EfficientNetV2B0_backbone")
backbone.trainable = False
def feats(paths, flip=False):
    out = []
    for i in range(0, len(paths), 64):
        X = np.stack([np.asarray(Image.open(p).convert("RGB").resize((224, 224)), np.float32) for p in paths[i:i + 64]])
        if flip: X = X[:, :, ::-1, :]
        out.append(backbone.predict(X, batch_size=32, verbose=0).astype(np.float16))
    return np.concatenate(out)
P = [i[0] for i in items]
F = feats(P); print("features", F.shape, flush=True)
tr = np.where(sp == "train")[0]; va = np.where(sp == "val")[0]; te = np.where(sp == "test")[0]
Ff_tr = feats([P[i] for i in tr], flip=True); print("flip features", Ff_tr.shape, flush=True)
np.save(os.path.join(OUT, "F16.npy"), F); np.save(os.path.join(OUT, "Ff16_tr.npy"), Ff_tr)
np.savez(os.path.join(OUT, "meta.npz"), y=y, sp=sp, dom=dom)

def build_head():
    inp = keras.Input((7, 7, 1280), name="backbone_features"); c = 1280
    d1 = layers.Dense(c // 8, activation="relu", name="ca_fc1"); d2 = layers.Dense(c, name="ca_fc2")
    ca = layers.Activation("sigmoid", name="channel_attention")(layers.Add()([d2(d1(layers.GlobalAveragePooling2D(keepdims=True)(inp))), d2(d1(layers.GlobalMaxPooling2D(keepdims=True)(inp)))]))
    x = layers.Multiply()([inp, ca])
    sa = layers.Conv2D(1, 7, padding="same", activation="sigmoid", name="spatial_attention")(layers.Concatenate()([models.attention.ChannelMean()(x), models.attention.ChannelMax()(x)]))
    att = layers.Multiply(name="cbam_out")([x, sa]); phys = PhysicsLayer(name="physics_layer")(att)
    z = layers.Concatenate(name="Feature_Fusion")([att, phys]); z = layers.GlobalAveragePooling2D()(z); z = layers.Dropout(0.3)(z)
    z = layers.Dense(512, activation="relu", name="Dense_512")(z); z = layers.BatchNormalization()(z); z = layers.Dropout(0.5)(z)
    z = layers.Dense(256, activation="relu", name="Dense_256")(z); z = layers.BatchNormalization()(z); z = layers.Dropout(0.3)(z)
    out = layers.Dense(1, activation="sigmoid", name="Prediction")(z)
    return keras.Model(inp, [out, sa], name="LAPINN_head")
head = build_head(); trainer = keras.Model(head.input, head.output[0])
trainer.compile(optimizer=keras.optimizers.Adam(3e-4), loss="binary_crossentropy", metrics=["accuracy", keras.metrics.AUC(name="auc")])
def ds(Xa, ya, shuffle):
    d = tf.data.Dataset.from_tensor_slices((Xa, ya))
    if shuffle: d = d.shuffle(len(ya), seed=42, reshuffle_each_iteration=True)
    return d.batch(64).map(lambda a, b: (tf.cast(a, tf.float32), b)).prefetch(2)
Xtr = np.concatenate([F[tr], Ff_tr]); ytr = np.concatenate([y[tr], y[tr]]); del Ff_tr
hist = trainer.fit(ds(Xtr, ytr, True), validation_data=ds(F[va], y[va], False), epochs=80, verbose=2,
                   callbacks=[keras.callbacks.EarlyStopping("val_auc", mode="max", patience=12, restore_best_weights=True),
                              keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=5)])
json.dump({k: [float(v) for v in vs] for k, vs in hist.history.items()}, open(os.path.join(OUT, "history.json"), "w"))
inp = keras.Input((224, 224, 3), name="image"); p, amap = head(backbone(inp))
keras.Model(inp, [p, amap], name="MDD_MI_LAPINN").save(os.path.join(OUT, "mdd_mi_lapinn_v3.keras"))

from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
del Xtr
pr = trainer.predict(ds(F, y, False), verbose=0).ravel(); np.save(os.path.join(OUT, "all_scores.npy"), pr)
res = {}
for name, m in [("test_all", sp == "test")] + [(f"test_{d}", (sp == "test") & (dom == d)) for d in ["raw", "processed", "train", "val", "test"]] + [("val_all", sp == "val")]:
    yh = pr[m] >= 0.5; tn, fp, fn, tp = confusion_matrix(y[m], yh, labels=[0, 1]).ravel()
    res[name] = dict(n=int(m.sum()), accuracy=float(accuracy_score(y[m], yh)), auc=float(roc_auc_score(y[m], pr[m])),
                     real_correct=f"{tn}/{tn+fp}", fake_correct=f"{tp}/{tp+fn}")
    print(name, res[name], flush=True)
json.dump(res, open(os.path.join(OUT, "metrics_by_domain.json"), "w"), indent=2)
print("DONE", flush=True)
