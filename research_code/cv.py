"""5-fold patient-grouped cross-validation of the LAPINN head on the cleaned dataset (mirror-only fakes removed)."""
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from PIL import Image
SRC = sys.argv[1]; sys.path.insert(0, SRC)
import keras, tensorflow as tf
import models.attention, models.physics_layer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, f1_score
tf.random.set_seed(42); np.random.seed(42)
raw = os.path.join(SRC, "dataset", "raw"); CAT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_categories.json")))
items = []
for label, cls in [(0, "real"), (1, "fake")]:
    for f in sorted(os.listdir(os.path.join(raw, cls))):
        if label == 1 and CAT.get(f) == "mirror LR": continue
        items.append((os.path.join(raw, cls, f), label, f.split("_")[0], "real" if label == 0 else CAT.get(f)))
P = [i[0] for i in items]; y = np.array([i[1] for i in items], np.float32); g = np.array([i[2] for i in items]); cat = np.array([i[3] for i in items])
saved = keras.models.load_model(os.path.join(SRC, "outputs/models/best_model.keras"), compile=False, safe_mode=False)
bb = keras.Model(saved.input, saved.get_layer("top_activation").output)
X = np.stack([np.asarray(Image.open(p).convert("RGB").resize((224, 224)), np.float32) for p in P])
F = bb.predict(X, batch_size=32, verbose=0); Ff = bb.predict(X[:, :, ::-1, :], batch_size=32, verbose=0)
print("features", F.shape, flush=True)
# reuse the head definition from train.py (copied here to avoid running that script)
from keras import layers
from models.physics_layer import PhysicsLayer
def build_head():
    inp = keras.Input((7, 7, 1280)); c = 1280
    d1 = layers.Dense(c // 8, activation="relu"); d2 = layers.Dense(c)
    ca = layers.Activation("sigmoid")(layers.Add()([d2(d1(layers.GlobalAveragePooling2D(keepdims=True)(inp))), d2(d1(layers.GlobalMaxPooling2D(keepdims=True)(inp)))]))
    x = layers.Multiply()([inp, ca])
    sa = layers.Conv2D(1, 7, padding="same", activation="sigmoid")(layers.Concatenate()([models.attention.ChannelMean()(x), models.attention.ChannelMax()(x)]))
    att = layers.Multiply()([x, sa]); z = layers.Concatenate()([att, PhysicsLayer()(att)]); z = layers.GlobalAveragePooling2D()(z); z = layers.Dropout(0.3)(z)
    z = layers.Dense(512, activation="relu")(z); z = layers.BatchNormalization()(z); z = layers.Dropout(0.5)(z)
    z = layers.Dense(256, activation="relu")(z); z = layers.BatchNormalization()(z); z = layers.Dropout(0.3)(z)
    return keras.Model(inp, layers.Dense(1, activation="sigmoid")(z))
oof = np.zeros(len(y)); folds = []
for k, (tr, te) in enumerate(GroupKFold(5).split(F, y, g)):
    itr, iva = next(GroupShuffleSplit(1, test_size=0.15, random_state=k).split(tr, y[tr], g[tr])); itr, iva = tr[itr], tr[iva]
    h = build_head(); h.compile(keras.optimizers.Adam(3e-4), "binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
    h.fit(np.concatenate([F[itr], Ff[itr]]), np.concatenate([y[itr], y[itr]]), validation_data=(F[iva], y[iva]), epochs=60, batch_size=32, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping("val_auc", mode="max", patience=12, restore_best_weights=True), keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=5)])
    oof[te] = h.predict(F[te], verbose=0).ravel(); yh = oof[te] >= 0.5
    m = dict(fold=k + 1, n=len(te), accuracy=accuracy_score(y[te], yh), auc=roc_auc_score(y[te], oof[te]), f1=f1_score(y[te], yh)); folds.append(m)
    print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in m.items()}, flush=True)
yh = oof >= 0.5; tn, fp, fn, tp = confusion_matrix(y, yh).ravel()
summ = dict(mean_accuracy=float(np.mean([f["accuracy"] for f in folds])), std_accuracy=float(np.std([f["accuracy"] for f in folds])),
            mean_auc=float(np.mean([f["auc"] for f in folds])), pooled=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)))
percat = {c: dict(n=int((cat == c).sum()), correct=int((yh[cat == c] == y[cat == c]).sum())) for c in sorted(set(cat))}
print("SUMMARY", json.dumps(summ)); print("PER-CATEGORY", json.dumps(percat))
json.dump(dict(folds=folds, summary=summ, per_category=percat), open("cv_results.json", "w"), indent=2)
