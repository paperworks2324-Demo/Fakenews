"""Zero-shot (leave-one-manipulation-out) evaluation of MDD-MI-LAPINN.
For each manipulation type T: train on real images + every fake type EXCEPT T (train-split patients only);
test on val+test patients: detection rate on unseen type T, plus false-positive rate on real images."""
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from PIL import Image
SRC = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
import keras, tensorflow as tf
import models.attention, models.physics_layer
from models.physics_layer import PhysicsLayer
from keras import layers
tf.random.set_seed(42); np.random.seed(42)
raw = os.path.join(SRC, "dataset", "raw")
CAT = json.load(open(os.path.join(HERE, "fake_categories.json"))); split = json.load(open(os.path.join(HERE, "split.json")))
side = {}
for s, v in split.items():
    for p, _ in v: side[os.path.basename(p).split("_")[0]] = "train" if s == "train" else "eval"
items = []
for label, cls in [(0, "real"), (1, "fake")]:
    for f in sorted(os.listdir(os.path.join(raw, cls))):
        c = "real" if label == 0 else CAT.get(f)
        if c in ("mirror LR", "no-real-pair"): continue
        items.append((os.path.join(raw, cls, f), label, side[f.split("_")[0]], c))
y = np.array([i[1] for i in items], np.float32); sd = np.array([i[2] for i in items]); cat = np.array([i[3] for i in items])
saved = keras.models.load_model(os.path.join(SRC, "outputs/models/best_model.keras"), compile=False, safe_mode=False)
bb = keras.Model(saved.input, saved.get_layer("top_activation").output)
X = np.stack([np.asarray(Image.open(i[0]).convert("RGB").resize((224, 224)), np.float32) for i in items])
F = bb.predict(X, batch_size=32, verbose=0); Ff = bb.predict(X[:, :, ::-1, :], batch_size=32, verbose=0)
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
types = [t for t in sorted(set(cat)) if t != "real"]; out = {}
for T in types + ["(none held out: supervised)"]:
    tr = np.where((sd == "train") & (cat != T))[0]
    h = build_head(); h.compile(keras.optimizers.Adam(3e-4), "binary_crossentropy")
    h.fit(np.concatenate([F[tr], Ff[tr]]), np.concatenate([y[tr], y[tr]]), epochs=25, batch_size=32, verbose=0)
    ev = sd == "eval"; p = h.predict(F, verbose=0).ravel()
    unseen = ev & (cat == T) if T in types else ev & (y == 1); reals = ev & (cat == "real")
    out[T] = dict(unseen_fakes=int(unseen.sum()), detected=int((p[unseen] >= 0.5).sum()), real=int(reals.sum()), false_pos=int((p[reals] >= 0.5).sum()))
    print(T, out[T], flush=True)
json.dump(out, open(os.path.join(HERE, "zeroshot_results.json"), "w"), indent=2)
