"""Stage-2 training of MDD-MI-LAPINN: fine-tune the top of the EfficientNetV2-B0 backbone
together with the CBAM + Physics + dense head, starting from the stage-1 (frozen-backbone) model.
Same patient-level split as stage 1 (split.json), so test patients stay unseen."""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from PIL import Image
SRC, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, SRC)
import keras, tensorflow as tf
import models.attention, models.physics_layer
keras.mixed_precision.set_global_policy("float32")
tf.random.set_seed(42); np.random.seed(42)
raw = os.path.join(SRC, "dataset", "raw")
split = json.load(open(os.path.join(OUT, "split.json")))
def load(lst):
    X = np.stack([np.asarray(Image.open(os.path.join(raw, p)).convert("RGB").resize((224, 224)), np.float32) for p, _ in lst])
    return X, np.array([b for _, b in lst], np.float32)
Xtr, ytr = load(split["train"]); Xva, yva = load(split["val"]); Xte, yte = load(split["test"])

# ---- rebuild float32 model from stage-1 weights ----
m = keras.models.load_model(os.path.join(OUT, "mdd_mi_lapinn_v3.keras"), compile=False, safe_mode=False)
old_bb = m.get_layer("EfficientNetV2B0_backbone"); head = m.get_layer("LAPINN_head")
base = keras.applications.EfficientNetV2B0(include_top=False, weights=None, input_shape=(224, 224, 3))
bb = keras.Model(base.input, base.get_layer("top_activation").output, name="backbone")
bb.set_weights([w.astype(np.float32) for w in old_bb.get_weights()])
# unfreeze block6 + top conv; keep BatchNorm frozen (small data)
unfreeze = False
for l in bb.layers:
    if l.name.startswith("block6a"): unfreeze = True
    l.trainable = unfreeze and not isinstance(l, keras.layers.BatchNormalization)
head.trainable = True
for l in head.layers:
    if isinstance(l, keras.layers.BatchNormalization): l.trainable = False
print("trainable backbone layers:", sum(l.trainable for l in bb.layers), "/", len(bb.layers))

aug = keras.Sequential([keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(0.02, fill_mode="reflect"),
                        keras.layers.RandomTranslation(0.03, 0.03, fill_mode="reflect")])
inp = keras.Input((224, 224, 3), name="image")
p, a = head(bb(inp, training=False))
full = keras.Model(inp, {"probability": p, "attention": a})
trainer = keras.Model(inp, head(bb(aug(inp)))[0])
trainer.compile(optimizer=keras.optimizers.Adam(3e-5), loss="binary_crossentropy",
                metrics=["accuracy", keras.metrics.AUC(name="auc")])
ckpt = os.path.join(OUT, "ft_best.weights.h5")
cb = [keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True, save_weights_only=True),
      keras.callbacks.EarlyStopping("val_auc", mode="max", patience=6, restore_best_weights=True),
      keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=3),
      keras.callbacks.CSVLogger(os.path.join(OUT, "ft_history.csv"))]
t0 = time.time()
trainer.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=int(sys.argv[3]) if len(sys.argv) > 3 else 25, batch_size=16, verbose=2, callbacks=cb)
print("train time %.0fs" % (time.time() - t0))

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef, confusion_matrix
res = {}
for name, X, y in [("val", Xva, yva), ("test", Xte, yte)]:
    pr = full.predict(X, batch_size=32, verbose=0)["probability"].ravel(); yh = (pr >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh).ravel()
    res[name] = dict(accuracy=accuracy_score(y, yh), precision=precision_score(y, yh), recall=recall_score(y, yh), specificity=tn / (tn + fp),
                     f1=f1_score(y, yh), auc=roc_auc_score(y, pr), mcc=matthews_corrcoef(y, yh), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    np.save(os.path.join(OUT, f"ft_{name}_scores.npy"), pr)
    print(name, {k: round(float(v), 4) for k, v in res[name].items()})
json.dump({k: {a: float(b) for a, b in v.items()} for k, v in res.items()}, open(os.path.join(OUT, "ft_metrics.json"), "w"), indent=2)
full.export(os.path.join(OUT, "ft_savedmodel"), format="tf_saved_model")
print("DONE")
