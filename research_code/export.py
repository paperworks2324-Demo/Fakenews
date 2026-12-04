import os,sys; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
sys.path.insert(0,"/home/claude/src/MDD_MI_LAPINN")
import keras, numpy as np, tensorflow as tf
import models.attention, models.physics_layer
keras.mixed_precision.set_global_policy("float32")
m=keras.models.load_model("out/mdd_mi_lapinn_v3.keras",compile=False,safe_mode=False)
old_bb=m.get_layer("EfficientNetV2B0_backbone"); head=m.get_layer("LAPINN_head")
base=keras.applications.EfficientNetV2B0(include_top=False,weights=None,input_shape=(224,224,3))
bb=keras.Model(base.input, base.get_layer("top_activation").output)
ow=old_bb.get_weights(); nw=bb.get_weights()
assert len(ow)==len(nw) and all(a.shape==b.shape for a,b in zip(ow,nw))
bb.set_weights([w.astype(np.float32) for w in ow])
inp=keras.Input((224,224,3),name="image"); p,a=head(bb(inp))
f32=keras.Model(inp,{"probability":p,"attention":a})
from PIL import Image
x=np.asarray(Image.open("/home/claude/src/MDD_MI_LAPINN/dataset/raw/fake/9003175_1.png").convert("RGB"),np.float32)[None]
print("keras16",m.predict(x,verbose=0)[0].ravel(),"keras32",f32.predict(x,verbose=0)["probability"].ravel())
f32.export("out/savedmodel",format="tf_saved_model")
