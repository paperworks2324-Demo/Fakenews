"""Export one ONNX: shared EfficientNetV2-B0 backbone + clean head + robust head.
The web page routes: clean image -> clean head, image with preprocessing artefacts -> robust head."""
import os,sys,numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
sys.path.insert(0,'/home/claude/src/MDD_MI_LAPINN')
import keras, tensorflow as tf, models.attention, models.physics_layer
keras.mixed_precision.set_global_policy("float32")
src=open('/home/claude/fakenews/research_code/train_robust.py').read()
ns={}; exec(src[src.index('def build_head'):src.index('head = build_head()')], {'keras':keras,'layers':keras.layers,'PhysicsLayer':models.physics_layer.PhysicsLayer,'models':models}, ns)
mc=keras.models.load_model('out_clean/mdd_mi_lapinn_v3.keras',compile=False,safe_mode=False)
mr=keras.models.load_model('out_robust/mdd_mi_lapinn_v3.keras',compile=False,safe_mode=False)
base=keras.applications.EfficientNetV2B0(include_top=False,weights=None,input_shape=(224,224,3))
bb=keras.Model(base.input,base.get_layer("top_activation").output,name="backbone")
w_old=mc.get_layer("EfficientNetV2B0_backbone").get_weights(); bb.set_weights([w.astype(np.float32) for w in w_old])
# both models were trained on the same frozen backbone: verify
assert all(np.array_equal(a,b) for a,b in zip(w_old, mr.get_layer("EfficientNetV2B0_backbone").get_weights()))
def clone_head(src_model,name):
    h=ns['build_head'](); h.set_weights(src_model.get_layer("LAPINN_head").get_weights())
    return keras.Model(h.input,h.output,name=name)
hc=clone_head(mc,"head_clean"); hr=clone_head(mr,"head_robust")
inp=keras.Input((224,224,3),name="image"); f=bb(inp); pc,ac=hc(f); pr,ar=hr(f)
dual=keras.Model(inp,{"prob_clean":pc,"att_clean":ac,"prob_robust":pr,"att_robust":ar})
from PIL import Image
x=np.asarray(Image.open('/home/claude/src/MDD_MI_LAPINN/dataset/processed/real/9013941_1.png').convert('RGB').resize((224,224)),np.float32)[None]
o=dual.predict(x,verbose=0); print('damaged real 9013941_1 -> clean head %.3f robust head %.3f'%(o['prob_clean'].ravel()[0],o['prob_robust'].ravel()[0]))
dual.export("out_robust/dual_savedmodel",format="tf_saved_model")
