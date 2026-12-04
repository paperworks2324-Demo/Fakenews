import json, numpy as np, onnxruntime as ort, os, shutil
from PIL import Image
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef
raw="/home/claude/src/MDD_MI_LAPINN/dataset/raw"
split=json.load(open("out/split.json")); s=ort.InferenceSession("out/mdd_mi_lapinn.onnx")
def run(paths):
    P=[]
    for i in range(0,len(paths),16):
        x=np.stack([np.asarray(Image.open(os.path.join(raw,p)).convert("RGB").resize((224,224)),np.float32) for p in paths[i:i+16]])
        P.append(s.run(["probability"],{"image":x})[0].ravel())
    return np.concatenate(P)
out={"split":{k:{"images":len(v),"real":sum(1 for _,b in v if b==0),"fake":sum(1 for _,b in v if b==1),
       "patients":len(set(os.path.basename(p).split('_')[0] for p,_ in v))} for k,v in split.items()}}
for k in ["val","test"]:
    paths=[p for p,_ in split[k]]; y=np.array([b for _,b in split[k]]); pr=run(paths); yh=(pr>=0.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,yh).ravel(); fpr,tpr,_=roc_curve(y,pr)
    out[k]=dict(accuracy=accuracy_score(y,yh),precision=precision_score(y,yh),recall=recall_score(y,yh),specificity=tn/(tn+fp),
        f1=f1_score(y,yh),auc=roc_auc_score(y,pr),mcc=matthews_corrcoef(y,yh),cm=[[int(tn),int(fp)],[int(fn),int(tp)]],
        roc=[[round(float(a),4),round(float(b),4)] for a,b in zip(fpr,tpr)])
    out[k]={a:(float(b) if not isinstance(b,list) else b) for a,b in out[k].items()}
    print(k,{a:round(b,4) for a,b in out[k].items() if not isinstance(b,list)},out[k]["cm"])
    if k=="test":
        rows=sorted(zip(paths,y,pr),key=lambda r:r[2])
        reals=[r for r in rows if r[1]==0][::max(1,len([r for r in rows if r[1]==0])//6)][:6]
        fakes=[r for r in rows if r[1]==1 and r[2]>0.5]; fakes=fakes[::max(1,len(fakes)//6)][:6]
        miss=[r for r in rows if r[1]==1 and r[2]<0.5][:1]
        samples=[]
        for p,lab,sc in reals+fakes+miss:
            name=("real_" if lab==0 else "fake_")+os.path.basename(p)
            shutil.copy(os.path.join(raw,p),"site/samples/"+name); samples.append({"file":name,"label":"Real" if lab==0 else "Fake"})
        out["samples"]=samples
h=json.load(open("out/history.json")); out["history"]={k:[round(v,4) for v in h[k]] for k in ["accuracy","val_accuracy","loss","val_loss","auc","val_auc"]}
json.dump(out,open("site/data/results.json","w"))
shutil.copy("out/mdd_mi_lapinn.onnx","site/model/")
print(len(out["samples"]),"samples")
