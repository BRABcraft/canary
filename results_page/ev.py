import sys,json,cv2,numpy as np; sys.path.insert(0,"canary"); from canary.detect import RFDETRDetector,ALIASES; from canary.site import SiteConfig,point_in_polygon
R="canary_results/dataset/final/test"; co=json.load(open(R+"/_annotations.coco.json")); out={}
for nm,w in(("before",None),("after","canary_results/models/final.pth")):
    d=RFDETRDetector("nano",w,.4); tp=fp=fn=0; small=[0,0]
    for im in co["images"]:
        a=np.array([[x["bbox"][0],x["bbox"][1],x["bbox"][0]+x["bbox"][2],x["bbox"][1]+x["bbox"][3]] for x in co["annotations"] if x["image_id"]==im["id"]]).reshape(-1,4)
        r=d(cv2.imread(R+"/"+im["file_name"])); o=np.argsort(-r.conf); p=r.xyxy[o]; k=[]
        for b in p:  # one box per vehicle
            if all(iou<.6 for iou in [(lambda i:i/((b[2]-b[0])*(b[3]-b[1])+(q[2]-q[0])*(q[3]-q[1])-i))(max(0,min(b[2],q[2])-max(b[0],q[0]))*max(0,min(b[3],q[3])-max(b[1],q[1]))) for q in k]): k.append(b)
        used=set()
        for b in k:
            best=(.5,None)
            for j,q in enumerate(a):
                i=max(0,min(b[2],q[2])-max(b[0],q[0]))*max(0,min(b[3],q[3])-max(b[1],q[1])); u=i/((b[2]-b[0])*(b[3]-b[1])+(q[2]-q[0])*(q[3]-q[1])-i)
                if j not in used and u>=best[0]: best=(u,j)
            if best[1] is None: fp+=1
            else: used.add(best[1]); tp+=1
        fn+=len(a)-len(used)
    out[nm]=dict(tp=tp,fp=fp,fn=fn,prec=tp/(tp+fp),rec=tp/(tp+fn))
json.dump(out,open(sys.argv[1]+"/acc.json","w")); print(out,len(co["images"]))
