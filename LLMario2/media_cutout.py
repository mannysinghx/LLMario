"""Isolated optional U2-Net foreground worker."""
import sys
import numpy as np
import onnxruntime as ort
from PIL import Image

if __name__=='__main__':
    model,src,out=sys.argv[1:]
    image=Image.open(src).convert('RGBA')
    x=np.asarray(image.convert('RGB').resize((320,320),Image.Resampling.LANCZOS),dtype=np.float32)
    x=(x/max(x.max(),1)-[.485,.456,.406])/[.229,.224,.225]
    net=ort.InferenceSession(model,providers=['CPUExecutionProvider'])
    mask=net.run(None,{net.get_inputs()[0].name:x.transpose(2,0,1)[None].astype(np.float32)})[0][0,0]
    alpha=(mask-mask.min())/max(float(np.ptp(mask)),1e-6)
    image.putalpha(Image.fromarray((255*alpha).astype('uint8')).resize(image.size,Image.Resampling.LANCZOS))
    image.save(out)
