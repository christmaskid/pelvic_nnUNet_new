import os, sys
import nibabel as nib
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

def scatter_data(mask, color='red', legendname='prediction', n_sample=10000):
    pts = np.argwhere(mask>0)
    if pts.shape[0] > n_sample:
            indices = np.random.choice(pts.shape[0], n_sample, replace=False)
            print("indices shape:", indices.shape, flush=True)
            pts = pts[indices]
    print("Scatter data shape:", pts.shape, flush=True)
    return go.Scatter3d(x=pts[:,0], y=pts[:,1], z=pts[:,2], 
            mode='markers', marker=dict(size=1, color=color), 
            showlegend=True, name=legendname)

def main(args):
    pred = nib.load(args[0])
    gt = nib.load(args[1])
    print("Data loaded", flush=True)
    pred = np.asarray(pred.dataobj, dtype=np.uint8)
    gt = np.asarray(gt.dataobj, dtype=np.uint8)
    print("Data converted to numpy arrays", flush=True)
    
    fig = go.Figure()
    fig.add_trace(scatter_data(pred, color='green', legendname='Prediction'))
    fig.add_trace(scatter_data(gt, color='red', legendname='Ground Truth'))
    fig.update_layout(scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z'))
    fig.write_html(args[2])

if __name__=='__main__':
    main(sys.argv[1:])
