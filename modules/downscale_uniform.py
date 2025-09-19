import dgl
import os
import numpy as np
import torch
import modules.AdaptNet as AN
import modules.WTA as wt
import modules.functions as wt_func
from progsettings import  USE_GPU, MULTI_GPU
from modules.GraphNet import SAGE
import torch.nn as nn
import warnings

# 忽略所有警告
warnings.filterwarnings("ignore")

def downscale(user_in):
    wt_model = user_in['wt_model']
    GraphNet = SAGE(in_feats=31,hid_feats=64,out_feats=128)
    GraphNet.load_state_dict(torch.load('model_save/Graphnet.pth'),strict=False)
    AdaptNet = AN.adaptNet()
    AdaptNet.load_state_dict(torch.load('model_save/AdaptNet.pth'),strict=False)
    ##测试阶段
    wt_model.eval()
    GraphNet.eval()
    AdaptNet.eval()
    with torch.no_grad():
        x = {'1D': None, '2Dlr': None, '2Dhr_full': None}
        x['1D'] = torch.rand(1, 8, 1, 1)
        x['2Dlr'] = torch.rand(1, 3, 113, 113)
        x['2Dhr_full'] = torch.rand(1, 3, 199, 199)
        y = torch.rand(1, 2, 1, 1)
        wind_diff = torch.rand(1, 2, 113, 113)
        test_loss,y_hat = wt_model.test(x, y,wind_diff)
        print(y_hat)
        features = torch.rand(10, 31)
        d_sample_graph = dgl.rand_graph(10, 10)
        f_sample_graph = dgl.rand_graph(10, 10)
        graphnet_output = GraphNet(d_sample_graph,f_sample_graph,features)
        print(graphnet_output)

        y_hat, graphnet_output = y_hat.to("cpu"), graphnet_output[:1,:].to("cpu")
        example_d_degree = torch.rand(1, 1)
        example_f_degree = torch.rand(1, 1)
        new_topo = torch.rand(1, 6)
        _,final_y = AdaptNet.predict(x,y_hat,graphnet_output,y,example_d_degree,example_f_degree,new_topo)
        print(final_y)

                                                