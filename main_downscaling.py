import os
import modules.WTA as wt
import numpy as np
import torch
from modules.downscale_uniform import downscale
from progsettings import USE_GPU, MULTI_GPU, ID_GPU_0, ID_GPU_1

# %% User paramaters ############################################################################################################

user_in = dict()
user_in['dem_crop_size'] = [0, 0]  
user_in['dem_ind_upleft'] = [0, 0] 

user_in['resize_use_pytorch'] = True  
user_in['blur_use_pytorch'] = True

model_name = 'FusionCnn'  
n_new_topos = 6
delta_n_layer = 4
n_channel_var = {'1D': [1,1,4] + n_new_topos * [1], 
                 '2Dlr': [1,1,1],   # u,v, z_nwp
                 '2Dhr': [1] + n_new_topos * [1]}  
new_topo_info = {'ind_slope_2Dhr': [1], 'ind_aspect_2Dhr': [2], 
                 'ind_slope_1D': [6], 'ind_aspect_1D': [7],  
                 'delta_n_layer': delta_n_layer}
model_static_info = {'ind_dir_u_1D': 0,
                     'ind_dir_v_1D': 1,
                     'new_topo_info': new_topo_info}
wt_model = wt.WindTopo(n_channel_var, model_name, model_static_info)
wt_model.load_state_dict(torch.load('model_save/WTA.pth'),strict=False)
device_ids = [0, 1, 2, 3]
user_in['wt_model'] = wt_model
torch.backends.cudnn.benchmark = True
downscale(user_in)
