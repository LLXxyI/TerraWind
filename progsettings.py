import os
from pathlib import Path
from platform import system, architecture
from inspect import currentframe, getframeinfo
import torch

USE_GPU = True  
MULTI_GPU = True  
ID_GPU_0 =2  
ID_GPU_1 = 1     
LOG_MSG = True  
PRINT_MSG = True
NO_GPU = False
if torch.cuda.device_count() == 0:
    NO_GPU = True
    USE_GPU = False
elif torch.cuda.device_count() == 1 or not(MULTI_GPU):
    MULTI_GPU = False

if USE_GPU:
    torch.backends.cudnn.benchmark = True
    torch.cuda.init()
    torch.cuda.empty_cache()
    t_device = torch.device("cuda:%s" % str(ID_GPU_0))
    torch.cuda.set_device(t_device)
    t_type = torch.float32
else:
    t_device = torch.device("cpu")
    t_type = torch.float32
