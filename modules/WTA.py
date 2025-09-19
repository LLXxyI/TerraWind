import torch
import torch.nn as nn
from numpy import float32 as np_f32
# Project modules
from progsettings import t_device, t_type, MULTI_GPU, USE_GPU, ID_GPU_0, ID_GPU_1
from torch.nn.modules.module import Module
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
import torchvision

torch.pi = torch.acos(torch.zeros(1)).item() * 2 


def weights_init(wt_model):
    """"Randomly initializes model parameters with Xavier method"""
    if isinstance(wt_model, nn.Conv2d):
        nn.init.xavier_uniform_(wt_model.weight.data, gain=1)
    if isinstance(wt_model, nn.Linear):
        nn.init.xavier_uniform_(wt_model.weight.data, gain=1)


class _Loss(Module):

    """Class copied from Pytorch needed for the class CustomLoss"""

    def __init__(self, size_average=None, reduce=None, reduction='mean'):
        super(_Loss, self).__init__()
        if size_average is not None or reduce is not None:
            self.reduction = nn.functional._Reduction.legacy_get_string(size_average, reduce)
        else:
            self.reduction = reduction


def customloss(input, target,tau, size_average=None, reduce=None, reduction='mean'):
    """Loss function designed for Wind-Topo

    "input" is a (n_sample, 2) pytorch tensor and contains predicted u and v values (standardized)
    "target" is a (n_sample, 2) pytorch tensor and contains the real (observed) u and v values (standardized)
    keyword arguments are copied from pytorch
    """

    # Copied from pytorch
    if size_average is not None or reduce is not None:
        reduction = nn.functional._Reduction.legacy_get_enum(size_average, reduce)
    else:
        reduction = nn.functional._Reduction.get_enum(reduction)
    alpha = 0.75
    gamma=2
    vel_target = torch.sqrt(torch.sum(target**2, 1, keepdim=True))
    vel_input = torch.sqrt(torch.sum(input**2, 1, keepdim=True))
    direction_target = torch.atan2(target[:, 1], target[:, 0]) 
    direction_input = torch.atan2(input[:, 1], input[:, 0]) 
    dir_err =  torch.abs(direction_input - direction_target ) 
    dir_err = torch.sqrt(dir_err * dir_err + 1e-3)
    # Compute the absolute error adjusted by beta
    speed_abs_err = torch.abs(vel_input - vel_target )
    abs_err = speed_abs_err
    abs_err = torch.sqrt(abs_err * abs_err + 1e-3)
    # 计算平方误差
    squared_err = (vel_input - vel_target) ** 2
    abs_err = torch.where(speed_abs_err < 0.2, squared_err, abs_err)
    err = torch.sum( abs_err, 1)
    L = err * tau
    ind_neg = (vel_input - vel_target) < 0
    ind_neg = ind_neg[:, 0]
    L[ind_neg] = err[ind_neg] * (1 - tau)
    L = L * 0.95 + dir_err * 0.05 
    L = torch.mean(L)

    return L
class AdaptLOSS(nn.Module):
    def __init__(self):
        super(AdaptLOSS, self).__init__()
        # 初始化两个权重参数，一个用于速度误差，一个用于方向误差
        self.params = nn.Parameter(torch.ones(2, requires_grad=True))

    def forward(self, input, target, tau, reduction='mean'):
        vel_target = torch.sqrt(torch.sum(target**2, 1, keepdim=True))
        vel_input = torch.sqrt(torch.sum(input**2, 1, keepdim=True))
        direction_target = torch.atan2(target[:, 1], target[:, 0]) 
        direction_input = torch.atan2(input[:, 1], input[:, 0]) 
        dir_err =  torch.abs(direction_input - direction_target ) 
        dir_err = torch.sqrt(dir_err * dir_err + 1e-3)
        # Compute the absolute error adjusted by beta
        speed_abs_err = torch.abs(vel_input - vel_target )
        abs_err = speed_abs_err
        abs_err = torch.sqrt(abs_err * abs_err + 1e-3)
        # 计算平方误差
        squared_err = (vel_input - vel_target) ** 2
        abs_err = torch.where(speed_abs_err < 0.4, squared_err, abs_err)
        err = torch.sum( abs_err, 1)
        L = err * tau
        ind_neg = (vel_input - vel_target) < 0
        ind_neg = ind_neg[:, 0]
        L[ind_neg] = err[ind_neg] * (1 - tau)
        # 计算权重：对于偏离平均值较远的样本赋予更高的权重
        L = (0.5 / (self.params[0] ** 2) * L + torch.log(1 + self.params[0] ** 2)) + ( 0.5 / (self.params[1] ** 2) * dir_err + torch.log(1 + self.params[1] ** 2))
        L = torch.mean(L)
        return L


class CustomLoss(_Loss):

    """Class for the custom loss function of Wind-Topo, copied from pytorch"""

    def __init__(self, size_average=None, reduce=None, reduction='mean'):
        super(CustomLoss, self).__init__(size_average, reduce, reduction)
        if USE_GPU:
            self.to(t_device)

    def forward(self, input, target,tau):
        return customloss(input, target,tau, reduction=self.reduction)

# %% Building blocks


def linear_block(n_input):
    """Used for a multilinear regression model instead of Wind-Topo"""

    return nn.Linear(n_input, 1)


def mlp_block(n_input):
    """Used for a simple neural network model instead of Wind-Topo"""

    return nn.Sequential(
        nn.Linear(n_input, 32),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(16, 8),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(8, 4),
        nn.SiLU(),
        nn.Linear(4, 1))

# Tip: out_sz = (in_sz + 2*pad - f_sz )/stride + 1 for conv
#      out_sz = (in_sz + 2*pad - (f_sz-1)*dilation  - 1)/stride + 1 for pooling


def conv_lr_full_block(n_channel_in, n_channel_out, device):
    return nn.Sequential(
        torchvision.ops.Conv2dNormActivation(n_channel_in, 8, kernel_size=3, stride=1, padding=0,activation_layer=torch.nn.SiLU,bias=False),
        nn.AdaptiveAvgPool2d(81),
        nn.Dropout2d(0.2, inplace=False),
        torchvision.ops.Conv2dNormActivation(8, 16, kernel_size=3, stride=1, padding=0,
                                             activation_layer=torch.nn.SiLU,bias=False),
        nn.AdaptiveAvgPool2d(54),
        nn.Dropout2d(0.2, inplace=False),
        torchvision.ops.Conv2dNormActivation(16, n_channel_out, kernel_size=3, stride=1, padding=1,activation_layer=torch.nn.SiLU,bias=False),
        ChannelAttention(n_channel_out,1)
    ).to(device)

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(in_channels // reduction_ratio, in_channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class WindAttention(nn.Module):
    def __init__(self):
        super(WindAttention, self).__init__()
        self.conv = nn.Conv2d(2,1,kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input,wind_diff):
        wind_diff = wind_diff.to(input.device)
        # max_in, _ = torch.max(input, dim=1, keepdim=True)
        # avg_in = torch.mean(input, dim=1, keepdim=True)
        # x = torch.cat((wind_diff_mean,wind_diff_max),dim=1)
        x = self.sigmoid(self.conv(wind_diff))
        wind_diff_mean = nn.AdaptiveAvgPool2d(input.shape[-1])(x)
        wind_diff_max = nn.AdaptiveMaxPool2d(input.shape[-1])(x)
        x = wind_diff_mean + wind_diff_max
        return input*x






class MSFlayer(nn.Module):
    def __init__(self, in_channels, out_channels,device):
        super(MSFlayer, self).__init__()
        self.device = device
        self.conv_1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1,bias=False).to(device)
        self.conv_2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=2, dilation=2,bias=False).to(device)
        self.conv_3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=3, dilation=3,bias=False).to(device)
        self.conv_fusion = nn.Conv2d(out_channels*3, out_channels, kernel_size=1, padding=0, stride=1,bias=False).to(device)
        self.silu = nn.SiLU().to(device)
        self.bn1 = nn.BatchNorm2d(out_channels).to(device)
        self.bn2 = nn.BatchNorm2d(out_channels).to(device)
        self.bn3 = nn.BatchNorm2d(out_channels).to(device)
        self.bn_fusion = nn.BatchNorm2d(out_channels).to(device)
        self.channel_attention = ChannelAttention(out_channels, 1).to(device)
        self.drop = nn.Dropout2d(0.2, inplace=False).to(device)
        self.conv1_1 = nn.Conv2d(in_channels,out_channels,kernel_size=1).to(device)
        self.WindAttention = WindAttention().to(device)
    def forward(self, x,wind_diff):
        x = x.to(self.device)
        wind_diff = wind_diff.to(self.device)
        conv_1_out = self.drop(self.bn1(self.silu(self.conv_1(x))))
        conv_2_out = self.drop(self.bn2(self.silu(self.conv_2(x))))
        conv_3_out = self.drop(self.bn3(self.silu(self.conv_3(x))))
        conv_out = torch.cat((conv_1_out, conv_2_out, conv_3_out), 1)
        output = self.bn_fusion(self.silu(self.conv_fusion(conv_out)))
        output = self.WindAttention(output,wind_diff)
        output = self.channel_attention(output)
        x = self.conv1_1(x)
        return output+x


class conv_hr_full_block(nn.Module):
    def __init__(self, n_channel_in, n_channel_out, device):

        super(conv_hr_full_block, self).__init__()
        self.n_channel_in = n_channel_in
        self.n_channel_out = n_channel_out
        self.device = device
        self.conv1_1 = nn.Conv2d(16,self.n_channel_out,kernel_size=1,stride=1,padding=0).to(self.device)
        self.conv0 = torchvision.ops.Conv2dNormActivation(n_channel_in, 16, kernel_size=3, stride=1, padding=0,activation_layer=torch.nn.SiLU,bias=False).to(self.device)
        self.avg0 = nn.AvgPool2d(kernel_size=3, stride=1, padding=1).to(self.device)  # 75*75 to 37*37
        self.conv1 = torchvision.ops.Conv2dNormActivation(16, 32, kernel_size=3, stride=1, padding=0,activation_layer=torch.nn.SiLU,bias=False).to(self.device)
        self.avg1 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1).to(self.device)  # 35*35 to 17*17
        self.conv2 = torchvision.ops.Conv2dNormActivation(32, self.n_channel_out, kernel_size=3, stride=1, padding=0,activation_layer=torch.nn.SiLU,bias=False).to(self.device)
        self.silu = nn.SiLU().to(self.device)
        self.channel_attention = ChannelAttention(self.n_channel_out, 1).to(self.device)
        self.drop = nn.Dropout2d(0.2, inplace=False)
        self.WindAttention  = WindAttention().to(self.device)
    def forward(self, input, u, v,wind_diff):
        input,wind_diff = input.to(self.device),wind_diff.to(self.device)
        a0 = self.conv0(input)
        i_row0, i_col0 = int(round(0.5 * (a0.shape[2] - 1))), int(round(0.5 * (a0.shape[3] - 1)))
        y0_out = a0[:, :, i_row0, i_col0]
        a0 = self.drop(a0)
        y0 = self.avg0(a0)
        a1 = self.conv1(y0)
        i_row1, i_col1 = int(round(0.5 * (a1.shape[2] - 1))), int(round(0.5 * (a1.shape[3] - 1)))
        y1_out = a1[:, :, i_row1, i_col1]
        a1 = self.drop(a1)
        y1 = self.avg1(a1)
        a2 = self.conv2(y1)
        a3 = nn.AdaptiveAvgPool2d(54)(a2)
        # 使用自适应平均池化调整输入的尺寸以匹配输出
        residual_connection = nn.AdaptiveAvgPool2d(54)(self.conv1_1(a0))
        # 添加残差连接
        output = a3 + residual_connection
        output = self.WindAttention(output,wind_diff)
        a3 = self.channel_attention(output)
        return (a3, torch.cat((y0_out, y1_out), 1))


class conv_hr_zoom_block(conv_hr_full_block):
    pass


class conv_fusion_full_block(nn.Module):
    def __init__(self, n_channel_in, n_channel_out, device):

        super(conv_fusion_full_block, self).__init__()

        self.n_channel_in = n_channel_in
        self.n_channel_out = n_channel_out
        self.device = device

        self.conv_bn0 = MSFlayer(n_channel_in, 64,device)
        self.avgpool1 = nn.AdaptiveAvgPool2d(27).to(self.device)
        self.conv_bn1 = MSFlayer(64, 128,device)
        self.avgpool2 = nn.AdaptiveAvgPool2d(13).to(self.device)
        self.conv_bn2 = MSFlayer(128, 256,device)
        self.avgpool3 = nn.AdaptiveAvgPool2d(6).to(self.device)
        self.conv_bn3 = MSFlayer(256, n_channel_out,device)
        self.avgpool4 = nn.AdaptiveAvgPool2d(1).to(self.device)
        self.channel_attention = ChannelAttention(self.n_channel_out, 1).to(self.device)
        self.adjust_conv = nn.Conv2d(64,512,kernel_size=1,padding=0,stride=1).to(self.device)
    def forward(self, input,wind_diff):
        input,wind_diff = input.to(self.device),wind_diff.to(self.device)
        # Extract central values
        i_row, i_col = int(round(0.5 * (input.shape[2] - 1))), int(round(0.5 * (input.shape[3] - 1)))
        yinput_out = input[:, :, i_row, i_col]
        y0 = self.conv_bn0(input,wind_diff)
        # Extract central values
        i_row0, i_col0 = int(round(0.5 * (y0.shape[2] - 1))), int(round(0.5 * (y0.shape[3] - 1)))
        y0_out = y0[:, :, i_row0, i_col0]
        y0 = self.avgpool1(y0)
        a1 = self.conv_bn1(y0,wind_diff)
        # Extract central values
        i_row1, i_col1 = int(round(0.5 * (a1.shape[2] - 1))), int(round(0.5 * (a1.shape[3] - 1)))
        y1_out = a1[:, :, i_row1, i_col1]
        y1 = self.avgpool2(a1)
        y2 = self.conv_bn2(y1,wind_diff)
        # Extract central values
        i_row2, i_col2 = int(round(0.5 * (y2.shape[2] - 1))), int(round(0.5 * (y2.shape[3] - 1)))
        y2_out = y2[:, :, i_row2, i_col2]
        y2 = self.avgpool3(y2)
        y3 = self.conv_bn3(y2,wind_diff)
        y3 = self.avgpool4(y3)
        # y3 = self.spatial_attention(y3)
        # 使用自适应平均池化调整输入的尺寸以匹配输出
        residual_connection = self.adjust_conv(y0)
        residual_connection = nn.AdaptiveAvgPool2d(y3.size()[2:])(residual_connection)
        # 添加残差连接
        output = y3 + residual_connection
        y3 = self.channel_attention(output)
        y3 = y3[:, :, 0, 0]  # Removes last 2 dims (1x1). Required for input to fully connected layers
        return (y3, torch.cat((yinput_out, y0_out, y1_out, y2_out), 1))




def fc_full_block(n_input, device):
    """Fully connected NN block on the flattened outputs of the fusion CNN (full)"""

    return nn.Sequential(
        nn.Linear(n_input, 512),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(n_input, 256),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 128),
        nn.SiLU()).to(device)


def fc_zoom_block(n_input, device):
    """Fully connected NN block on the flattened outputs of the fusion CNN (zoom)"""

    return fc_full_block(n_input, device)


def fc_final_block(n_input, device):
    """Fully connected NN block on the aggregated outputs of the above FCNNs, pointwise and central data"""

    return nn.Sequential(
        nn.Linear(n_input, 512),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 128),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 32),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(32, 8),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(8, 1)).to(device)

# %% Architecture


class WindTopo(nn.Module):


    def __init__(self, n_channel_var, model_type, model_static_info):
        super(WindTopo, self).__init__()

        # Info needed to create the architecture
        self.n_input_1D = sum(n_channel_var['1D'])
        self.n_var_2Dlr = len(n_channel_var['2Dlr'])
        self.n_channel_var_2Dlr = n_channel_var['2Dlr']
        self.n_var_2Dhr = len(n_channel_var['2Dhr'])
        self.n_channel_var_2Dhr = n_channel_var['2Dhr']
        self.model_type = model_type
        self.ind_dir_u_1D = model_static_info['ind_dir_u_1D']
        self.ind_dir_v_1D = model_static_info['ind_dir_v_1D']
        self.new_topo_info = model_static_info['new_topo_info']
        self.scaler = GradScaler()
        tmp = [[], [0], []]
        for i in range(self.n_var_2Dhr):
            tmp[0].append(i)   # Index of convnet
            tmp[1].append(tmp[1][-1] + self.n_channel_var_2Dhr[i])  # Start index in x['2Dr']
            tmp[2].append(tmp[1][-1])  # Stop index
        tmp[1].pop(-1)
        self.ind_2Dhr_treat = [[tmp[0][i], tmp[1][i], tmp[2][i]] for i in range(len(tmp[0]))]
        tmp = [[], [0], []]
        for i in range(self.n_var_2Dlr):
            tmp[0].append(i)   # Index of convnet
            tmp[1].append(tmp[1][-1] + self.n_channel_var_2Dlr[i])  # Start index in x['2Dlr']
            tmp[2].append(tmp[1][-1])  # Stop index
        tmp[1].pop(-1)
        self.ind_2Dlr_treat = [[tmp[0][i], tmp[1][i], tmp[2][i]] for i in range(len(tmp[0]))]

        # Set devices
        self.devices = [0, 0]
        if USE_GPU:
            if MULTI_GPU:
                self.devices[0] = torch.device("cuda:%s" % int(ID_GPU_0))
                self.devices[1] = torch.device("cuda:%s" % int(ID_GPU_1))
            else:
                self.devices[0] = torch.device("cuda:0")
                self.devices[1] = torch.device("cuda:0")
        else:
            self.devices = [torch.device("cpu") for _ in range(len(self.devices))]
        if self.model_type == 'Linear':
            blocks = self.init_Linear()
        elif self.model_type == 'ParMlp':
            blocks = self.init_ParMlp()
        elif self.model_type == 'FusionCnn':
            blocks = self.init_FusionCnn()
        else:
            raise NameError('Wrong model type')
        for block_name, block in blocks.items():
            dev = self.devices[int(block_name[-1])]
            if str(type(block)) == "<class 'torch.nn.modules.container.ModuleList'>":
                block = nn.ModuleList([b.to(dev) for b in block])
            else:
                block = block.to(dev)
            setattr(self, block_name, block)

    def forward(self, x,wind_diff):
        yhat = dict()  # Currently each prediction is (u,v) for 1 location. But could evolve, so a dict() for future '2Dhr'
        if self.model_type in ['Linear', 'ParMlp']:
            yhat['1D'] = self.forward_Linear_ParMlp(x)
        elif self.model_type == 'FusionCnn':
            yhat['1D'] = self.forward_FusionCnn(x,wind_diff)
        else:
            raise NameError('Wrong model type')
        if yhat['1D'].ndim == 1:  # When only 1 example in the batch
            yhat['1D'] = yhat['1D'][None, :]
        yhat['1D'] = yhat['1D'][:, :, None, None]
        return yhat

    def update(self, optimizer, criterion, x, y,wind_diff):

        y = y[:, :, 0, 0].to(device=self.devices[0], dtype=t_type)
        yhat = self.forward(x,wind_diff)
        yhat = yhat['1D'][:, :, 0, 0].to(device=self.devices[0], dtype=t_type)
        loss = criterion(yhat, y,0.4)
        return loss,yhat
    def test(self,   x, y,wind_diff):
        # For loss function, y and yhat must be 2D. So, removes last 2 singleton dims
        y = y[:, :, 0, 0].to(device=self.devices[0], dtype=t_type)
        
        with torch.no_grad():  # Disable gradient computation during evaluation
            yhat = self.forward(x,wind_diff)
            yhat = yhat['1D'][:, :, 0, 0].to(device=self.devices[0], dtype=t_type)
            loss = torch.nn.MSELoss()(yhat, y)

        return loss,yhat
    
    def predict(self, x, is_split, ind_2Dhr_treat, outputs_conv_hr_pre):
        with torch.no_grad():
            if is_split & (self.model_type == 'FusionCnn'):  # Split version available for FusionCnn only
                yhat = self.forward_split(x, ind_2Dhr_treat, outputs_conv_hr_pre)
            else:
                yhat = self.forward(x)
            yhat['1D'] = yhat['1D'].to(torch.device("cpu")).numpy()

        return yhat

    # %% Simple pointwise models
    def init_Linear(self):
        blocks = dict()
        blocks['fc_0'] = linear_block(self.n_input_1D)
        blocks['fc_1'] = linear_block(self.n_input_1D)
        return blocks

    def init_ParMlp(self):
        """Building blocks of the simple neural network model (MLP)"""

        blocks = dict()
        blocks['fc_0'] = mlp_block(self.n_input_1D)
        blocks['fc_1'] = mlp_block(self.n_input_1D)
        return blocks

    def forward_Linear_ParMlp(self, x):
        """forward specific to multilinear regression model and neural network (MLP)
        "x": dict with only '1D' key containing a pytorch tensor (n_samples, n_layers, 1, 1)

        returns "yhat": model predictions u and v: same as x but size (n_samples, 2, 1, 1)
        """

        x_1D_0 = torch.tensor(x['1D'], device=self.devices[0], dtype=t_type)
        u_0, v_0 = x_1D_0[:, [self.ind_dir_u_1D], :, :], x_1D_0[:, [self.ind_dir_v_1D], :, :]

        new_topo = self.compute_topo(x_1D_0, u_0, v_0)
        x_1D_0 = self.torch_delete_4D(x_1D_0, self.new_topo_info['ind_slope_1D'] + self.new_topo_info['ind_aspect_1D'])
        x_1D_0 = torch.cat((x_1D_0, new_topo), 1)

        x_1D_1 = x_1D_0
        if self.devices[1] != self.devices[0]:
            x_1D_1 = x_1D_1.to(self.devices[1], non_blocking=True, copy=False)

        u = self.fc_0(x_1D_0.squeeze())
        v = self.fc_1(x_1D_1.squeeze())
        if self.devices[1] != self.devices[0]:
            v = v.to(self.devices[0], non_blocking=True, copy=False)

        yhat = torch.cat((u, v), 1)
        return yhat

    # %% Wind-Topo

    def init_FusionCnn(self):
        """Initialization specific to the architecture FusionCnn. Parameters needed for the architecture are defined here.

        Returns "blocks": a dict containing all the building blocks (CNN, FCNN) for branch 0 and 1
        """

        blocks = dict()
        # Manual parameters defining the architecture
        self.res_lr = 10  # m
        self.res_hr = 10
        self.size_in_lr = [113, 113]  # pixel
        self.size_ori_hr = [199, 199]
        self.size_in_hr_full = [199, 199]
        self.n_channel_out_lr_full = 32
        self.n_channel_out_hr_full = 64
        self.n_flat_out_fusion_full = 1
        self.n_channel_out_fusion_full = 512
        self.n_out_fc_full = 128

        # Parameters computed from values above
        self.n_channel_ctr_hr_full = int((0.25 + 0.5) * self.n_channel_out_hr_full * self.n_var_2Dhr)
        self.n_channel_in_fusion_full = self.n_var_2Dlr * self.n_channel_out_lr_full + \
            self.n_var_2Dhr * self.n_channel_out_hr_full
        self.n_input_fc_full = self.n_channel_out_fusion_full * self.n_flat_out_fusion_full
        self.n_input_fc_final = self.n_input_1D + self.n_channel_ctr_hr_full + self.n_out_fc_full + \
            int(self.n_channel_out_fusion_full * (0.5 + 0.25 + 0.125) + self.n_channel_in_fusion_full)
        # Create each block in the architecture
        for s in ['0', '1']:
            dev = self.devices[int(s)]
            blocks['list_conv_lr_full_' + s] = nn.ModuleList([conv_lr_full_block(n, self.n_channel_out_lr_full, dev)
                                                              for n in self.n_channel_var_2Dlr])
            blocks['list_conv_hr_full_' + s] = nn.ModuleList([conv_hr_full_block(n, self.n_channel_out_hr_full, dev)
                                                              for n in self.n_channel_var_2Dhr])
            blocks['conv_fusion_full_' + s] = conv_fusion_full_block(self.n_channel_in_fusion_full,
                                                                     self.n_channel_out_fusion_full, dev)
            blocks['fc_full_' + s] = fc_full_block(self.n_input_fc_full, dev)
            blocks['fc_final_' + s] = fc_final_block(self.n_input_fc_final, dev)

        return blocks

    def forward_FusionCnn(self, x,wind_diff):
        """ forward specific to FusionCnn architecture.

        "x" is the same as the argument of forward()

        Returns "yhat": model predictions, same as foward()
        """

        self.check_inputs(x)

        # Extracting u and v values used for wind direction
        u, v = x['1D'][:, [self.ind_dir_u_1D], :, :], x['1D'][:, [self.ind_dir_v_1D], :, :]

        # Convolutions on HR data
        outputs_conv_hr = self.forward_conv_hr_only(x,x['2Dhr_full'], self.ind_2Dhr_treat, u, v,wind_diff)

        # Prediction
        yhat = self.forward_rest(outputs_conv_hr, x['2Dlr'], x['1D'],wind_diff)

        return yhat

    def check_inputs(self, x):
        """Performs a sanity check on the model inputs "x": type, nb of dims, nb of layers, nb of pixels"""

        sz = x['1D'].shape
        n = self.new_topo_info['delta_n_layer']
        assert((len(sz) == 4) & (x['1D'].dtype == torch.float32))
        assert(sz[1:] == (self.n_input_1D - n, 1, 1))
        sz = x['2Dlr'].shape
        assert((len(sz) == 4) & (x['2Dlr'].dtype == torch.float32))
        assert(sz[1:] == (sum(self.n_channel_var_2Dlr), self.size_in_lr[0], self.size_in_lr[1]))
        sz = x['2Dhr_full'].shape
        assert((len(sz) == 4) & (x['2Dhr_full'].dtype == torch.float32))
        assert(sz[1:] == (sum(self.n_channel_var_2Dhr) - n, self.size_in_hr_full[0], self.size_in_hr_full[1]))

    def forward_conv_hr_only(self, x,x_2Dhr_full_0, ind_2Dhr_treat, u, v,wind_diff):

        # Convert branch 0 data from np array to pytorch tensors and send data to correct device
        x_2Dhr_full_0 = torch.tensor(x_2Dhr_full_0, device=self.devices[0], dtype=t_type)
        u_0 = torch.tensor(u, device=self.devices[0], dtype=t_type)
        v_0 = torch.tensor(v, device=self.devices[0], dtype=t_type)

        # Operations on topo descriptors: the 2 layers of slope and aspect will be replaced by 6 layers
        #    On full data
        new_topo_full = self.compute_topo(x_2Dhr_full_0, u_0, v_0)
        x_2Dhr_full_0 = self.torch_delete_4D(x_2Dhr_full_0,
                                             self.new_topo_info['ind_slope_2Dhr'] + self.new_topo_info[
                                                 'ind_aspect_2Dhr'])
        x_2Dhr_full_0 = torch.cat((x_2Dhr_full_0, new_topo_full), 1)
        #    On zoom data


        # Copy the data from branch 0 to branch 1 and send to correct device
        x_2Dhr_full_1 = x_2Dhr_full_0
        u_1, v_1 = u_0, v_0
        if self.devices[1] != self.devices[0]:
            x_2Dhr_full_1 = x_2Dhr_full_1.to(self.devices[1], non_blocking=True, copy=False)
            u_1 = u_1.to(self.devices[1], non_blocking=True, copy=False)
            v_1 = v_1.to(self.devices[1], non_blocking=True, copy=False)
        u_0, v_0 = torch.squeeze(u_0, 3), torch.squeeze(v_0, 3)  # u, v were 4D for compute_topo. Now 3D for direct. masks
        u_1, v_1 = torch.squeeze(u_1, 3), torch.squeeze(v_1, 3)

        # CNNs treating the selected topo descriptors
        #    For full data
        hr_0_full = [self.list_conv_hr_full_0[ind[0]](x_2Dhr_full_0[:, ind[1]:ind[2], :, :], u_0, v_0,wind_diff)
                     for ind in ind_2Dhr_treat]
        hr_1_full = [self.list_conv_hr_full_1[ind[0]](x_2Dhr_full_1[:, ind[1]:ind[2], :, :], u_1, v_1,wind_diff)
                     for ind in ind_2Dhr_treat]
        #    Reorginize the outputs of the CNN blocks (tupples of CNN outputs and central values)
        conv_out_full_0 = torch.cat([t[0] for t in hr_0_full], 1)
        conv_out_full_1 = torch.cat([t[0] for t in hr_1_full], 1)
        conv_ctr_full_0 = torch.cat([t[1] for t in hr_0_full], 1)
        conv_ctr_full_1 = torch.cat([t[1] for t in hr_1_full], 1)
        #    For zoom data

        outputs_conv_hr = (conv_out_full_0, conv_out_full_1,
                           conv_ctr_full_0, conv_ctr_full_1)
        return outputs_conv_hr

    def forward_rest(self, outputs_conv_hr, x_2Dlr, x_1D,wind_diff):

        # Convert branch 0 data from np array to pytorch tensor and send data to correct device
        x_1D_0 = torch.tensor(x_1D, device=self.devices[0], dtype=t_type)
        x_2Dlr_full_0 = torch.tensor(x_2Dlr, device=self.devices[0], dtype=t_type)
        u_0, v_0 = x_1D_0[:, [self.ind_dir_u_1D], :, :], x_1D_0[:, [self.ind_dir_v_1D], :, :]

        # Operations on topo descriptors: the 2 layers of slope and aspect will be replaced by 6 layers
        new_topo = self.compute_topo(x_1D_0, u_0, v_0)
        x_1D_0 = self.torch_delete_4D(x_1D_0, self.new_topo_info['ind_slope_1D'] + self.new_topo_info['ind_aspect_1D'])
        x_1D_0 = torch.cat((x_1D_0, new_topo), 1)
        x_1D_0 = x_1D_0[:, :, 0, 0]  # Removes last 2 singleton dims for input of final fully connected NN

        # Copy the data from branch 0 to branch 1 and send to correct device
        x_1D_1 = x_1D_0
        x_2Dlr_full_1 = x_2Dlr_full_0
        if self.devices[1] != self.devices[0]:
            x_1D_1 = x_1D_1.to(self.devices[1], non_blocking=True, copy=False)
            x_2Dlr_full_1 = x_2Dlr_full_1.to(self.devices[1], non_blocking=True, copy=False)



        # CNNs for the 2 branches and for full and zoom data on 2Dlr data
        lr_0_full = torch.cat([self.list_conv_lr_full_0[ind[0]](x_2Dlr_full_0[:, ind[1]:ind[2], :, :])
                               for ind in self.ind_2Dlr_treat], 1)
        lr_1_full = torch.cat([self.list_conv_lr_full_1[ind[0]](x_2Dlr_full_1[:, ind[1]:ind[2], :, :])
                               for ind in self.ind_2Dlr_treat], 1)

        # Unpack the outputs of the CNNs on the 2Dhr data
        (conv_out_full_0, conv_out_full_1,
         conv_ctr_full_0, conv_ctr_full_1, ) = outputs_conv_hr
        del outputs_conv_hr

        # Concatenate CNNs outputs from 2Dlr and 2Dhr
        conv_out_full_0 = torch.cat((conv_out_full_0, lr_0_full), 1)
        conv_out_full_1 = torch.cat((conv_out_full_1, lr_1_full), 1)


        conv_out_full_0_fused = self.conv_fusion_full_0(conv_out_full_0,wind_diff)
        conv_out_full_1_fused = self.conv_fusion_full_1(conv_out_full_1,wind_diff)
        # Fully connected nets
        u_fusion = self.fc_full_0(conv_out_full_0_fused[0])
        v_fusion = self.fc_full_1(conv_out_full_1_fused[0])
        u_all = self.fc_final_0(torch.cat((u_fusion, x_1D_0, conv_ctr_full_0,
                                 conv_out_full_0_fused[1]), 1))
        v_all = self.fc_final_1(torch.cat((v_fusion, x_1D_1, conv_ctr_full_1,
                                 conv_out_full_1_fused[1]), 1))

        # Put results on the same device
        if self.devices[1] != self.devices[0]:
            v_all = v_all.to(self.devices[0], non_blocking=True, copy=False)

        # Output
        yhat = torch.cat((u_all, v_all), 1).to(device=self.devices[0], dtype=t_type)

        return yhat    

    def forward_split(self, x, ind_2Dhr_treat, outputs_conv_hr_pre):

        self.check_inputs(x)

        # Extracting u and v values used for wind direction
        u, v = x['1D'][:, [self.ind_dir_u_1D], :, :], x['1D'][:, [self.ind_dir_v_1D], :, :]

        # Compute the outputs of the convolutions of 2Dhr variables that are time-dependent
        if len(ind_2Dhr_treat[0]) > 0:
            outputs_conv_hr_temp = self.forward_conv_hr_only(x['2Dhr_full'], ind_2Dhr_treat, u, v)

        # Incorporate the data that was already computed and call forward_rest()
        yhat = dict()
        outputs_conv_hr = []
        if len(ind_2Dhr_treat[0]) > 0:
            for i in range(8):
                if i in [0, 1]:
                    n_channel = self.n_channel_out_hr_full
                elif i in [2, 3]:
                    n_channel = self.n_channel_ctr_hr_full
                elif i in [4, 5]:
                    n_channel = self.n_channel_ctr_hr_full
                elif i in [6, 7]:
                    n_channel = self.n_channel_ctr_hr_full
                for i in range(len(ind_2Dhr_treat[0])):
                    n_lay_before = ind_2Dhr_treat[1][0]  # index of the 1st layer -> = nb of layers before insertion
                    outputs_conv_hr[i] = torch.cat((outputs_conv_hr_pre[i][:, :n_lay_before * n_channel, :, :],
                                                    outputs_conv_hr_temp[i],
                                                    outputs_conv_hr_pre[i][:, n_lay_before * n_channel:, :, :]), 1)
            # Convert list to tuple to match argument of forward_rest()
            outputs_conv_hr = tuple(outputs_conv_hr)
            yhat['1D'] = self.forward_rest(outputs_conv_hr, x['2Dlr'], x['1D'])
        else:
            yhat['1D'] = self.forward_rest(outputs_conv_hr_pre, x['2Dlr'], x['1D'])

        # Output
        if yhat['1D'].ndim == 1:  # When only 1 example in the batch
            yhat['1D'] = yhat['1D'][None, :]
        yhat['1D'] = yhat['1D'][:, :, None, None]

        return yhat

    def torch_delete_4D(self, tensor, indices):
        """Removes the layers (dimension 1) from 4D pytorch tensor "tensor" indicated by "indices". """

        mask = torch.ones(tensor.shape[1], dtype=torch.bool)
        mask[indices] = False
        return tensor[:, mask, :, :]

    def compute_topo(self, x, u, v):
        if x.shape[-1] == 1:
            ind_slope, ind_aspect = self.new_topo_info['ind_slope_1D'], self.new_topo_info['ind_aspect_1D']
        else:
            ind_slope, ind_aspect = self.new_topo_info['ind_slope_2Dhr'], self.new_topo_info['ind_aspect_2Dhr']
        # Angle between aspect (trigo) and opposite of wind dir (trigo)
        delta = torch.fmod(torch.atan2(-v, -u) + 2 * torch.pi, 2 * torch.pi) - x[:, ind_aspect, :, :]
        #                                             atan in [0 2pi] (carefull, fmod can return neg)
        delta = torch.fmod(delta + 3 * torch.pi, 2 * torch.pi) - torch.pi   # in [-pi pi]

        # Exposure and sheltering coefficients based on the wind/slope angle: alpha
        alpha = torch.atan(torch.tan(x[:, ind_slope, :, :]) * torch.cos(delta))
        sin_alpa = torch.sin(alpha)
        torch_zero = torch.tensor([0], dtype=t_type, device=sin_alpa.device)
        eps_plus = torch.maximum(sin_alpa, torch_zero)
        eps_minus = torch.min(sin_alpa, torch_zero)

        # Deflection angle (such that wind is tangential when slope is 90 deg)
        beta = (0.5 * torch.pi - torch.abs(delta)) * torch.sign(delta) * torch.sin(x[:, ind_slope, :, :])**2

        # Deltas of u and v to make them tangential
        cos_ang = torch.cos(beta) - 1  # -1 because we compute deltas (below)
        sin_ang = torch.sin(beta)
        delta_u_tan = cos_ang * u - sin_ang * v
        delta_v_tan = sin_ang * u + cos_ang * v

        # New topo descriptors
        new_topo = torch.cat((u * eps_plus, u * eps_minus, v * eps_plus, v * eps_minus,
                              delta_u_tan, delta_v_tan), 1)

        return new_topo
def pearson_correlation_loss(outputs, targets):
    x = outputs
    y = targets
    vx = x - torch.mean(x)
    vy = y - torch.mean(y)
    cost = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)))
    return 1 - cost