import torch
from torch import nn
from torch.nn import functional as f
import modules.WTA as wt
class adaptNet(nn.Module):
    def __init__(self):
        super(adaptNet, self).__init__()
        self.fc1_u = nn.Linear(20, 64)
        self.fc2_u = nn.Linear(64, 128)
        self.fc3_u = nn.Linear(128, 128)
        self.fc4_u = nn.Linear(128, 64)
        self.fc5_u = nn.Linear(64, 16)
        self.fc6_u = nn.Linear(16, 8)
        self.fc7_u = nn.Linear(8, 2)
        self.selu_u = nn.SELU()
        self.drop_u = nn.AlphaDropout(0.2)

        self.fc1_v = nn.Linear(20, 64)
        self.fc2_v = nn.Linear(64, 128)
        self.fc3_v = nn.Linear(128, 128)
        self.fc4_v = nn.Linear(128, 64)
        self.fc5_v = nn.Linear(64, 16)
        self.fc6_v = nn.Linear(16, 8)
        self.fc7_v = nn.Linear(8, 2)
        self.selu_v = nn.SELU()
        self.drop_v = nn.AlphaDropout(0.2)

        self.fc1_all = nn.Linear(20, 64)
        self.fc2_all = nn.Linear(64, 128)
        self.fc3_all = nn.Linear(128, 128)
        self.fc4_all = nn.Linear(128, 64)
        self.fc5_all = nn.Linear(64, 16)
        self.fc6_all = nn.Linear(16, 8)
        self.fc7_all = nn.Linear(8, 2)
        self.selu_all = nn.SELU()
        self.drop_all = nn.AlphaDropout(0.2)
    def forward(self,x,y_hat,reshaped_pred,optimizer,y,selected_degrees,new_selected_degrees,new_topo):
        y_hat = y_hat
        y = y[:, :, 0, 0]
        x_1d = torch.cat([x["1D"],selected_degrees,new_selected_degrees,new_topo],dim=1)
        x_1d = x_1d[:, :, 0, 0]
        res_windtopo = x_1d[:,:2] - y_hat
        res_graphnet = x_1d[:,:2] - reshaped_pred
        x_1d = torch.cat([x_1d,res_windtopo,res_graphnet],dim=1)
        #预测u
        x_1d_u = self.drop_u(self.selu_u(self.fc1_u(x_1d)))
        x_1d_u = self.drop_u(self.selu_u(self.fc2_u(x_1d_u)))
        x_1d_u = self.drop_u(self.selu_u(self.fc3_u(x_1d_u)))
        x_1d_u = self.drop_u(self.selu_u(self.fc4_u(x_1d_u)))
        x_1d_u = self.drop_u(self.selu_u(self.fc5_u(x_1d_u)))
        x_1d_u = self.drop_u(self.selu_u(self.fc6_u(x_1d_u)))
        weight = f.softplus(self.fc7_u(x_1d_u),beta=1)
        yhat_u = weight[:, :1] * y_hat[:,:1] + weight[:, 1:] * reshaped_pred[:,:1]

        #预测v
        x_1d_v = self.drop_v(self.selu_v(self.fc1_v(x_1d)))
        x_1d_v = self.drop_v(self.selu_v(self.fc2_v(x_1d_v)))
        x_1d_v = self.drop_v(self.selu_v(self.fc3_v(x_1d_v)))
        x_1d_v = self.drop_v(self.selu_v(self.fc4_v(x_1d_v)))
        x_1d_v = self.drop_v(self.selu_v(self.fc5_v(x_1d_v)))
        x_1d_v = self.drop_v(self.selu_v(self.fc6_v(x_1d_v)))
        weight = f.softplus(self.fc7_v(x_1d_v),beta=1)
        yhat_v = weight[:, :1]* y_hat[:,1:] + weight[:, 1:] * reshaped_pred[:,1:]

        #权重调整
        all_weight = self.drop_all(self.selu_all(self.fc1_all(x_1d)))
        all_weight = self.drop_all(self.selu_all(self.fc2_all(all_weight)))
        all_weight = self.drop_all(self.selu_all(self.fc3_all(all_weight)))
        all_weight = self.drop_all(self.selu_all(self.fc4_all(all_weight)))
        all_weight = self.drop_all(self.selu_all(self.fc5_all(all_weight)))
        all_weight = self.drop_all(self.selu_all(self.fc6_all(all_weight)))
        all_weight = (self.selu_final(self.fc7_all(all_weight)) + 1)**2
        yhat_u = yhat_u * all_weight[:,:1]
        yhat_v = yhat_v * all_weight[:,1:]
        adapt_loss =  wt.AdaptLOSS()
        loss = adapt_loss(torch.cat([yhat_u, yhat_v]),y,0.425).float()
        return loss
    def predict(self,x,y_hat,reshaped_pred,y,selected_degrees,new_selected_degrees,new_topo):
        y_hat = y_hat
        y = y[:, :, 0, 0]
        x_1d = torch.cat([x["1D"][:, :, 0, 0],selected_degrees,new_selected_degrees,new_topo],dim=1)
        res_windtopo = x_1d[:,:2] - y_hat
        res_graphnet = x_1d[:,:2] - reshaped_pred
        x_1d = torch.cat([x_1d,res_windtopo,res_graphnet],dim=1)
        #预测u
        x_1d_u = self.drop_u(self.selu_u(self.fc1_u(x_1d)))
        x_1d_u = self.drop_u(self.selu_u(self.fc2_u(x_1d_u)))
        x_1d_u = self.drop_u(self.selu_u(self.fc3_u(x_1d_u)))
        x_1d_u = self.drop_u(self.selu_u(self.fc4_u(x_1d_u)))
        x_1d_u = self.drop_u(self.selu_u(self.fc5_u(x_1d_u)))
        x_1d_u = self.drop_u(self.selu_u(self.fc6_u(x_1d_u)))
        weight = f.softplus(self.fc7_u(x_1d_u),beta=1.25)
        # weight = self.fc3_u(x_1d_u)
        yhat_u = weight[:, :1] * y_hat[:,:1] + weight[:, 1:] * reshaped_pred[:,:1]
        #预测v
        x_1d_v = self.drop_v(self.selu_v(self.fc1_v(x_1d)))
        x_1d_v = self.drop_v(self.selu_v(self.fc2_v(x_1d_v)))
        x_1d_v = self.drop_v(self.selu_v(self.fc3_v(x_1d_v)))
        x_1d_v = self.drop_v(self.selu_v(self.fc4_v(x_1d_v)))
        x_1d_v = self.drop_v(self.selu_v(self.fc5_v(x_1d_v)))
        x_1d_v = self.drop_v(self.selu_v(self.fc6_v(x_1d_v)))
        weight = f.softplus(self.fc7_v(x_1d_v),beta=1.25)
        # weight = self.fc3_v(x_1d_v)
        yhat_v = weight[:, :1] * y_hat[:,1:] + weight[:, 1:] * reshaped_pred[:,1:]
        #权重调整
        all_weight = self.drop_all(self.selu_all(self.fc1_all(x_1d)))
        all_weight = self.drop_all(self.selu_all(self.fc2_all(all_weight)))
        all_weight = self.drop_all(self.selu_all(self.fc3_all(all_weight)))
        all_weight = self.drop_all(self.selu_all(self.fc4_all(all_weight)))
        all_weight = self.drop_all(self.selu_all(self.fc5_all(all_weight)))
        all_weight = self.drop_all(self.selu_all(self.fc6_all(all_weight)))
        all_weight = (self.selu_all(self.fc7_all(all_weight)) + 1)**2
        yhat_u = yhat_u * all_weight[:,:1]
        yhat_v = yhat_v * all_weight[:,1:]
        adapt_loss =   wt.AdaptLOSS()

        loss = adapt_loss(torch.cat([yhat_u, yhat_v],dim=1),y,0.425).float()
        return loss,torch.cat([yhat_u, yhat_v],dim=1)