# 构建一个2层的GNN模型
import dgl
import dgl.nn as dglnn
import torch.nn as nn
import torch.nn.functional as F
import torch
import modules.WTA as wt




class SAGE(nn.Module):
    def __init__(self, in_feats, hid_feats, out_feats):
        super().__init__()
        #u分支
        self.conv1_u = dglnn.SAGEConv(
            in_feats=in_feats, out_feats=64, aggregator_type='gcn',activation=nn.SELU(),norm=nn.BatchNorm1d(64),feat_drop=0.5)
        self.conv2_u = dglnn.SAGEConv(
            in_feats=in_feats, out_feats=64, aggregator_type='pool',activation=nn.SELU(),norm=nn.BatchNorm1d(64),feat_drop=0.5)
        # 定义全连接层
        self.conv4_u = dglnn.SAGEConv(
            in_feats=in_feats, out_feats=64, aggregator_type='gcn',activation=nn.SELU(),norm=nn.BatchNorm1d(64),feat_drop=0.5)
        self.conv5_u = dglnn.SAGEConv(
            in_feats=in_feats, out_feats=64, aggregator_type='pool',activation=nn.SELU(),norm=nn.BatchNorm1d(64),feat_drop=0.5)
        # 定义全连接层
        self.fc1_u = nn.Linear(6, 2)
        self.fc2_u = nn.Linear(6, 2)
        self.adaptive_avg_pool_u = nn.AdaptiveAvgPool1d(output_size=3)  # 使用torch.nn中的自适应平均池化层
        # 第一层 GATConv
        self.gat1_u = dglnn.GATConv(
            in_feats=64, out_feats=128, num_heads=2,residual=True,allow_zero_in_degree=True,activation=nn.SELU(),feat_drop=0.5)
        # # 第二层 GATConv
        self.gat2_u = dglnn.GATConv(
            in_feats=256, out_feats=256, num_heads=2,residual=True,allow_zero_in_degree=True,activation=nn.SELU(),feat_drop=0.5)
        self.gat3_u = dglnn.GATConv(
            in_feats=64, out_feats=128, num_heads=2, residual=True, allow_zero_in_degree=True,
            activation=nn.SELU(),feat_drop=0.5)
        self.gat4_u = dglnn.GATConv(
            in_feats=256, out_feats=256, num_heads=2, residual=True, allow_zero_in_degree=True, activation=nn.SELU(),feat_drop=0.5)
        self.fc3_u = nn.Linear(64, 128)
        self.fc4_u = nn.Linear(128, 256)
        self.fc5_u = nn.Linear(256, 512)
        self.linear_layer1_u = nn.Linear(512+512, 256)
        self.linear_layer2_u = nn.Linear(256, 64)
        self.linear_layer3_u = nn.Linear(64, 16)
        self.linear_layer4_u = nn.Linear(47, 128)
        self.linear_layer5_u = nn.Linear(128, 256)
        self.linear_layer6_u = nn.Linear(256, 64)
        self.linear_layer7_u = nn.Linear(64, 16)
        self.linear_layer8_u = nn.Linear(16, 4)
        self.output_layer_u = nn.Linear(4, 1)  # 输出两个值
        self.dropout_u = nn.AlphaDropout(0.2)
        self.activation_u = nn.SELU()
        #v
        self.conv1_v = dglnn.SAGEConv(
            in_feats=in_feats, out_feats=64, aggregator_type='gcn',activation=nn.SELU(),norm=nn.BatchNorm1d(64),feat_drop=0.5)
        self.conv2_v = dglnn.SAGEConv(
            in_feats=in_feats, out_feats=64, aggregator_type='pool',activation=nn.SELU(),norm=nn.BatchNorm1d(64),feat_drop=0.5)
                # 定义全连接层
        self.conv4_v = dglnn.SAGEConv(
            in_feats=in_feats, out_feats=64, aggregator_type='gcn',activation=nn.SELU(),norm=nn.BatchNorm1d(64),feat_drop=0.5)
        self.conv5_v = dglnn.SAGEConv(
            in_feats=in_feats, out_feats=64, aggregator_type='pool',activation=nn.SELU(),norm=nn.BatchNorm1d(64),feat_drop=0.5)
                # 定义全连接层
        self.fc1_v = nn.Linear(6, 2)
        self.fc2_v = nn.Linear(6, 2)
        self.adaptive_avg_pool_v = nn.AdaptiveAvgPool1d(output_size=3)  # 使用torch.nn中的自适应平均池化层
        # 第一层 GATConv
        self.gat1_v = dglnn.GATConv(
            in_feats=64, out_feats=128, num_heads=2,residual=True,allow_zero_in_degree=True,activation=nn.SELU(),feat_drop=0.5)
        # # 第二层 GATConv
        self.gat2_v = dglnn.GATConv(
            in_feats=256, out_feats=256, num_heads=2,residual=True,allow_zero_in_degree=True,activation=nn.SELU(),feat_drop=0.5)
        self.gat3_v = dglnn.GATConv(
            in_feats=64, out_feats=128, num_heads=2, residual=True, allow_zero_in_degree=True,
            activation=nn.SELU(),feat_drop=0.5)
        self.gat4_v = dglnn.GATConv(
            in_feats=256, out_feats=256, num_heads=2, residual=True, allow_zero_in_degree=True, activation=nn.SELU(),feat_drop=0.5)
        self.fc3_v = nn.Linear(64, 128)
        self.fc4_v = nn.Linear(128, 256)
        self.fc5_v = nn.Linear(256, 512)
        self.linear_layer1_v = nn.Linear(512+512, 256)
        self.linear_layer2_v = nn.Linear(256, 64)
        self.linear_layer3_v = nn.Linear(64, 16)
        self.linear_layer4_v = nn.Linear(47, 128)
        self.linear_layer5_v = nn.Linear(128, 256)
        self.linear_layer6_v = nn.Linear(256, 64)
        self.linear_layer7_v = nn.Linear(64, 16)
        self.linear_layer8_v = nn.Linear(16, 4)
        self.output_layer_v = nn.Linear(4, 1)  # 输出两个值
        self.dropout_v = nn.AlphaDropout(0.2)
        # 使用 SELU 激活函数
        self.activation_v = nn.SELU()


    def forward(self, graph,new_graph, inputs):
        node_num = graph.number_of_nodes()
        #预测u
        # 输入是节点的特征
        h1 = self.conv1_u(graph, inputs)
        h1_p = self.adaptive_avg_pool_u(h1)
        h1 = self.dropout_u(h1)
        h2 = self.conv2_u(graph, inputs)
        h2_p = self.adaptive_avg_pool_u(h2)
        h2 = self.dropout_u(h2)
        h = torch.cat([h1_p, h2_p], dim=-1)
        h = F.softmax(self.fc1_u(h), dim=-1)
        # 使用权重对 h1、h2 和 h3 进行加权求和
        h = h[:, 0].view(-1, 1) * h1 + h[:, 1].view(-1, 1) * h2
        h = self.dropout_u(self.activation_u(self.fc3_u(h)))
        h = self.dropout_u(self.activation_u(self.fc4_u(h)))
        h = self.dropout_u(self.activation_u(self.fc5_u(h)))
        # h4 =  self.gat1(graph, h)
        # h4 = h4.view(14676, -1)
        # h5 =  self.gat2(graph, h4)
        # h5 = h5.view(14676, -1)
        ##余弦相似度图
        # 输入是节点的特征
        new_h1 = self.conv4_u(new_graph, inputs)
        new_h1_p = self.adaptive_avg_pool_u(new_h1)
        new_h1 = self.dropout_u(new_h1)
        new_h2 = self.conv5_u(new_graph, inputs)
        new_h2_p = self.adaptive_avg_pool_u(new_h2)
        new_h2 = self.dropout_u(new_h2)
        new_h = torch.cat([new_h1_p, new_h2_p], dim=-1)
        new_h = F.softmax(self.fc2_u(new_h), dim=-1)
        # 使用权重对 h1、h2 和 h3 进行加权求和
        new_h = new_h[:, 0].view(-1, 1) * new_h1 + new_h[:, 1].view(-1, 1) * new_h2
        new_h4 =  self.gat3_u(new_graph, new_h)
        new_h4 = new_h4.view(node_num, -1)
        new_h5 =  self.gat4_u(new_graph, new_h4)
        new_h5 = new_h5.view(node_num, -1)
        h5 = torch.cat([new_h5, h], dim=-1)
        # 全连接层处理
        h = self.dropout_u(self.activation_u(self.linear_layer1_u(h5)))
        h = self.dropout_u(self.activation_u(self.linear_layer2_u(h)))
        h = self.dropout_u(self.activation_u(self.linear_layer3_u(h)))
        h = torch.cat([h,inputs],dim=-1)
        h = self.dropout_u(self.activation_u(self.linear_layer4_u(h)))
        h = self.dropout_u(self.activation_u(self.linear_layer5_u(h)))
        h = self.dropout_u(self.activation_u(self.linear_layer6_u(h)))
        h = self.dropout_u(self.activation_u(self.linear_layer7_u(h)))
        h = self.dropout_u(self.activation_u(self.linear_layer8_u(h)))
        # 输出层处理
        output_u = self.output_layer_u(h)
        #预测v
        # 输入是节点的特征
        h1 = self.conv1_v(graph, inputs)
        h1_p = self.adaptive_avg_pool_v(h1)
        h1 = self.dropout_v(h1)
        h2 = self.conv2_u(graph, inputs)
        h2_p = self.adaptive_avg_pool_u(h2)
        h2 = self.dropout_v(h2)
        h = torch.cat([h1_p, h2_p], dim=-1)
        h = F.softmax(self.fc1_v(h), dim=-1)
        # 使用权重对 h1、h2 和 h3 进行加权求和
        h = h[:, 0].view(-1, 1) * h1 + h[:, 1].view(-1, 1) * h2
        h = self.dropout_v(self.activation_v(self.fc3_v(h)))
        h = self.dropout_v(self.activation_v(self.fc4_v(h)))
        h = self.dropout_v(self.activation_v(self.fc5_v(h)))
        # h4 =  self.gat1(graph, h)
        # h4 = h4.view(14676, -1)
        # h5 =  self.gat2(graph, h4)
        # h5 = h5.view(14676, -1)
        ##余弦相似度图
        # 输入是节点的特征
        new_h1 = self.conv4_v(new_graph, inputs)
        new_h1_p = self.adaptive_avg_pool_v(new_h1)
        new_h1 = self.dropout_v(new_h1)
        new_h2 = self.conv5_v(new_graph, inputs)
        new_h2_p = self.adaptive_avg_pool_v(new_h2)
        new_h2 = self.dropout_v(new_h2)
        new_h = torch.cat([new_h1_p, new_h2_p], dim=-1)
        new_h = F.softmax(self.fc2_v(new_h), dim=-1)
        # 使用权重对 h1、h2 和 h3 进行加权求和
        new_h = new_h[:, 0].view(-1, 1) * new_h1 + new_h[:, 1].view(-1, 1) * new_h2
        new_h4 =  self.gat3_v(new_graph, new_h)
        new_h4 = new_h4.view(node_num, -1)
        new_h5 =  self.gat4_v(new_graph, new_h4)
        new_h5 = new_h5.view(node_num, -1)
        h5 = torch.cat([new_h5, h], dim=-1)
        # 全连接层处理
        h = self.dropout_v(self.activation_v(self.linear_layer1_v(h5)))
        h = self.dropout_v(self.activation_v(self.linear_layer2_v(h)))
        h = self.dropout_v(self.activation_v(self.linear_layer3_v(h)))
        h = torch.cat([h,inputs],dim=-1)
        h = self.dropout_v(self.activation_v(self.linear_layer4_v(h)))
        h = self.dropout_v(self.activation_v(self.linear_layer5_v(h)))
        h = self.dropout_v(self.activation_v(self.linear_layer6_v(h)))
        h = self.dropout_v(self.activation_v(self.linear_layer7_v(h)))
        h = self.dropout_v(self.activation_v(self.linear_layer8_v(h)))
        # 输出层处理
        output_v = self.output_layer_v(h)
        return torch.cat([output_u,output_v],dim=-1)

    def update(self,optimizer, pred,y):
        y = y[:, :, 0, 0]
        yhat = pred[:, :, 0, 0]
        adapt_loss =wt.AdaptLOSS()
        loss = adapt_loss(yhat,y,0.5).float()
        return loss

    def predict(self, pred, y):
        y = y[:, :, 0, 0]
        yhat = pred[:, :, 0, 0]
        adapt_loss =   wt.AdaptLOSS()
        loss = adapt_loss(yhat,y,0.5).float()
        return loss