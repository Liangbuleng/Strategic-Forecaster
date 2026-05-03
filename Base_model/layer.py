from __future__ import division
import torch
import torch.nn as nn
from torch.nn import init
import numbers
import torch.nn.functional as F
import numpy as np


class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        x = torch.einsum('ncwl,vw->ncvl', (x, A))
        return x.contiguous()


class dy_nconv(nn.Module):
    def __init__(self):
        super(dy_nconv, self).__init__()

    def forward(self, x, A):
        x = torch.einsum('ncvl,nvwl->ncwl', (x, A))
        return x.contiguous()


class linear(nn.Module):
    def __init__(self, c_in, c_out, bias=True):
        super(linear, self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=bias)

    def forward(self, x):
        return self.mlp(x)


class ProbSparseAttention(nn.Module):
    def __init__(self, embedding_dim, factor=5, n_heads=8, dropout=0.1, counting=1):
        """
        基于Informer的概率稀疏自注意力机制

        参数:
        dim: 输入维度
        factor: 稀疏因子，控制采样数量
        n_heads: 注意力头数
        dropout: dropout比率
        """
        super(ProbSparseAttention, self).__init__()

        self.factor = factor
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout)
        self.embedding_dim = embedding_dim
        self.counting = counting

    def _prob_QK(self, Q, K, sample_k, n_top):
        """计算稀疏注意力的概率得分"""
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape

        # 计算采样的K
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(L_K, (L_Q, sample_k))
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]

        # 计算Q与采样的K的注意力
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze()

        # 找到最大的n_top个注意力分数
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]

        # 使用top_u的Q
        Q_reduce = Q[torch.arange(B)[:, None, None],
                   torch.arange(H)[None, :, None],
                   M_top, :]

        return Q_reduce, M_top

    def forward(self, input1, input2, mask=None):
        embedding_dim = self.embedding_dim
        input_dim = input1.shape[-1] * input1.shape[-3]
        self.q_proj = nn.Linear(input_dim, embedding_dim).to('cuda:0')
        self.k_proj = nn.Linear(input_dim, embedding_dim).to('cuda:0')
        self.v_proj = nn.Linear(input_dim, embedding_dim).to('cuda:0')

        self.out_proj = nn.Linear(embedding_dim, input_dim).to('cuda:0')

        self.scaling = input_dim ** -0.5
        q = input1.permute(0, 2, 1, 3).contiguous().view(input1.shape[0], input1.shape[2], -1)
        # query=torch.unsqueeze(query,2)
        k = input2.permute(0, 2, 1, 3).contiguous().view(input1.shape[0], input2.shape[2], -1)
        v = k.clone()
        B, L, _ = q.shape
        _, S, _ = k.shape
        H = self.n_heads

        # 线性投影并分头
        q = self.q_proj(q).view(B, L, H, -1).transpose(1, 2)
        k = self.k_proj(k).view(B, S, H, -1).transpose(1, 2)
        v = self.v_proj(v).view(B, S, H, -1).transpose(1, 2)

        # 采样参数
        U_part = self.factor * np.ceil(np.log(L)).astype('int').item()  # top_u
        u = self.factor * np.ceil(np.log(S)).astype('int').item()

        # 概率稀疏注意力
        q_reduce, index = self._prob_QK(q, k, u, U_part)  # q_reduce: [B, H, U_part, E]

        # 计算注意力分数
        scores = torch.matmul(q_reduce, k.transpose(-2, -1)) * self.scaling  # [B, H, U_part, S]

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        filter = False
        if filter == True:
            # 找到每个query的前25%的attention score
            top_k = int(scores.size(-1) * 0.4)  # 计算需要保留的数量
            top_scores, indices = torch.topk(scores, k=top_k, dim=-1)  # 获取前25%的分数和索引
            # 创建mask，只保留前25%的分数
            attention_mask = torch.zeros_like(scores, dtype=torch.bool)
            attention_mask.scatter_(-1, indices, True)

            # 将不在前25%的注意力分数置为很小的负值
            scores = scores.masked_fill(~attention_mask, -1e9)

        # 应用softmax
        attn = F.softmax(scores, dim=-1)  # [B, H, U_part, S]
        attn = self.dropout(attn)

        if self.counting == 1:
            index_ = index.cpu().detach().numpy()
            tensor_numpy = attn.cpu().detach().numpy()
            np.save(r'save\index.npy', index_)
            np.save(r'save\a.npy', tensor_numpy)

            # 计算输出 [B, H, U_part, E]
        out = torch.matmul(attn, v)

        # 创建全零输出张量
        full_out = torch.zeros(B, H, L, out.size(-1), device=out.device)

        # 将计算的结果填充到对应位置
        full_out[torch.arange(B)[:, None, None],
        torch.arange(H)[None, :, None],
        index] = out

        # 还原维度顺序
        out = full_out.transpose(1, 2).contiguous().view(B, L, -1)
        out = self.out_proj(out)
        out = out.view(input1.shape[0], input1.shape[2], input1.shape[1], input1.shape[3])
        out = out.permute(0, 2, 1, 3)
        result = input1 + out

        return out


class Attention(nn.Module):  ################################修改
    def __init__(self, seq_len, seq_len_, feature_dim, embedding_dim, num_heads):
        super(Attention, self).__init__()
        self.feature_dim = feature_dim
        self.layers = 1
        self.num_heads = num_heads
        self.feature_projection = nn.Linear(feature_dim, embedding_dim)
        self.multiheadattention = nn.ModuleList()
        # self.multiheadattention_singlelayer = nn.MultiheadAttention(embed_dim = embeding_dim,num_heads = num_heads,batch_first=True)
        # self.norm_singlelayer = nn.LayerNorm((seq_len,embeding_dim))
        self.norm_query = nn.ModuleList()
        self.norm_kv = nn.ModuleList()
        for i in range(self.layers):
            self.multiheadattention.append(
                nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=num_heads, batch_first=True, dropout=0.5))
            # if i != self.layers-1:
            self.norm_query.append(nn.LayerNorm(embedding_dim))
            self.norm_kv.append(nn.LayerNorm(embedding_dim))
            ##self.norm.append(nn.LayerNorm((seq_len,feature_dim)))
        self.norm_after = nn.LayerNorm((seq_len, feature_dim))
        self.embed_projection = nn.Linear(embedding_dim, feature_dim)
        # self.softmax=nn.functional.softmax()
        # self.w=torch.nn.Conv2d(input_size,input_size,kernel_size=(1,1),padding=(0,0), stride=(1,1), bias=bias)

    '''
    def forward(self,input1,input2):
        input1_view = input1.view(input1.shape[0],input1.shape[2],self.feature_dim).to('cuda:0')
        input2_view = input2.view(input2.shape[0],input2.shape[2],self.feature_dim).to('cuda:0')
        query = self.feature_projection(input1_view)
        key = self.feature_projection(input2_view)
        value = key.clone()
        for i in range(self.layers):
            #if i!= self.layers-1:
                q = self.norm_query[i](query)
                k = self.norm_kv[i](key)
                v = self.norm_kv[i](value)
                attn_output,atten_weight = self.multiheadattention[i](q, k, v)
                query = query + attn_output
                key = key 
                value = value 

            #else:
                #query = input1_view
                #attn_output,atten_weight = self.multiheadattention[i](query,key,value)
        output = self.norm_after(self.embed_projection(query))
        output = output.view(input1.shape)
        return output

    '''

    def forward(self, input1, input2):
        output = []
        # time_ind=input[:,1,:num_nodes,:]
        # time_ind=torch.unsqueeze(time_ind,1)#4维
        # for i in range(input1.size(2)):
        query = input1.permute(0, 2, 1, 3).contiguous().view(input1.shape[0], input1.shape[2], -1)
        # query=torch.unsqueeze(query,2)
        key = input2.permute(0, 2, 1, 3).contiguous().view(input1.shape[0], input2.shape[2], -1)
        # key=input2[:,:,:,:]
        inner_product = torch.einsum('aik,ajk->aij', query, key) / (torch.sqrt(torch.tensor(query.shape[2])))
        a = torch.nn.functional.softmax(inner_product, dim=2)
        tensor_numpy = a.cpu().detach().numpy()
        np.save(r'MTGNN-master\data\a.npy', tensor_numpy)
        # a=torch.unsqueeze(a,1)
        # a=torch.unsqueeze(a,3)
        # print(a)
        value = torch.einsum('aij,ajk->aik', a, key)
        value = value.view(input1.shape[0], input1.shape[2], input1.shape[1], input1.shape[3])
        value = value.permute(0, 2, 1, 3)
        result = input1 + value
        # output.append(out)
        # result=torch.cat(output,dim=2)
        return result

    '''
    def forward(self,input1,input2):
        input1_view=input1.view(input1.shape[0],input1.shape[2],self.embeding_dim).to('cuda:0')
        input2_view=input2.view(input2.shape[0],input2.shape[2],self.embeding_dim).to('cuda:0')
        attn_output,attn_weights=self.multiheadattention_singlelayer(input1_view,input2_view,input2_view)
        output_view=input1_view+attn_output
        #output_view=self.norm_singlelayer(output_view)
        output=output_view.view(input1.shape)
        return output
        '''


class prop(nn.Module):
    def __init__(self, c_in, c_out, gdep, dropout, alpha):
        super(prop, self).__init__()
        self.nconv = nconv()
        self.mlp = linear(c_in, c_out)
        self.gdep = gdep
        self.dropout = dropout
        self.alpha = alpha

    def forward(self, x, adj):
        adj = adj + torch.eye(adj.size(0)).to(x.device)
        d = adj.sum(1)
        h = x
        dv = d
        a = adj / dv.view(-1, 1)
        for i in range(self.gdep):
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h, a)
        ho = self.mlp(h)
        return ho


class mixprop(nn.Module):
    def __init__(self, c_in, c_out, gdep, dropout, alpha):
        super(mixprop, self).__init__()
        self.nconv = nconv()
        self.mlp = linear((gdep + 1) * c_in, c_out)
        self.gdep = gdep
        self.dropout = dropout
        self.alpha = alpha

    def forward(self, x, adj):
        adj = adj + torch.eye(adj.size(0)).to(x.device)
        d = adj.sum(1)
        h = x
        out = [h]
        a = adj / d.view(-1, 1)
        for i in range(self.gdep):
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h, a)
            out.append(h)
        ho = torch.cat(out, dim=1)
        ho = self.mlp(ho)
        return ho


class dy_mixprop(nn.Module):
    def __init__(self, c_in, c_out, gdep, dropout, alpha):
        super(dy_mixprop, self).__init__()
        self.nconv = dy_nconv()
        self.mlp1 = linear((gdep + 1) * c_in, c_out)
        self.mlp2 = linear((gdep + 1) * c_in, c_out)

        self.gdep = gdep
        self.dropout = dropout
        self.alpha = alpha
        self.lin1 = linear(c_in, c_in)
        self.lin2 = linear(c_in, c_in)

    def forward(self, x):
        # adj = adj + torch.eye(adj.size(0)).to(x.device)
        # d = adj.sum(1)
        x1 = torch.tanh(self.lin1(x))
        x2 = torch.tanh(self.lin2(x))
        adj = self.nconv(x1.transpose(2, 1), x2)
        adj0 = torch.softmax(adj, dim=2)
        adj1 = torch.softmax(adj.transpose(2, 1), dim=2)

        h = x
        out = [h]
        for i in range(self.gdep):
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h, adj0)
            out.append(h)
        ho = torch.cat(out, dim=1)
        ho1 = self.mlp1(ho)

        h = x
        out = [h]
        for i in range(self.gdep):
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h, adj1)
            out.append(h)
        ho = torch.cat(out, dim=1)
        ho2 = self.mlp2(ho)

        return ho1 + ho2


class dilated_1D(nn.Module):
    def __init__(self, cin, cout, dilation_factor=2):
        super(dilated_1D, self).__init__()
        self.tconv = nn.ModuleList()
        self.kernel_set = [2, 3, 6, 7]
        self.tconv = nn.Conv2d(cin, cout, (1, 7), dilation=(1, dilation_factor))

    def forward(self, input):
        x = self.tconv(input)
        return x


class dilated_inception(nn.Module):
    def __init__(self, cin, cout, dilation_factor=2):
        super(dilated_inception, self).__init__()
        self.tconv = nn.ModuleList()
        self.kernel_set = [2, 3, 6, 7]
        cout = int(cout / len(self.kernel_set))
        for kern in self.kernel_set:
            self.tconv.append(nn.Conv2d(cin, cout, (1, kern), dilation=(1, dilation_factor)))

    def forward(self, input):
        x = []
        for i in range(len(self.kernel_set)):
            x.append(self.tconv[i](input))
        for i in range(len(self.kernel_set)):
            x[i] = x[i][..., -x[-1].size(3):]
        x = torch.cat(x, dim=1)
        return x


class graph_constructor(nn.Module):
    def __init__(self, nnodes, k, dim, device, alpha=3, static_feat=None):
        super(graph_constructor, self).__init__()
        self.nnodes = nnodes
        if static_feat is not None:
            xd = static_feat.shape[1]
            self.lin1 = nn.Linear(xd, dim)
            self.lin2 = nn.Linear(xd, dim)
        else:
            self.emb1 = nn.Embedding(nnodes, dim)
            self.emb2 = nn.Embedding(nnodes, dim)
            self.lin1 = nn.Linear(dim, dim)
            self.lin2 = nn.Linear(dim, dim)

        self.device = device
        self.k = k
        self.dim = dim
        self.alpha = alpha
        self.static_feat = static_feat

    def forward(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb2(idx)
        else:
            nodevec1 = self.static_feat[idx, :]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha * self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha * self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1, 0)) - torch.mm(nodevec2, nodevec1.transpose(1, 0))
        adj = F.relu(torch.tanh(self.alpha * a))
        mask = torch.zeros(idx.size(0), idx.size(0)).to(self.device)
        mask.fill_(float('0'))
        s1, t1 = (adj + torch.rand_like(adj) * 0.01).topk(self.k, 1)
        mask.scatter_(1, t1, s1.fill_(1))
        adj = adj * mask
        return adj

    def fullA(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb2(idx)
        else:
            nodevec1 = self.static_feat[idx, :]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha * self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha * self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1, 0)) - torch.mm(nodevec2, nodevec1.transpose(1, 0))
        adj = F.relu(torch.tanh(self.alpha * a))
        return adj


class graph_global(nn.Module):
    def __init__(self, nnodes, k, dim, device, alpha=3, static_feat=None):
        super(graph_global, self).__init__()
        self.nnodes = nnodes
        self.A = nn.Parameter(torch.randn(nnodes, nnodes).to(device), requires_grad=True).to(device)

    def forward(self, idx):
        return F.relu(self.A)


class graph_undirected(nn.Module):
    def __init__(self, nnodes, k, dim, device, alpha=3, static_feat=None):
        super(graph_undirected, self).__init__()
        self.nnodes = nnodes
        if static_feat is not None:
            xd = static_feat.shape[1]
            self.lin1 = nn.Linear(xd, dim)
        else:
            self.emb1 = nn.Embedding(nnodes, dim)
            self.lin1 = nn.Linear(dim, dim)

        self.device = device
        self.k = k
        self.dim = dim
        self.alpha = alpha
        self.static_feat = static_feat

    def forward(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb1(idx)
        else:
            nodevec1 = self.static_feat[idx, :]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha * self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha * self.lin1(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1, 0))
        adj = F.relu(torch.tanh(self.alpha * a))
        mask = torch.zeros(idx.size(0), idx.size(0)).to(self.device)
        mask.fill_(float('0'))
        s1, t1 = adj.topk(self.k, 1)
        mask.scatter_(1, t1, s1.fill_(1))
        adj = adj * mask
        return adj


class graph_directed(nn.Module):
    def __init__(self, nnodes, k, dim, device, alpha=3, static_feat=None):
        super(graph_directed, self).__init__()
        self.nnodes = nnodes
        if static_feat is not None:
            xd = static_feat.shape[1]
            self.lin1 = nn.Linear(xd, dim)
            self.lin2 = nn.Linear(xd, dim)
        else:
            self.emb1 = nn.Embedding(nnodes, dim)
            self.emb2 = nn.Embedding(nnodes, dim)
            self.lin1 = nn.Linear(dim, dim)
            self.lin2 = nn.Linear(dim, dim)

        self.device = device
        self.k = k
        self.dim = dim
        self.alpha = alpha
        self.static_feat = static_feat

    def forward(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb2(idx)
        else:
            nodevec1 = self.static_feat[idx, :]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha * self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha * self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1, 0))
        adj = F.relu(torch.tanh(self.alpha * a))
        mask = torch.zeros(idx.size(0), idx.size(0)).to(self.device)
        mask.fill_(float('0'))
        s1, t1 = adj.topk(self.k, 1)
        mask.scatter_(1, t1, s1.fill_(1))
        adj = adj * mask
        return adj


class LayerNorm(nn.Module):
    __constants__ = ['normalized_shape', 'weight', 'bias', 'eps', 'elementwise_affine']

    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super(LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.Tensor(*normalized_shape))
            self.bias = nn.Parameter(torch.Tensor(*normalized_shape))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            init.ones_(self.weight)
            init.zeros_(self.bias)

    def forward(self, input, idx):
        if self.elementwise_affine:
            return F.layer_norm(input, tuple(input.shape[1:]), self.weight[:, idx, :], self.bias[:, idx, :], self.eps)
        else:
            return F.layer_norm(input, tuple(input.shape[1:]), self.weight, self.bias, self.eps)

    def extra_repr(self):
        return '{normalized_shape}, eps={eps}, ' \
               'elementwise_affine={elementwise_affine}'.format(**self.__dict__)
