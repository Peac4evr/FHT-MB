# -*- coding: utf-8 -*-
# @Time   : 2020/6/27 16:40
# @Author : Shanlei Mu
# @Email  : slmu@ruc.edu.cn
# @File   : layers.py

# UPDATE:
# @Time   : 2020/8/24 14:58, 2020/9/16, 2020/9/21, 2020/10/9
# @Author : Yujie Lu, Xingyu Pan, Zhichao Feng, Hui Wang
# @Email  : yujielu1998@gmail.com, panxy@ruc.edu.cn, fzcbupt@gmail.com, hui.wang@ruc.edu.cn

"""
recbole.model.layers
#############################
Common Layers in recommender system
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# FilterLayer: FFT-based frequency domain filtering with learnable filter
class FilterLayer(nn.Module):
    def __init__(self, hidden_size, layer_norm_eps, max_seq_length, hidden_dropout_prob):
        super(FilterLayer, self).__init__()
        # self.complex_weight: [1, max_seq_length//2+1, hidden_size, 2]
        self.complex_weight = nn.Parameter(
            torch.randn(1, max_seq_length // 2 + 1, hidden_size, 2, dtype=torch.float32) * 0.02)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, input_tensor):
        # input_tensor: [batch, seq_len, hidden]
        device = input_tensor.device
        batch, seq_len, hidden = input_tensor.shape

        # FFT on CPU to avoid cuFFT compatibility issues on Ada Lovelace GPUs (e.g., RTX 4070)
        # See: CUDA error: an illegal instruction was encountered
        cpu_input = input_tensor.cpu()
        x = torch.fft.rfft(cpu_input, dim=1, norm='ortho')
        weight = torch.view_as_complex(self.complex_weight.cpu())
        x = x * weight
        sequence_emb_fft = torch.fft.irfft(x, n=seq_len, dim=1, norm='ortho')
        sequence_emb_fft = sequence_emb_fft.to(device)

        hidden_states = self.out_dropout(sequence_emb_fft)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)  # residual connection

        return hidden_states


# Multi-scale filter attention module
class FilterMultiScaleAttention(nn.Module):
    """
    a set of attention of different granularities
    """

    def __init__(self, scales, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps, n, config):
        super().__init__()
        assert hidden_size % n_heads == 0
        self.d_k = hidden_size // n_heads
        self.num_heads = n_heads
        self.max_item_list_length = config['MAX_ITEM_LIST_LENGTH']
        self.scale_1 = scales[1]
        self.scale_2 = scales[2]

        # Pre-compute LCM-compatible sequence length, initialize all layers in __init__
        # (Trainer creates optimizer in its __init__, so all params must exist by then)
        lcm = self.scale_1 * self.scale_2
        self.seq_length = (self.max_item_list_length // lcm) * lcm

        in_dim = self.seq_length + self.seq_length // self.scale_1 + self.seq_length // self.scale_2
        out_dim = self.seq_length
        self.out_fc = nn.Linear(in_dim, out_dim)
        self.attention11 = FilterLayer(
            self.d_k * self.num_heads, 1e-12,
            self.seq_length // self.scale_1, 0.5
        )
        self.attention22 = FilterLayer(
            self.d_k * self.num_heads, 1e-12,
            self.seq_length // self.scale_2, 0.5
        )

    def forward(self, input_tensor, attention_mask):
        # input_tensor: [B,L,H]; e.g. [128,201,64]
        batch_size = input_tensor.size(0)
        seq_length = input_tensor.size(1)

        # Truncate to pre-initialized LCM-compatible length
        if seq_length > self.seq_length:
            input_tensor = input_tensor[:, :self.seq_length, :]
            seq_length = self.seq_length

        hidden_size = self.num_heads * self.d_k

        # multi scale attention
        x = input_tensor

        scale_outputs = []
        scale_outputs.append(torch.reshape(x, [batch_size, seq_length, hidden_size]))

        next_input_1 = torch.mean(
            input_tensor.reshape(batch_size, self.scale_1, seq_length // self.scale_1, hidden_size),
            dim=1)

        # attention over 1/scale_1 sequence
        x = self.attention11(next_input_1)
        scale_outputs.append(torch.reshape(x, [batch_size, seq_length // self.scale_1, hidden_size]))

        next_input_2 = torch.mean(
            input_tensor.reshape(batch_size, self.scale_2, seq_length // self.scale_2, hidden_size),
            dim=1)

        # attention over 1/scale_2 sequence
        x = self.attention22(next_input_2)
        scale_outputs.append(torch.reshape(x, [batch_size, seq_length // self.scale_2, hidden_size]))

        output = torch.cat(scale_outputs, dim=1)
        output = torch.transpose(output, 1, 2)
        output = self.out_fc(output)
        output = torch.transpose(output, 1, 2)

        return output


class MultiHeadAttention(nn.Module):
    """
    Multi-head Self-attention layers, a attention score dropout layer is introduced.

    Args:
        input_tensor (torch.Tensor): the input of the multi-head self-attention layer
        attention_mask (torch.Tensor): the attention mask for input tensor

    Returns:
        hidden_states (torch.Tensor): the output of the multi-head self-attention layer

    """

    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps):
        super(MultiHeadAttention, self).__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (hidden_size, n_heads)
            )

        self.num_attention_heads = n_heads
        self.attention_head_size = int(hidden_size / n_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(attn_dropout_prob)

        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer)  # [128,2,200,32]
        key_layer = self.transpose_for_scores(mixed_key_layer)  # [128,2,200,32]
        value_layer = self.transpose_for_scores(mixed_value_layer)  # [128,2,200,32]

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))  # [128,2,200,200]

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)  # [128,2,200,200]
        # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
        # [batch_size heads seq_len seq_len] scores
        # [batch_size 1 1 seq_len]
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask  # attention_scores：[128,2,200,200]

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.

        attention_probs = self.attn_dropout(attention_probs)  # [128,2,200,200]
        context_layer = torch.matmul(attention_probs, value_layer)  # [128,2,200,32]
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()  # [128,200,2,32]
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)  # [128,200,64]
        context_layer = context_layer.view(*new_context_layer_shape)  # [128,200,64]
        hidden_states = self.dense(context_layer)  # [128,200,64]
        hidden_states = self.out_dropout(hidden_states)  # [128,200,64]
        hidden_states = self.LayerNorm(hidden_states + input_tensor)  # [128,200,64]

        return hidden_states


class FeedForward(nn.Module):
    """
    Point-wise feed-forward layer is implemented by two dense layers.

    Args:
        input_tensor (torch.Tensor): the input of the point-wise feed-forward layer

    Returns:
        hidden_states (torch.Tensor): the output of the point-wise feed-forward layer

    """

    def __init__(self, hidden_size, inner_size, hidden_dropout_prob, hidden_act, layer_norm_eps):
        super(FeedForward, self).__init__()
        self.dense_1 = nn.Linear(hidden_size, inner_size)
        self.intermediate_act_fn = self.get_hidden_act(hidden_act)

        self.dense_2 = nn.Linear(inner_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def get_hidden_act(self, act):
        ACT2FN = {
            "gelu": self.gelu,
            "relu": F.relu,
            "swish": self.swish,
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
        }
        return ACT2FN[act]

    def gelu(self, x):
        """Implementation of the gelu activation function.

        For information: OpenAI GPT's gelu is slightly different (and gives slightly different results)::

            0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))

        Also see https://arxiv.org/abs/1606.08415
        """
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, input_tensor):
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


# NewTransformerLayer: one transformer layer with optional multi-scale filter attention
class NewTransformerLayer(nn.Module):
    def __init__(
            self, n_heads, hidden_size, intermediate_size, hidden_dropout_prob, attn_dropout_prob, hidden_act,
            layer_norm_eps, n, config):
        super(NewTransformerLayer, self).__init__()
        self.multiscale = config['enable_ms']
        self.scales = config['scales']

        if self.multiscale:
            self.multi_head_attention = FilterMultiScaleAttention(
                self.scales, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps, n, config
            )
        else:
            self.multi_head_attention = MultiHeadAttention(
                n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps
            )
        self.feed_forward = FeedForward(hidden_size, intermediate_size, hidden_dropout_prob, hidden_act, layer_norm_eps)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.multi_head_attention(hidden_states, attention_mask)
        feedforward_output = self.feed_forward(attention_output)
        return feedforward_output


# Encoder: stack of NewTransformerLayer
class Encoder(nn.Module):
    def __init__(
            self,
            n_layers=2,
            n_heads=2,
            hidden_size=64,
            inner_size=256,
            hidden_dropout_prob=0.5,
            attn_dropout_prob=0.5,
            hidden_act='gelu',
            layer_norm_eps=1e-12,
            config=None,
    ):

        super(Encoder, self).__init__()
        self.n_layers = n_layers
        self.layer = nn.ModuleList()
        for n in range(self.n_layers):
            self.layer_ramp = NewTransformerLayer(n_heads, hidden_size, inner_size, hidden_dropout_prob,
                                                  attn_dropout_prob, hidden_act,
                                                  layer_norm_eps, n, config)
            self.layer.append(self.layer_ramp)

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        """
        Args:
            hidden_states (torch.Tensor): the input of the TransformerEncoder
            attention_mask (torch.Tensor): the attention mask for the input hidden_states
            output_all_encoded_layers (Bool): whether output all transformer layers' output

        Returns:
            all_encoder_layers (list): if output_all_encoded_layers is True, return a list consists of all transformer
            layers' output, otherwise return a list only consists of the output of last transformer layer.

        """
        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers


# HGNN: two-layer hypergraph convolution
class HGNN(nn.Module):
    def __init__(self, n_hid, dropout=0.2):
        super(HGNN, self).__init__()
        self.dropout = dropout
        self.hgc1 = HGNN_conv(n_hid, n_hid)
        self.hgc2 = HGNN_conv(n_hid, n_hid)

    def forward(self, x, G):
        x1 = self.hgc1(x, G)
        x1 = F.dropout(x1, self.dropout, training=self.training)
        x2 = self.hgc2(x1, G)
        x2 = F.dropout(x2, self.dropout, training=self.training)
        return ((x1 + x2) / 2)


# HGNN_conv: single hypergraph convolution layer
class HGNN_conv(nn.Module):
    def __init__(self, n_hid, bias=True):
        super(HGNN_conv, self).__init__()

        self.weight = nn.Parameter(torch.Tensor(n_hid, n_hid))
        nn.init.normal_(self.weight, std=0.02)

        if bias:
            self.bias = nn.Parameter(torch.Tensor(n_hid))
            nn.init.normal_(self.bias, std=0.02)
        else:
            self.register_parameter('bias', None)

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, G: torch.Tensor):
        x = x.matmul(self.weight)
        if self.bias is not None:
            x = x + self.bias
        x = G.matmul(x)
        return x
