import torch
import torch.nn as nn
import numpy as np

class SemanticFusionLayer(nn.Module):
    def __init__(self, id_dim, sem_dim, alpha=0.5):
        super(SemanticFusionLayer, self).__init__()
        # 定义用于对齐语义和ID嵌入的双线性适配器
        self.bilinear_adapter = nn.Linear(sem_dim, id_dim)
        # 定义门控机制
        self.gate_1 = nn.Linear(id_dim, id_dim)
        self.gate_2 = nn.Linear(id_dim, id_dim)
        self.sigmoid = nn.Sigmoid()
        # 傅里叶变换的相关（如果是序列数据）
        self.alpha = alpha
    
    def forward(self, id_embeddings, sem_embeddings):
        # 步骤 1: 通过双线性适配器将语义嵌入映射到ID嵌入空间
        sem_embeddings_mapped = self.bilinear_adapter(sem_embeddings)

        # 步骤 2: 对 ID 和语义嵌入应用傅里叶变换
        sem_embeddings_fft = torch.fft.fft(sem_embeddings_mapped)
        id_embeddings_fft = torch.fft.fft(id_embeddings)
        
        # 步骤 3: 在频域内做元素级乘法（Hadamard 乘积）
        fused_fft = sem_embeddings_fft * id_embeddings_fft

        # 步骤 4: 对频域结果进行反向傅里叶变换，返回到时间域
        fused_embeddings = torch.fft.ifft(fused_fft)
        
        # 步骤 5: 通过门控机制调整融合结果
        gate_1_out = self.gate_1(fused_embeddings.real)  # 简化处理，只使用实部
        gate_2_out = self.gate_2(id_embeddings)
        gated_output = self.sigmoid(gate_1_out) * gate_1_out + self.sigmoid(gate_2_out) * gate_2_out
        
        return gated_output

# 示例用法
id_dim = 128  # 示例维度
sem_dim = 384  # 语义嵌入的维度（假设是基于 LLM 嵌入）
batch_size = 64  # 批量大小

id_embeddings = torch.randn(batch_size, id_dim)  # 示例 ID 嵌入
sem_embeddings = torch.randn(batch_size, sem_dim)  # 示例语义嵌入

fusion_layer = SemanticFusionLayer(id_dim, sem_dim)
fused_embeddings = fusion_layer(id_embeddings, sem_embeddings)

print(fused_embeddings.shape)
