import torch
import torch.nn as nn


class hw2_1(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        """
        全连接神经网络模型

        Args:
            input_size (int): 输入特征维度
            hidden_size (int): 隐藏层神经元数量
            output_size (int): 输出类别数
        """
        super(hw2_1, self).__init__()  # 调用父类构造函数
        self.input_size = input_size  # 输入特征维度
        self.hidden_size = hidden_size  # 隐藏层大小
        self.output_size = output_size  # 输出类别数（如39个音素类别）

        # 定义神经网络结构
        self.feature = nn.Sequential(
            # 第一层：输入层 -> 隐藏层
            nn.Linear(self.input_size, self.hidden_size),  # 全连接层
            nn.BatchNorm1d(hidden_size),  # 批归一化，加速训练并提高稳定性
            nn.ReLU(),  # 激活函数，引入非线性
            nn.Dropout(0.2),  # Dropout，防止过拟合，随机丢弃20%神经元

            # 第二层：隐藏层 -> 隐藏层
            nn.Linear(self.hidden_size, self.hidden_size),  # 全连接层
            nn.BatchNorm1d(hidden_size),  # 批归一化
            nn.ReLU(),  # 激活函数
            nn.Dropout(0.2),  # Dropout，随机丢弃20%神经元

            # 第三层：隐藏层 -> 隐藏层/2（降维）
            nn.Linear(self.hidden_size, self.hidden_size // 2),  # 降维全连接层
            nn.BatchNorm1d(hidden_size // 2),  # 批归一化
            nn.ReLU(),  # 激活函数
            nn.Dropout(0.2),  # Dropout，随机丢弃20%神经元

            # 第四层：隐藏层/2 -> 输出层
            nn.Linear(self.hidden_size // 2, self.output_size),  # 输出层，对应类别数
            # 注意：输出层不需要激活函数，因为CrossEntropyLoss包含Softmax
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x (torch.Tensor): 输入张量，形状为 [batch_size, input_size]

        Returns:
            torch.Tensor: 输出张量，形状为 [batch_size, output_size]
        """
        return self.feature(x)  # 通过定义好的网络结构前向传播