#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MNIST手写数字生成 — 基于IPOT最优传输的生成模型
======================================================
使用IPOT (Inexact Proximal point method for Optimal Transport)
计算Wasserstein距离作为损失函数, 通过包络定理 (envelope theorem)
计算生成器的梯度, 训练生成模型产生MNIST风格的手写数字。

方法参考:
  Xie Y, Wang X, Wang R, et al. "A Fast Proximal Point Method for
  Wasserstein Distance". UAI 2019.

本文件是基于 learning_demo.py 从1D分布推广到784维(MNIST)图像的版本。
"""

import ipot
import numpy as np
import torch
import torchvision
import matplotlib.pyplot as plt
import time
import os
from torchvision import datasets, transforms

# ===== 超参数配置 =====
z_dim = 100            # 隐空间(噪声)维度
g_dim = 256            # 生成器隐藏层维度
image_dim = 28 * 28    # MNIST图像展平后的维度
batchsize = 256         # 训练批大小
lr = 1e-3              # 学习率
beta = 0.05            # IPOT近端迭代步长(越小越精确但越慢)
num_proximal = 30      # IPOT内层近端迭代次数
n_iterations = 5000     # 总训练迭代次数
target_digit = 3     # 指定生成的数字 (0-9), None表示使用全部数字

# ===== 随机种子 =====
np.random.seed(42)
torch.manual_seed(42)

# ===== 加载MNIST数据 =====
print("正在加载 MNIST 数据集...")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # 归一化到 [-1, 1]
])

full_dataset = datasets.MNIST(
    root='./mnist_data',
    train=True,
    download=True,
    transform=transform
)

# 如果指定了目标数字, 只筛选该数字的数据
if target_digit is not None:
    indices = (full_dataset.targets == target_digit).nonzero(as_tuple=True)[0]
    dataset = torch.utils.data.Subset(full_dataset, indices)
    print(f"仅使用数字 {target_digit} 的数据, 共 {len(dataset)} 张图像")
else:
    dataset = full_dataset
    print(f"使用全部数字的数据, 共 {len(dataset)} 张图像")

data_loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=batchsize,
    shuffle=True,
    drop_last=True
)


# ===== 生成器网络 =====
class Generator(torch.nn.Module):
    """
    将隐空间噪声映射为MNIST图像的生成器。
    结构: z(100) -> FC(256) -> ReLU -> FC(512) -> ReLU -> FC(784) -> Tanh
    """

    def __init__(self, z_dim, g_dim, output_dim):
        super(Generator, self).__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Linear(z_dim, g_dim),
            torch.nn.ReLU(True),
            torch.nn.Linear(g_dim, g_dim * 2),
            torch.nn.ReLU(True),
            torch.nn.Linear(g_dim * 2, output_dim),
            torch.nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)


# ===== 可视化函数 =====
def plot_generated_images(generator, iteration, z_dim, n_images=16,
                          save_path=None):
    """绘制生成的数字图像网格。"""
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_images, z_dim)
        generated = generator(z).cpu().numpy()

    fig, axes = plt.subplots(4, 4, figsize=(6, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(generated[i].reshape(28, 28), cmap='gray',
                  vmin=-1, vmax=1)
        ax.axis('off')
    title = f'Iteration {iteration}'
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()
    plt.close()
    generator.train()


# ===== 模型初始化 =====
generator = Generator(z_dim, g_dim, image_dim)
optimizer = torch.optim.Adam(generator.parameters(), lr=lr,
                             betas=(0.5, 0.999))

# IPOT使用的均匀权重
one = np.ones([batchsize])

# 固定噪声用于观察生成质量的演变
fixed_z = torch.randn(16, z_dim)

# ===== 训练循环 =====
print('开始训练...')
print(f'配置: z_dim={z_dim}, batch={batchsize}, beta={beta}, '
      f'proximal_iter={num_proximal}, total_iter={n_iterations}')
start_time = time.time()
loss_list = []
data_iter = iter(data_loader)

for it in range(n_iterations):
    # ---- 获取真实图像批次 ----
    try:
        real_images, _ = next(data_iter)
    except StopIteration:
        data_iter = iter(data_loader)
        real_images, _ = next(data_iter)
    real_images = real_images.view(batchsize, -1).numpy()  # (batch, 784)

    # ---- 采样噪声并生成假图像 ----
    z = torch.randn(batchsize, z_dim)
    with torch.no_grad():
        fake_images = generator(z).numpy()  # (batch, 784)

    # ---- 计算代价矩阵 C_ij = ||x_i - y_j||^2 ----
    fake_sq = np.sum(fake_images ** 2, axis=1, keepdims=True)   # (batch, 1)
    real_sq = np.sum(real_images ** 2, axis=1, keepdims=True)   # (batch, 1)
    dot_prod = np.dot(fake_images, real_images.T)               # (batch, batch)
    C = fake_sq + real_sq.T - 2 * dot_prod                      # (batch, batch)
    C = np.maximum(C, 0)  # 数值稳定性
    C_max = np.max(C)
    C = C / C_max          # 归一化

    # ---- IPOT: 计算最优传输计划 P ----
    P = ipot.ipot_WD(
        one, one, C,
        beta=beta,
        max_iter=num_proximal,
        return_loss=False,
        use_path=True
    )

    # ---- Wasserstein距离 ----
    W = np.sum(P * C)
    loss_list.append(W)

    # ---- 包络定理计算梯度 ----
    # dW/dx_i = sum_j P_ij * dC_ij/dx_i
    # C_ij = ||x_i - y_j||^2 / C_max,  dC_ij/dx_i = 2*(x_i - y_j) / C_max
    # update_i = sum_j P_ij * (x_i - y_j) = x_i - (P @ y)_i  (因子2和C_max被学习率吸收)
    update = fake_images - np.dot(P, real_images)  # (batch, 784)

    # ---- 更新生成器 ----
    optimizer.zero_grad()
    z_new = torch.randn(batchsize, z_dim)
    x_gen = generator(z_new)
    update_tensor = torch.tensor(update, dtype=torch.float32)
    G_loss = torch.sum(update_tensor * x_gen)
    G_loss.backward()
    optimizer.step()

    # ---- 打印和可视化 ----
    if it % 200 == 0:
        elapsed = time.time() - start_time
        print(f'Iter {it:5d} | WD: {W:.6f} | Time: {elapsed:.1f}s')


# ===== 训练完成 =====
total_time = time.time() - start_time
print(f'\n训练完成, 总耗时 {total_time:.1f} 秒 '
      f'({total_time / 60:.1f} 分钟)')

# ---- 损失曲线 ----
plt.figure(figsize=(10, 5))
plt.plot(loss_list, linewidth=0.5, alpha=0.8)
plt.title('Training Loss (Wasserstein Distance)', fontsize=14)
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('Wasserstein Distance', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('mnist_training_loss.png', dpi=100, bbox_inches='tight')
plt.show()

# ---- 最终生成结果 ----
plot_generated_images(generator, 'Final', z_dim, n_images=25,
                      save_path='mnist_generated_digits.png')

# ---- 保存生成器模型 ----
torch.save(generator.state_dict(), 'mnist_generator.pth')
print('生成器模型已保存到 mnist_generator.pth')

print('\n完成!')
