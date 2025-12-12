# 修改后的模型架构函数，定义共享的 Beat 编码器
from tensorflow.keras.layers import Concatenate, Dense, Conv1D, MaxPooling1D, Flatten, Input,GRU
from tensorflow.keras.models import Model
import tensorflow as tf
import numpy as np
from CT import *



# 输出[用于时间对比的时序特征，用于上下文对比和PINN的特征]
def create_shared_encoder(T, F, N_EXT=64, D_C=64):
    """创建共享的 Beat 时频数据编码器
    流程: Input -> CNN -> Z (序列) -> GRU -> C (序列)
    """

    inp_beat = Input(shape=(T, F))

    # --- 1. CNN 模块 (提取局部特征 Z) ---
    # 第一层卷积
    x = Conv1D(32, kernel_size=5, activation='relu', padding='same', name='conv1')(inp_beat)
    x = MaxPooling1D(pool_size=2, strides=1, padding='same')(x)  # 保持时间维度基本不变或变小

    # 第二层卷积
    # 注意：这里的 filter 数量设为 N_EXT
    x = Conv1D(N_EXT, kernel_size=3, activation='relu', padding='same', name='conv2')(x)

    # 获得 Z 序列 (Batch, T, N_EXT)
    # Z 代表原始的特征序列，没有长时记忆
    Z = x

    # --- 2. RNN 模块 (提取上下文 C) ---
    # 在 Z 和 C 之间插入 GRU
    # return_sequences=True: 保证输出也是一个序列，用于时间对比损失
    # D_C 建议等于 N_EXT，方便计算相似度
    C_seq = GRU(units=D_C, return_sequences=True, name='gru_context')(Z)

    # 获得 C 序列 (Batch, T, D_C)
    # C 代表结合了过去信息的上下文序列

    # --- 3. 生成全局特征 (用于回归预测) ---
    # 取 GRU 的最后一个时间步，代表整段信号的总结
    feat_global = C_seq[:, -1, :]

    # 输出 Z(序列), C(序列), feat_global(向量)
    encoder = Model(inputs=inp_beat, outputs=[Z, C_seq, feat_global], name='Beat_Encoder')
    return encoder


def model_PINN_TCC(T, F, N_EXT=64, D_C=64):
    # 1. 创建共享编码器
    encoder = create_shared_encoder(T, F, N_EXT=N_EXT, D_C=D_C)

    # 2. 定义输入: W/S 视图的 Beat 输入 + 3个不变的生理特征输入
    inp_beat_w = Input(shape=(T, F), name='beat_w')
    inp_beat_s = Input(shape=(T, F), name='beat_s')
    inp_feat1 = Input(shape=(1,), name='feat1')
    inp_feat2 = Input(shape=(1,), name='feat2')
    inp_feat3 = Input(shape=(1,), name='feat3')

    # 3. 定义可共享的预测头 (Contextual Feature C -> Y_NN)
    # 关键点：这一部分权重必须在 W/S 视图间共享

    # 共享的预测头：从拼接特征到预测输出
    inp_feat_comb = Input(shape=(D_C + 3,), name='feat_comb_input')


    # 简单的 MLP 预测
    h = Dense(32, activation='relu')(inp_feat_comb)
    y_nn = Dense(1, name='Prediction')(h)

    prediction_head = Model(inputs=inp_feat_comb, outputs=y_nn, name='Prediction_Head')

    # 4. 前向传播 - Weak View
    Z_w, C_w, feat_global_w = encoder(inp_beat_w)
    feat_comb_w = Concatenate()([inp_feat1, inp_feat2, inp_feat3, feat_global_w])
    y_nn_w = prediction_head(feat_comb_w)

    # 5. 前向传播 - Strong View
    Z_s, C_s, feat_global_s = encoder(inp_beat_s)
    feat_comb_s = Concatenate()([inp_feat1, inp_feat2, inp_feat3, feat_global_s])
    y_nn_s = prediction_head(feat_comb_s)

    # 6. 定义最终的 TCC-PINN 模型
    full_model = Model(
        inputs=[inp_beat_w, inp_beat_s, inp_feat1, inp_feat2, inp_feat3],
        outputs=[y_nn_w, y_nn_s, Z_w, Z_s, C_w, C_s],  # 输出所有计算损失所需项
        name='PINN_TCC_GRU'
    )
    return full_model, prediction_head, encoder

