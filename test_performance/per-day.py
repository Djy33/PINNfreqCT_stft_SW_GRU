import pandas as pd
import numpy as np
import scipy.signal as signal
from scipy.interpolate import interp1d
import tensorflow as tf
from tensorflow.keras import backend as K
from sklearn import preprocessing
import os
import sys
import random
import matplotlib.pyplot as plt
from bokeh.plotting import figure, save, output_file
from bokeh.layouts import column, row
from bokeh import palettes


try:
    from model.PINNfreqCT import temporal_contrastive_loss, contextual_contrastive_loss
    from TFdata import compute_stft
    from miscFun import figure_settings, save_svg_and_pdf, set_global_determinism

    print("成功导入依赖库。")
except ImportError as e:
    print(f"导入错误: {e}")
    sys.exit(1)
def add_noise(data, noise_level):
    """
    在已归一化的数据上添加高斯白噪声
    """
    if noise_level == 0: return data
    noise = np.random.normal(loc=0.0, scale=noise_level, size=data.shape)
    return data + noise

# --- 1. 全局配置 ---
def set_global_seeds(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


set_global_seeds(42)

DATA_DIR = r"E:\Desktop\PINNfreqCT_stft_SW_GRU\test_performance\data"
MODEL_LOAD_DIR = r"E:\Desktop\PINNfreqCT_stft_SW_GRU\test_performance\model"
# MODEL_LOAD_DIR = os.path.join(MODEL_PATH, 'saved', 'model')  # 预训练模型路径
MODEL_SAVE_DIR = r"E:\Desktop\PINNfreqCT_stft_SW_GRU\test_performance\model"  # 微调模型保存路径
FIG_DIR = (r"E:\Desktop\PINNfreqCT_stft_SW_GRU\test_performance\fig")

FILES = {
    'TRAIN': {'bioz': os.path.join(DATA_DIR, 'sub1_day1_bioz.csv'), 'bp': os.path.join(DATA_DIR, 'sub1_day1_BP.csv')},
    'TEST_TIME': {'bioz': os.path.join(DATA_DIR, 'sub1_day4_bioz.csv'),
                  'bp': os.path.join(DATA_DIR, 'sub1_day4_BP.csv')},
    'TEST_PERSON': {'bioz': os.path.join(DATA_DIR, 'sub2_day1_bioz.csv'),
                    'bp': os.path.join(DATA_DIR, 'sub2_day1_BP.csv')}
}

RAW_FS = 1250
# 注意：TARGET_T 将在加载模型后自动更新
EPOCHS = 100  # 微调轮数不需要太多
BATCH_SIZE = 16  # 小数据用小 Batch
LR_FINETUNE = 1e-4  # 微调使用更小的学习率


# --- 2. 自动探测模型维度 ---
def get_model_input_shape(model_path):
    print(f"正在探测模型输入维度: {model_path}")
    try:
        # 加载模型 (只需结构)
        model = tf.keras.models.load_model(model_path, compile=False)
        # PINNfreq 输入列表: [beat, f1, f2, f3]
        # beat shape: (None, T, F)
        input_shape = model.input[0].shape
        T = input_shape[1]
        F = input_shape[2]
        print(f"  > 检测到模型输入 T={T}, F={F}")
        return T, F
    except Exception as e:
        print(f"  > 无法自动检测维度 ({e})，使用默认值 T=34")
        return 34, 18


# 获取 saved/model/PINNfreqCT.h5 的维度
TARGET_T, TARGET_F = get_model_input_shape(os.path.join(MODEL_LOAD_DIR, "PINNfreqCT.h5"))


# --- 3. 数据处理流水线 ---
class DataPipeline:
    def __init__(self):
        self.scaler_beats = preprocessing.StandardScaler()
        self.scaler_stft = preprocessing.StandardScaler()
        self.scaler_feat = [preprocessing.StandardScaler() for _ in range(3)]
        self.scaler_out = preprocessing.StandardScaler()

    def load_and_process_csv(self, bioz_path, bp_path):
        if not os.path.exists(bioz_path):
            print(f"错误: 找不到文件 {bioz_path}")
            sys.exit(1)

        print(f"处理: {os.path.basename(bioz_path)} ...")
        df_bioz = pd.read_csv(bioz_path)
        df_bp = pd.read_csv(bp_path)

        t_start = max(df_bioz['time'].min(), df_bp['time'].min())
        t_end = min(df_bioz['time'].max(), df_bp['time'].max())
        mask = (df_bioz['time'] >= t_start) & (df_bioz['time'] <= t_end)

        bioz_time = df_bioz.loc[mask, 'time'].values
        bioz_raw = df_bioz.loc[mask, 'BioZ1'].values

        f_bp = interp1d(df_bp['time'], df_bp['FinapresBP'], kind='linear', fill_value="extrapolate")
        bp_sync = f_bp(bioz_time)

        # 滤波
        sos = signal.butter(4, 0.5, 'hp', fs=RAW_FS, output='sos')
        bioz_filt = signal.sosfiltfilt(sos, bioz_raw)

        # 峰值检测 (阈值稍微降低以防漏检)
        peaks, _ = signal.find_peaks(bp_sync, height=40, distance=int(RAW_FS * 0.4))

        data_list = []
        seg_samples = int(0.8 * RAW_FS)

        for i, p in enumerate(peaks):
            if p - seg_samples < 0: continue

            beat_wave = bioz_filt[p - seg_samples: p]
            sys_val = bp_sync[p]

            # --- 关键：重采样到 TARGET_T (34) ---
            beat_resampled = signal.resample(beat_wave, TARGET_T)

            # 特征提取
            u1 = np.max(beat_wave) - np.min(beat_wave)
            u2 = 5.0  # 简化
            u3 = 75.0  # 简化

            # STFT 并重采样到 (TARGET_T, 17)
            # 原始 TFdata 是 (17, T_raw). 我们需要插值到 (17, TARGET_T)
            # 最终 combine 需要 freq为 (TARGET_T, 17) (转置后)
            # 这里的逻辑需要匹配 TFdata.combine_time_freq

            stft_raw = compute_stft(beat_wave, nfft=32, hoplength=8)  # (17, T_step)
            # 插值 stft 到 TARGET_T 长度
            F_bins = stft_raw.shape[0]  # 17
            stft_res = np.zeros((F_bins, TARGET_T))
            old_x = np.linspace(0, 1, stft_raw.shape[1])
            new_x = np.linspace(0, 1, TARGET_T)
            for f in range(F_bins):
                stft_res[f, :] = interp1d(old_x, stft_raw[f, :], kind='linear', fill_value="extrapolate")(new_x)

            # STFT 转置为 (TARGET_T, 17) 以便 combine
            # 注意: combine_time_freq 内部是 np.concatenate([time, freq], axis=0).T
            # time 是 (1, T), freq 是 (F, T). concat -> (1+F, T). .T -> (T, 1+F)
            # 所以这里我们保存 (F, T) 格式即可

            data_list.append({
                'beat': beat_resampled,  # (T,)
                'stft': stft_res,  # (F, T)
                'sys': sys_val,
                'u1': u1, 'u2': u2, 'u3': u3
            })

        return pd.DataFrame(data_list)

    def fit_scalers(self, df_train):
        print("基于 Train 数据拟合 Scaler...")
        self.scaler_beats.fit(np.stack(df_train['beat'].values).flatten()[:, None])

        all_stft = np.stack(df_train['stft'].values)  # (N, F, T)
        N, F, T = all_stft.shape
        # 对每个频带 fit
        self.scaler_stft.fit(np.transpose(all_stft, (0, 2, 1)).reshape(-1, F))

        self.scaler_feat[0].fit(df_train[['u1']])
        self.scaler_feat[1].fit(df_train[['u2']])
        self.scaler_feat[2].fit(df_train[['u3']])
        self.scaler_out.fit(df_train[['sys']])

    def transform(self, df):
        # Beat
        beats = np.stack(df['beat'].values)
        N, T = beats.shape
        beats_sc = self.scaler_beats.transform(beats.flatten()[:, None]).reshape(N, T)

        # STFT
        stft = np.stack(df['stft'].values)  # (N, F, T)
        N, F, T = stft.shape
        stft_T = np.transpose(stft, (0, 2, 1)).reshape(-1, F)
        stft_sc = self.scaler_stft.transform(stft_T).reshape(N, T, F)  # (N, T, F)

        # STFT (N, T, F) vs Beat (N, T, 1)
        # combine -> (N, T, F+1)
        # 注意：TFdata 的 combine 顺序是 [time, freq].
        # beat (time) 在第0维?
        # TFdata: np.concatenate([time, freq], axis=0).T
        # time=(1, T), freq=(F, T). concat=(1+F, T). T=(T, 1+F).
        # 所以第 0 列是 time (beat)，后面是 freq.
        # 这里 beats_sc 是 (N, T), stft_sc 是 (N, T, F).
        # axis=2 concat. -> (N, T, 1+F)
        X_comb = np.concatenate([beats_sc[:, :, None], stft_sc], axis=2)

        u1 = self.scaler_feat[0].transform(df[['u1']])
        u2 = self.scaler_feat[1].transform(df[['u2']])
        u3 = self.scaler_feat[2].transform(df[['u3']])
        y = self.scaler_out.transform(df[['sys']])

        # 不要在这里过早合并，返回字典，evaluate/train 根据模型需求去取
        data_dict = {
            'beat_time': tf.convert_to_tensor(beats_sc, dtype=tf.float32),  # (N, T)
            'stft_freq': tf.convert_to_tensor(stft_sc, dtype=tf.float32),  # (N, T, F)
            'u1': tf.convert_to_tensor(u1, dtype=tf.float32),
            'u2': tf.convert_to_tensor(u2, dtype=tf.float32),
            'u3': tf.convert_to_tensor(u3, dtype=tf.float32)
        }

        return data_dict, tf.convert_to_tensor(y, dtype=tf.float32)

pipeline = DataPipeline()

# 加载数据
df_train = pipeline.load_and_process_csv(FILES['TRAIN']['bioz'], FILES['TRAIN']['bp'])
df_test1 = pipeline.load_and_process_csv(FILES['TEST_TIME']['bioz'], FILES['TEST_TIME']['bp'])
df_test2 = pipeline.load_and_process_csv(FILES['TEST_PERSON']['bioz'], FILES['TEST_PERSON']['bp'])
print(f"数据量: Train={len(df_train)}, Test1={len(df_test1)}, Test2={len(df_test2)}")

pipeline.fit_scalers(df_train)
train_in, train_y = pipeline.transform(df_train)
test1_in, test1_y = pipeline.transform(df_test1)
test2_in, test2_y = pipeline.transform(df_test2)


# --- 辅助函数：根据模型类型组装输入 ---
def prepare_model_inputs(data_dict, model_type='PINN'):
    """
    根据模型类型组装输入列表
    PINN: [Beat(N,T,1), u1, u2, u3]
    PINNfreqCT: [Combined(N,T,1+F), Combined(N,T,1+F), u1, u2, u3]
    """
    beat = data_dict['beat_time']  # (N, T)
    stft = data_dict['stft_freq']  # (N, T, F)
    u1, u2, u3 = data_dict['u1'], data_dict['u2'], data_dict['u3']

    # 扩展 beat 维度 (N, T) -> (N, T, 1)
    beat_expanded = tf.expand_dims(beat, axis=-1)

    if model_type == 'PINN':
        # PINN 只吃时域信号
        return [beat_expanded, u1, u2, u3]

    elif model_type == 'PINNfreqCT':
        # PINNfreqCT 吃 (时域 + 频域) 的拼接
        # combined shape: (N, T, 1 + F)
        combined = tf.concat([beat_expanded, stft], axis=2)

        # 训练/推理时如果是 Contrastive 结构，通常需要两个 View
        # 这里我们将同一个数据作为 Weak 和 Strong View 传入 (Deterministic Inference)
        return [combined, combined, u1, u2, u3]

    else:
        raise ValueError(f"Unknown model type: {model_type}")


# --- 4. 迁移学习流程 ---
def run_finetuning():
    # ==========================
    # 微调 PINNfreq
    # ==========================
    print("\n>>> 加载并微调 PINN...")
    model_pinn = tf.keras.models.load_model(os.path.join(MODEL_LOAD_DIR, "PINN.h5"))
    optimizer_pinn = tf.keras.optimizers.Adam(LR_FINETUNE)
    # 准备 PINN 数据
    inputs_pinn = prepare_model_inputs(train_in, 'PINN')
    # train_in 是个 list，直接传会被打包报错。转为 tuple 则会被视为多个独立的输入。
    ds_pinn = tf.data.Dataset.from_tensor_slices((
        tuple(inputs_pinn),  # <--- 关键修改：变成元组 (beat, u1, u2, u3)
        train_y
    )).shuffle(100).batch(BATCH_SIZE, drop_remainder=True)

    for epoch in range(EPOCHS):
        total_loss = 0
        steps = 0
        # 解包时也要注意
        for inputs, target in ds_pinn:
            # inputs 现在是一个元组 (beat, u1, u2, u3)
            # 我们把它转回 list 传给模型 (因为模型 call 期望 list)
            inputs_list = list(inputs)

            # 手动提取各个部分用于物理计算
            inp_beat, inp_f1, inp_f2, inp_f3 = inputs

            with tf.GradientTape(persistent=True) as tape:
                tape.watch([inp_f1, inp_f2, inp_f3])  # 监视物理特征

                # 前向传播
                y_pred = model_pinn(inputs_list, training=True)

                # 1. MSE Loss
                loss_mse = K.mean(K.square(y_pred - target))

                # # 2. Physics Loss
                # dy_du1 = tape.gradient(y_pred, inp_f1)
                # dy_du2 = tape.gradient(y_pred, inp_f2)
                # dy_du3 = tape.gradient(y_pred, inp_f3)
                #
                # if tf.shape(y_pred)[0] > 1:
                #     pred_next = (y_pred[:-1]
                #                  + dy_du1[:-1] * (inp_f1[1:] - inp_f1[:-1])
                #                  + dy_du2[:-1] * (inp_f2[1:] - inp_f2[:-1])
                #                  + dy_du3[:-1] * (inp_f3[1:] - inp_f3[:-1]))
                #     loss_phy = K.mean(K.square(pred_next - y_pred[1:]))
                # else:
                #     loss_phy = 0.0

                # 总 Loss
                # loss = loss_mse + loss_phy
                loss = loss_mse

            grads = tape.gradient(loss_mse, model_pinn.trainable_weights)
            optimizer_pinn.apply_gradients(zip(grads, model_pinn.trainable_weights))
            total_loss += loss
            steps += 1

        if (epoch + 1) % 50 == 0:
            print(f"  PINN Epoch {epoch + 1} Loss: {total_loss / steps:.4f}")

    model_pinn.save(os.path.join(MODEL_SAVE_DIR, "PINN_finetuned.h5"))

    # ==========================
    # 微调 PINNfreqCT
    # ==========================
    print("\n>>> 加载并微调 PINNfreqCT ...")
    # PINNfreqCT 加载可能需要 custom_objects
    try:
        model_ct = tf.keras.models.load_model(os.path.join(MODEL_LOAD_DIR, "PINNfreqCT.h5"), compile=False)
    except:
        print("直接加载失败，尝试重建模型结构并加载权重...")
        # 如果保存的是整个模型但加载出错，这里需要重建结构。
        # 暂时假设能加载成功
        sys.exit("PINNfreqCT 模型加载失败")

    optimizer_ct = tf.keras.optimizers.Adam(LR_FINETUNE)
    # 准备 CT 数据
    inputs_ct = prepare_model_inputs(train_in, 'PINNfreqCT')
    # 构造数据 (Beat_W = Beat_S)
    ds_ct = tf.data.Dataset.from_tensor_slices((
        tuple(inputs_ct),
        train_y
    )).batch(BATCH_SIZE, drop_remainder=True)

    print("开始 PINNfreqCT 微调循环...")
    for epoch in range(EPOCHS):
        total_loss = 0
        steps = 0
        for inputs, target in ds_ct:
            with tf.GradientTape() as tape:
                # inputs: [beat_w, beat_s, u1, u2, u3]
                outs = model_ct(list(inputs), training=True)
                y_nn_w = outs[0]
                # Z_w, Z_s = outs[2], outs[3]
                # C_w, C_s = outs[4], outs[5]

                l_mse = K.mean(K.square(y_nn_w - target))
                # l_tc = temporal_contrastive_loss(Z_w, Z_s,C_w, C_s)
                # l_cc = contextual_contrastive_loss(C_w, C_s)
                #
                # b_u1 = inputs[2]
                # b_u2 = inputs[3]
                # b_u3 = inputs[4]
                # # 3. 物理 Loss (基于 Weak View 的预测)
                # dy_du1 = tape.gradient(y_nn_w, b_u1)
                # dy_du2 = tape.gradient(y_nn_w, b_u2)
                # dy_du3 = tape.gradient(y_nn_w, b_u3)
                #
                # if tf.shape(y_nn_w)[0] > 1:
                #     pred_next = (y_nn_w[:-1]
                #                  + dy_du1[:-1] * (b_u1[1:] - b_u1[:-1])
                #                  + dy_du2[:-1] * (b_u2[1:] - b_u2[:-1])
                #                  + dy_du3[:-1] * (b_u3[1:] - b_u3[:-1]))
                #     loss_phy = K.mean(K.square(pred_next - y_nn_w[1:]))
                # else:
                #     loss_phy = 0.0

                # loss = l_mse + l_tc +  l_cc + loss_phy
                loss = l_mse

            grads = tape.gradient(l_mse, model_ct.trainable_weights)
            optimizer_ct.apply_gradients(zip(grads, model_ct.trainable_weights))
            total_loss += loss
            steps += 1

        if (epoch + 1) % 50 == 0:
            print(f"  PINNfreqCT Epoch {epoch + 1} Loss: {total_loss / steps:.4f}")

    model_ct.save(os.path.join(MODEL_SAVE_DIR, "PINNfreqCT_finetuned.h5"))

# ==========================
# 评估与绘图
# ==========================
def evaluate(model, data_dict, model_type='PINN'):
    # 1. 组装输入
    inputs = prepare_model_inputs(data_dict, model_type)

    # 2. 预测
    # verbose=0 防止刷屏
    pred = model.predict(inputs, verbose=0)

    # 3. 处理输出
    # PINNfreqCT 可能返回 list (含 loss components)，PINN 返回 Tensor
    if isinstance(pred, list):
        pred = pred[0]  # 取主预测值 (BP)

    pred_val = pipeline.scaler_out.inverse_transform(pred).flatten()
    return pred_val

def plot_analysis(true_y, pred_y, title_prefix, color):
    # 反归一化
    true_bp = pipeline.scaler_out.inverse_transform(true_y).flatten()
    pred_bp = pipeline.scaler_out.inverse_transform(pred_y).flatten()

    rmse = np.sqrt(np.mean((true_bp - pred_bp) ** 2))
    corr = np.corrcoef(true_bp, pred_bp)[0, 1]
    bias = np.mean(pred_bp - true_bp)
    std_diff = np.std(pred_bp - true_bp)

    # 1. Scatter Plot
    p1 = figure(width=400, height=350, title=f"{title_prefix} Reg (r={corr:.2f})",
                x_axis_label='True SBP (mmHg)', y_axis_label='Pred SBP (mmHg)')
    p1.output_backend = "svg"
    p1.line([min(true_bp), max(true_bp)], [min(true_bp), max(true_bp)], color='black', line_dash='dashed')
    p1.circle(true_bp, pred_bp, size=6, color=color, alpha=0.6)
    figure_settings(p1)

    # 2. Bland-Altman
    avg = (true_bp + pred_bp) / 2
    diff = pred_bp - true_bp
    p2 = figure(width=400, height=350, title=f"B-A (Bias={bias:.2f}, RMSE={rmse:.2f})",
                x_axis_label='Average SBP', y_axis_label='Difference')
    p2.output_backend = "svg"
    p2.ray(x=[min(avg)], y=[bias], length=0, angle=0, color='black', line_width=2)
    p2.ray(x=[min(avg)], y=[bias + 1.96 * std_diff], length=0, angle=0, color='red', line_dash='dashed')
    p2.ray(x=[min(avg)], y=[bias - 1.96 * std_diff], length=0, angle=0, color='red', line_dash='dashed')
    p2.circle(avg, diff, size=6, color=color, alpha=0.6)
    figure_settings(p2)

    # 3. Time Series
    # p3 = figure(width=850, height=250, title=f"{title_prefix} Time Series Tracking",
    #             x_axis_label='Heart Beat Index', y_axis_label='SBP (mmHg)')
    # p3.output_backend = "svg"
    # p3.line(range(len(true_bp)), true_bp, color='black', line_dash='dashed', legend_label='Reference', line_width=2)
    # p3.scatter(range(len(pred_bp)), pred_bp, color=color, legend_label='Prediction', size=5)
    # p3.legend.location = "top_right"
    # figure_settings(p3)

    # return column(row(p1, p2), p3)
    return row(p1, p2)


def plot_timeseries_two_models(true_y, pred_bp_1, pred_bp_2, label1, label2):
    true_bp = pipeline.scaler_out.inverse_transform(true_y).flatten()
    # pred 已经反归一化了

    p = figure(width=900, height=300, title="Time Series Tracking",
               x_axis_label="Index", y_axis_label="SBP (mmHg)")
    p.output_backend = "svg"

    x = range(len(true_bp))
    p.line(x, true_bp, color="black", line_dash="dashed", line_width=2, legend_label="Ref")
    p.scatter(x, pred_bp_1, size=5, color=palettes.Colorblind8[5], legend_label=label1)
    p.scatter(x, pred_bp_2, size=5, color=palettes.Colorblind8[3], legend_label=label2)
    p.legend.location = "top_right"
    figure_settings(p)
    return p


def run_evaluation():
    print("\n>>> 加载模型进行评估...")
    try:
        model_pinn = tf.keras.models.load_model(os.path.join(MODEL_SAVE_DIR, "PINN_finetuned.h5"), compile=False)
        model_ct = tf.keras.models.load_model(os.path.join(MODEL_SAVE_DIR, "PINNfreqCT_finetuned.h5"), compile=False)
    except Exception as e:
        sys.exit(f"加载微调模型失败: {e}")

        # --- 定义噪声等级 ---
    # NOISE_LEVEL = 0.2
    # print(f"Applying noise level: {NOISE_LEVEL}")
    # 1. 复制一份数据以免污染原始数据
    # test1_noisy = test1_in.copy()

    # 2. 给时域数据加噪
    # 注意：PINN 用的是 beat_pinn (N, T, 1)，CT 用的是 beat_raw (N, T)
    # 我们需要在 numpy 层面加噪，然后重新封装成 Tensor

    # 获取原始 numpy 数据
    # raw_beat_1 = test1_in['beat_raw']  # (N, T)

    # 加噪
    # noisy_beat_1 = add_noise(raw_beat_1, NOISE_LEVEL).astype(np.float32)

    # 更新字典
    # test1_noisy['beat_raw'] = noisy_beat_1
    # test1_noisy['beat_pinn'] = tf.convert_to_tensor(
    #     noisy_beat_1[:, :, None], dtype=tf.float32
    # )
    # --- 实验 1: 跨时间 (Day 4) ---
    print("Evaluating Test Set 1 (Time Generalization)...")
    pred_pinn_t = evaluate(model_pinn, test1_in, 'PINN')
    pred_ct_t = evaluate(model_ct, test1_in, 'PINNfreqCT')  # 自动拼接时频
    layout_pinn_t = plot_analysis(test1_y,
                                  tf.convert_to_tensor(pipeline.scaler_out.transform(pred_pinn_t.reshape(-1, 1))),
                                  "PINN(Time)", palettes.Colorblind8[5])
    layout_ct_t = plot_analysis(test1_y, tf.convert_to_tensor(pipeline.scaler_out.transform(pred_ct_t.reshape(-1, 1))),
                                "PINNfreqCT(Time)", palettes.Colorblind8[3])
    save_svg_and_pdf(layout_pinn_t, "Result_TimeGen_PINN")
    save_svg_and_pdf(layout_ct_t, "Result_TimeGen_PINNfreqCT")

    # 新：Time Series 两模型对比图
    ts_t = plot_timeseries_two_models(test1_y, pred_pinn_t, pred_ct_t,
                                      label1="PINN", label2="PINNfreqCT")
    save_svg_and_pdf(ts_t, "TimeSeries_TimeGen_Compare")

    # --- 实验 2: 跨个体 (Sub 2) ---

    # # 1. 复制一份数据以免污染原始数据
    # test2_noisy = test2_in.copy()
    #
    # # 2. 给时域数据加噪
    # # 注意：PINN 用的是 beat_pinn (N, T, 1)，CT 用的是 beat_raw (N, T)
    # # 我们需要在 numpy 层面加噪，然后重新封装成 Tensor
    #
    # # 获取原始 numpy 数据
    # raw_beat_2 = test2_in['beat_raw']  # (N, T)
    #
    # # 加噪
    # noisy_beat_2 = add_noise(raw_beat_2, NOISE_LEVEL).astype(np.float32)
    #
    # # 更新字典
    # test2_noisy['beat_raw'] = noisy_beat_2
    # test2_noisy['beat_pinn'] = tf.convert_to_tensor(
    #     noisy_beat_2[:, :, None], dtype=tf.float32
    # )
    print("Evaluating Test Set 2 (Person Generalization)...")
    pred_pinn_p = evaluate(model_pinn, test2_in, 'PINN')
    pred_ct_p = evaluate(model_ct, test2_in, 'PINNfreqCT')

    layout_pinn_p = plot_analysis(test2_y,
                                  tf.convert_to_tensor(pipeline.scaler_out.transform(pred_pinn_p.reshape(-1, 1))),
                                  "PINN(Person)", palettes.Colorblind8[5])
    layout_ct_p = plot_analysis(test2_y, tf.convert_to_tensor(pipeline.scaler_out.transform(pred_ct_p.reshape(-1, 1))),
                                "PINNfreqCT(Person)", palettes.Colorblind8[3])

    save_svg_and_pdf(layout_pinn_p, "Result_PersonGen_PINN")
    save_svg_and_pdf(layout_ct_p, "Result_PersonGen_PINNfreqCT")

    ts_p = plot_timeseries_two_models(test2_y, pred_pinn_p, pred_ct_p, "PINN", "PINNfreqCT")
    save_svg_and_pdf(ts_p, "TimeSeries_PersonGen_Compare")

    print("\n所有评估完成，结果已保存至 fig/ 目录。")

if __name__ == "__main__":
    run_finetuning()
    # 2. 运行评估绘图
    run_evaluation()
