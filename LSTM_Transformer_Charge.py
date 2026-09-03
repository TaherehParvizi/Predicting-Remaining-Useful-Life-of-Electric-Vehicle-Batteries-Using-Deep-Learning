import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, roc_auc_score
from scipy.integrate import trapezoid
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchtuples as tt
from pycox.models import CoxCC
from pycox.evaluation import EvalSurv
from survival_evaluation import d_calibration, l1
import statistics
from pycox.models import LogisticHazard, PMF, DeepHitSingle, CoxPH, MTLR
from sksurv.metrics import cumulative_dynamic_auc
import warnings
import math

# Filter out specific RuntimeWarnings from sksurv
warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="divide by zero encountered", category=RuntimeWarning)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class LSTMTransformerNet(nn.Module):
    """LSTM-Transformer hybrid network for survival analysis"""
    def __init__(self, in_features, num_nodes, out_features, batch_norm=True, dropout=0.1, 
                 lstm_layers=2, transformer_layers=2, nhead=8, seq_len=10):
        super(LSTMTransformerNet, self).__init__()
        self.in_features = in_features
        self.num_nodes = num_nodes
        self.out_features = out_features
        self.lstm_layers = lstm_layers
        self.transformer_layers = transformer_layers
        self.seq_len = seq_len
        self.d_model = num_nodes[0]
        
        # Input projection to create sequence
        self.input_proj = nn.Linear(in_features, self.d_model)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=False
        )
        
        # Positional encoding for transformer
        self.pos_encoder = PositionalEncoding(self.d_model)
        
        # Transformer encoder layers
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, transformer_layers)
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(self.d_model) if batch_norm else None
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        
        # MLP layers after transformer
        layers = []
        hidden_size = self.d_model
        
        for i in range(len(num_nodes) - 1):
            layers.append(nn.Linear(hidden_size if i == 0 else num_nodes[i], num_nodes[i + 1]))
            if batch_norm:
                layers.append(nn.BatchNorm1d(num_nodes[i + 1]))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            hidden_size = num_nodes[i + 1]
        
        # Output layer
        layers.append(nn.Linear(num_nodes[-1] if len(num_nodes) > 1 else self.d_model, out_features))
        
        self.mlp = nn.Sequential(*layers)
        
        # Attention pooling for sequence aggregation
        self.attention_pool = nn.MultiheadAttention(self.d_model, nhead, dropout=dropout, batch_first=True)
        self.query_token = nn.Parameter(torch.randn(1, 1, self.d_model))
        
    def forward(self, x):
        # x shape: (batch_size, features)
        batch_size = x.shape[0]
        
        # Project input and create artificial sequence
        x_proj = self.input_proj(x)  # (batch_size, d_model)
        
        # Create sequence by repeating and adding learnable variations
        x_seq = x_proj.unsqueeze(1).repeat(1, self.seq_len, 1)  # (batch_size, seq_len, d_model)
        
        # Add positional encoding variations to create meaningful sequence
        pos_variations = torch.randn(self.seq_len, self.d_model, device=x.device) * 0.1
        x_seq = x_seq + pos_variations.unsqueeze(0)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x_seq)  # (batch_size, seq_len, d_model)
        
        # Add positional encoding for transformer
        lstm_out = lstm_out.transpose(0, 1)  # (seq_len, batch_size, d_model)
        lstm_out = self.pos_encoder(lstm_out)
        lstm_out = lstm_out.transpose(0, 1)  # (batch_size, seq_len, d_model)
        
        # Transformer encoder
        transformer_out = self.transformer_encoder(lstm_out)  # (batch_size, seq_len, d_model)
        
        # Attention pooling to aggregate sequence
        query = self.query_token.expand(batch_size, -1, -1)  # (batch_size, 1, d_model)
        attended_out, _ = self.attention_pool(query, transformer_out, transformer_out)
        x = attended_out.squeeze(1)  # (batch_size, d_model)
        
        # Batch normalization
        if self.batch_norm is not None:
            x = self.batch_norm(x)
        
        # Dropout
        if self.dropout is not None:
            x = self.dropout(x)
        
        # MLP forward pass
        x = self.mlp(x)
        
        return x


path = path = r"C:\Users\Asus\Desktop\Master's thesis\Foundational paper\10\RUL-main\RUL-main\Toyota\newdata\charge.csv"

D = pd.read_csv(path)

x_cols = D.iloc[:, -32:].columns.tolist() 
event_col = ['label']  
time_col = ['value'] 

D = D[x_cols + event_col + time_col]

d = D.copy()

cols_standardize = d.columns.values.tolist()
n_exp = 30

if len(cols_standardize) > 4: 
    cols_standardize.pop(1)
    cols_standardize.pop(4)

CI = []
IBS = []
L1_hinge = []
AUC_scores = []

def train_val_test_stratified_split(df, stratify_colname='y', frac_train=0.6, frac_val=0.15, frac_test=0.25, random_state=None):
    if frac_train + frac_val + frac_test != 1.0:
        raise ValueError('fractions %f, %f, %f do not add up to 1.0' % (frac_train, frac_val, frac_test))
    if stratify_colname not in df.columns:
        raise ValueError('%s is not a column in the dataframe' % (stratify_colname))
    X = df # Contains all columns.
    y = df[[stratify_colname]] # Dataframe of just the column on which to stratify.
    df_train, df_temp, y_train, y_temp = train_test_split(X, y, stratify=y, test_size=(1.0 - frac_train), random_state=random_state)
    relative_frac_test = frac_test / (frac_val + frac_test)
    if relative_frac_test == 1.0:
        df_val, df_test, y_val, y_test = [], df_temp, [], y_temp
    else:
        df_val, df_test, y_val, y_test = train_test_split(df_temp, y_temp, stratify=y_temp, test_size=relative_frac_test, random_state=random_state)
    assert len(df) == len(df_train) + len(df_val) + len(df_test)
    return df_train, df_val, df_test

CI = []
IBS = []
L1_hinge = []
L1_margin = []

for i in range(n_exp):
    df_train, df_val, df_test = train_val_test_stratified_split(d, 'label', frac_train=0.8, frac_val=0.05, frac_test=0.15, random_state=10)
    
    # Use StandardScaler directly on feature columns
    scaler = StandardScaler()
    x_train = scaler.fit_transform(df_train[cols_standardize]).astype('float32')
    x_val = scaler.transform(df_val[cols_standardize]).astype('float32')
    x_test = scaler.transform(df_test[cols_standardize]).astype('float32')

    get_target = lambda df: (df['value'].values, df['label'].values)
    num_durations = 10
    labtrans = MTLR.label_transform(num_durations)
    y_train = labtrans.fit_transform(*get_target(df_train))
    y_val = labtrans.transform(*get_target(df_val))

    val = (x_val, y_val)
    durations_test, events_test = get_target(df_test)

    in_features = x_train.shape[1]
    out_features = labtrans.out_features
    num_nodes = [128, 64, 32]  # Larger network for transformer
    batch_norm = True
    dropout = 0.2
    lstm_layers = 2
    transformer_layers = 2
    nhead = 8
    seq_len = 8

    # Use custom LSTM-Transformer network
    net = LSTMTransformerNet(
        in_features=in_features, 
        num_nodes=num_nodes, 
        out_features=out_features, 
        batch_norm=batch_norm, 
        dropout=dropout, 
        lstm_layers=lstm_layers,
        transformer_layers=transformer_layers,
        nhead=nhead,
        seq_len=seq_len
    )

    # Use MTLR model with LSTM-Transformer network
    model = MTLR(net, tt.optim.Adam, duration_index=labtrans.cuts)

    batch_size = 128  # Smaller batch size for transformer
    lr_finder = model.lr_finder(x_train, y_train, batch_size, tolerance=6)
    lr_finder.get_best_lr()
    model.optimizer.set_lr(0.001)  # Lower learning rate for transformer

    epochs = 200
    callbacks = [tt.cb.EarlyStopping(patience=20)]
    model.fit(x_train, y_train, batch_size, epochs, callbacks, val_data=val, verbose=0)

    surv = model.interpolate(10).predict_surv_df(x_test)
    print(f"Experiment {i+1}/{n_exp} - Survival predictions shape: {surv.shape}")

    surv_df = pd.DataFrame(surv)

    surv_df.index.name = 'value'
    surv_df.columns.name = 'survival_function'

    surv_df.to_csv("./output/charge_LSTM_Transformer.csv", index=True)

    surv = model.interpolate(10).predict_surv_df(x_test)
    survival_predictions = pd.Series(trapezoid(surv.values.T, surv.index), index=df_test.index)
    l1_hinge = l1(df_test.value, df_test.label, survival_predictions, l1_type='hinge')
    l1_margin = l1(df_test.value, df_test.label, survival_predictions, df_train.value, df_train.label, l1_type='margin')

    ev = EvalSurv(surv, durations_test, events_test, censor_surv='km')
    c_index = ev.concordance_td('antolini')
    time_grid = np.linspace(durations_test.min(), durations_test.max(), 100)
    brier = ev.integrated_brier_score(time_grid)

    # Use a smaller, more stable set of evaluation times
    min_time, max_time = df_test['value'].min(), df_test['value'].max()
    eval_times = np.linspace(min_time, max_time, 20)  # Reduced from 362 to 20
    
    labels_train = np.array([(e, t) for e, t in zip(df_train['label'], df_train['value'])], dtype=[('label', 'bool'), ('value', 'float')])
    labels_test = np.array([(e, t) for e, t in zip(df_test['label'], df_test['value'])], dtype=[('label', 'bool'), ('value', 'float')])

    surv_times = surv.index.values
    
    auc_scores = []
    for eval_time in eval_times: 
        try:
            # Find the closest time point in survival function
            if eval_time < surv_times.min() or eval_time > surv_times.max():
                continue
                
            time_idx = np.searchsorted(surv_times, eval_time)
            if time_idx >= len(surv_times):
                time_idx = len(surv_times) - 1
            
            surv_values_at_eval_time = surv.iloc[time_idx].values
            estimated_risks = 1 - surv_values_at_eval_time

            # Check for valid risk estimates and add noise if all values are identical
            if np.min(estimated_risks) == np.max(estimated_risks) or len(np.unique(estimated_risks)) < 2:
                # Add small random noise to break ties when all risk scores are identical
                noise_scale = 1e-8
                noise = np.random.normal(0, noise_scale, size=estimated_risks.shape)
                estimated_risks = estimated_risks + noise
                
                # If still all identical after noise, skip this evaluation time
                if len(np.unique(estimated_risks)) < 2:
                    continue

            # Additional validation before AUC calculation
            # Check if there are events at this time point
            events_at_time = np.sum(labels_test['value'] <= eval_time)
            if events_at_time == 0 or events_at_time == len(labels_test):
                # Skip if no events or all events occurred before this time
                continue
            
            # Check for sufficient variation in risk scores
            risk_variance = np.var(estimated_risks)
            if risk_variance < 1e-10:
                # Add more noise if variance is too low
                noise_scale = 1e-6
                noise = np.random.normal(0, noise_scale, size=estimated_risks.shape)
                estimated_risks = estimated_risks + noise
            
            # Suppress warnings temporarily for this calculation
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with np.errstate(divide='ignore', invalid='ignore'):
                    auc = cumulative_dynamic_auc(labels_train, labels_test, estimated_risks, times=[eval_time])[0][0]
            
            # Only keep valid AUC scores
            if not np.isnan(auc) and not np.isinf(auc) and 0 <= auc <= 1:
                auc_scores.append(auc)
        except (ValueError, RuntimeWarning, ZeroDivisionError) as e:
            # Skip failed calculations
            continue
        except Exception as e:
            # Catch any other unexpected errors
            continue

    AUC_scores.append(np.mean(auc_scores) if auc_scores else 0.5) 

    CI.append(c_index)
    IBS.append(brier)
    L1_hinge.append(l1_hinge)
    L1_margin.append(l1_margin)

def safe_stat(data):
    return round(statistics.mean(data), 3), round(statistics.stdev(data), 3) if len(data) > 1 else (0.0, 0.0)

auc_mean, auc_std = safe_stat(AUC_scores) 

print('\n' + '='*50)
print('LSTM-TRANSFORMER MODEL - FINAL RESULTS')
print('='*50)
print('CI:', round(statistics.mean(CI), 3), '±', round(statistics.stdev(CI), 3))
print('IBS:', round(statistics.mean(IBS), 3), '±', round(statistics.stdev(IBS), 3))
print('L1_hinge:', round(statistics.mean(L1_hinge), 3), '±', round(statistics.stdev(L1_hinge), 3))
print('L1_margin:', round(statistics.mean(L1_margin), 3), '±', round(statistics.stdev(L1_margin), 3))
print(f'AUC: {auc_mean} ± {auc_std}')
print('='*50)



# ==========================================
# PLOTTING BLOCK (Final Version)
# ==========================================
import matplotlib.pyplot as plt
import os

# اطمینان از وجود پوشه output
if not os.path.exists("./output"):
    os.makedirs("./output")

# تنظیمات کلی نمودار
fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)

# --- اصلاح شده: فونت و سایز دقیقاً مشابه Time (Cycle) ---
# fontsize=14 و حذف weight='bold'
axes[0].set_ylabel('Survival Probability', fontsize=14, labelpad=10)

# تعداد نمونه‌ها
samples_per_plot = 7 
total_samples = surv.shape[1]
group_titles = ["G1", "G2", "G3", "G4"]

for i, ax in enumerate(axes):
    start_idx = i * 10 
    end_idx = start_idx + samples_per_plot
    
    if start_idx >= total_samples:
        break
        
    subset = surv.iloc[:, start_idx:end_idx]
    
    # رسم نمودار
    ax.plot(subset.index, subset.values, drawstyle='steps-post', linewidth=1.5, alpha=0.8)
    
    # تنظیمات استایل
    ax.set_title(group_titles[i], fontsize=16, pad=12, weight='medium')
    
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    ax.spines['top'].set_linewidth(1.2)
    
    ax.tick_params(axis='both', which='major', 
                   top=True, bottom=True, labeltop=False,
                   direction='in', length=6, width=1.2, labelsize=14)

    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    
    ax.set_xlim(0, 2400) 
    ax.set_xticks([0, 800, 1600, 2400]) 
    
    ax.grid(axis='y', linestyle=':', alpha=0.4)

# --- متن‌های پایین نمودار ---
fig.text(0.5, -0.01, 'LSTM_Transformer_MTLR', ha='center', va='top', fontsize=18, weight='bold')

# این همان متنی است که می‌خواهیم شبیه‌اش باشیم (fontsize=14)
fig.text(0.5, 0.04, 'Time (Cycle)', ha='center', va='bottom', fontsize=14)

# تنظیم حاشیه
plt.tight_layout()
plt.subplots_adjust(left=0.08, bottom=0.15) 

# ذخیره و نمایش
save_path = "./output/lstm_transformer_charge_survival.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Survival plot saved to: {save_path}")
plt.show()