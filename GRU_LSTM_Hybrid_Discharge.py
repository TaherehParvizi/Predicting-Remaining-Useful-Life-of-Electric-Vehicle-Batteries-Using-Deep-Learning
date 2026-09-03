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
import torchtuples as tt
from pycox.models import CoxCC
from pycox.evaluation import EvalSurv
from survival_evaluation import d_calibration, l1
import statistics
from pycox.models import LogisticHazard, PMF, DeepHitSingle, CoxPH, MTLR
from sksurv.metrics import cumulative_dynamic_auc
import warnings

# Filter out specific RuntimeWarnings from sksurv
warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="divide by zero encountered", category=RuntimeWarning)


# Hybrid GRU + LSTM network for survival analysis
class GRU_LSTM_HybridNet(nn.Module):
    def __init__(self, in_features, num_nodes, out_features, batch_norm=True, dropout=0.1, 
                 gru_layers=2, lstm_layers=2, bidirectional=False, fusion_method='concat'):
        super(GRU_LSTM_HybridNet, self).__init__()
        self.in_features = in_features
        self.num_nodes = num_nodes
        self.out_features = out_features
        self.gru_layers = gru_layers
        self.lstm_layers = lstm_layers
        self.bidirectional = bidirectional
        self.fusion_method = fusion_method  # 'concat', 'seq', 'attention'
        
        # Input projection layers for both branches
        self.gru_input_proj = nn.Linear(in_features, num_nodes[0])
        self.lstm_input_proj = nn.Linear(in_features, num_nodes[0])
        
        # GRU branch
        self.gru = nn.GRU(
            input_size=num_nodes[0],
            hidden_size=num_nodes[0],
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # LSTM branch
        self.lstm = nn.LSTM(
            input_size=num_nodes[0],
            hidden_size=num_nodes[0],
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Fusion layer dimensions
        hidden_size = num_nodes[0] * (2 if bidirectional else 1)
        
        if fusion_method == 'concat':
            fusion_dim = hidden_size * 2  # GRU + LSTM outputs concatenated
        elif fusion_method == 'add':
            fusion_dim = hidden_size  # Element-wise addition
        elif fusion_method == 'attention':
            fusion_dim = hidden_size
            # Attention mechanism
            self.attention_weights = nn.Linear(hidden_size * 2, 2)
            self.attention_softmax = nn.Softmax(dim=1)
        
        # Batch normalization for fusion output
        self.fusion_batch_norm = nn.BatchNorm1d(fusion_dim) if batch_norm else None
        
        # Dropout for fusion output
        self.fusion_dropout = nn.Dropout(dropout) if dropout > 0 else None
        
        # MLP layers after fusion
        layers = []
        current_dim = fusion_dim
        
        for i in range(len(num_nodes) - 1):
            layers.append(nn.Linear(current_dim, num_nodes[i + 1]))
            if batch_norm:
                layers.append(nn.BatchNorm1d(num_nodes[i + 1]))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = num_nodes[i + 1]
        
        # Output layer
        layers.append(nn.Linear(current_dim, out_features))
        
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, x):
        # x shape: (batch_size, features)
        batch_size = x.shape[0]
        
        # Project input for both branches
        gru_input = self.gru_input_proj(x)
        lstm_input = self.lstm_input_proj(x)
        
        # Reshape for RNN: (batch_size, seq_len=1, features)
        gru_input = gru_input.unsqueeze(1)
        lstm_input = lstm_input.unsqueeze(1)
        
        # GRU forward pass
        gru_out, _ = self.gru(gru_input)
        gru_out = gru_out[:, -1, :]  # Take last output
        
        # LSTM forward pass
        lstm_out, _ = self.lstm(lstm_input)
        lstm_out = lstm_out[:, -1, :]  # Take last output
        
        # Fusion of GRU and LSTM outputs
        if self.fusion_method == 'concat':
            fused = torch.cat([gru_out, lstm_out], dim=1)
        elif self.fusion_method == 'add':
            fused = gru_out + lstm_out
        elif self.fusion_method == 'attention':
            # Attention-based fusion
            combined = torch.cat([gru_out, lstm_out], dim=1)
            attention_scores = self.attention_softmax(self.attention_weights(combined))
            gru_weight = attention_scores[:, 0:1]
            lstm_weight = attention_scores[:, 1:2]
            fused = gru_weight * gru_out + lstm_weight * lstm_out
        
        # Apply batch normalization and dropout to fused output
        if self.fusion_batch_norm is not None:
            fused = self.fusion_batch_norm(fused)
        
        if self.fusion_dropout is not None:
            fused = self.fusion_dropout(fused)
        
        # MLP forward pass
        output = self.mlp(fused)
        
        return output


# Alternative: Sequential GRU-LSTM model
class Sequential_GRU_LSTM_Net(nn.Module):
    def __init__(self, in_features, num_nodes, out_features, batch_norm=True, dropout=0.1, 
                 gru_layers=1, lstm_layers=1, bidirectional=False):
        super(Sequential_GRU_LSTM_Net, self).__init__()
        self.in_features = in_features
        self.num_nodes = num_nodes
        self.out_features = out_features
        
        # Input projection
        self.input_proj = nn.Linear(in_features, num_nodes[0])
        
        # GRU layer (first)
        self.gru = nn.GRU(
            input_size=num_nodes[0],
            hidden_size=num_nodes[0],
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # LSTM layer (second, processes GRU output)
        lstm_input_size = num_nodes[0] * (2 if bidirectional else 1)
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=num_nodes[0],
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Batch normalization
        final_hidden_size = num_nodes[0] * (2 if bidirectional else 1)
        self.batch_norm = nn.BatchNorm1d(final_hidden_size) if batch_norm else None
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        
        # MLP layers
        layers = []
        current_dim = final_hidden_size
        
        for i in range(len(num_nodes) - 1):
            layers.append(nn.Linear(current_dim, num_nodes[i + 1]))
            if batch_norm:
                layers.append(nn.BatchNorm1d(num_nodes[i + 1]))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = num_nodes[i + 1]
        
        # Output layer
        layers.append(nn.Linear(current_dim, out_features))
        
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, x):
        # x shape: (batch_size, features)
        batch_size = x.shape[0]
        
        # Project input
        x = self.input_proj(x)
        
        # Reshape for RNN: (batch_size, seq_len=1, features)
        x = x.unsqueeze(1)
        
        # GRU forward pass
        gru_out, _ = self.gru(x)
        
        # LSTM forward pass (processes GRU output)
        lstm_out, _ = self.lstm(gru_out)
        
        # Take the last output: (batch_size, hidden_size)
        x = lstm_out[:, -1, :]
        
        # Batch normalization
        if self.batch_norm is not None:
            x = self.batch_norm(x)
        
        # Dropout
        if self.dropout is not None:
            x = self.dropout(x)
        
        # MLP forward pass
        x = self.mlp(x)
        
        return x


def run_hybrid_model(model_type='parallel', fusion_method='concat'):
    """
    Run the hybrid GRU+LSTM model
    model_type: 'parallel' or 'sequential'
    fusion_method: 'concat' , 'attention' (only for parallel)
    """
    
    path = path = r"C:\Users\Asus\Desktop\Master's thesis\Foundational paper\10\RUL-main\RUL-main\Toyota\newdata\discharge.csv"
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
    AUC_scores = []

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
        num_nodes = [64, 32]
        batch_norm = True
        dropout = 0.2
        gru_layers = 2
        lstm_layers = 2
        bidirectional = False

        # Choose model type
        if model_type == 'parallel':
            net = GRU_LSTM_HybridNet(
                in_features, num_nodes, out_features, batch_norm, dropout, 
                gru_layers, lstm_layers, bidirectional, fusion_method
            )
        else:  # sequential
            net = Sequential_GRU_LSTM_Net(
                in_features, num_nodes, out_features, batch_norm, dropout, 
                gru_layers, lstm_layers, bidirectional
            )

        # Use MTLR model with hybrid network
        model = MTLR(net, tt.optim.Adam, duration_index=labtrans.cuts)

        batch_size = 256
        lr_finder = model.lr_finder(x_train, y_train, batch_size, tolerance=6)
        lr_finder.get_best_lr()
        model.optimizer.set_lr(0.01)

        epochs = 300
        callbacks = [tt.cb.EarlyStopping()]
        model.fit(x_train, y_train, batch_size, epochs, callbacks, val_data=val, verbose=0)

        surv = model.interpolate(10).predict_surv_df(x_test)
        print(f"Experiment {i+1}/{n_exp} - Survival predictions shape: {surv.shape}")

        # Save results (FIXED)
        surv_df = pd.DataFrame(surv)
        surv_df.index.name = 'value'
        surv_df.columns.name = 'survival_function'
        
        # Ensure directory exists
        if not os.path.exists("./output"):
            os.makedirs("./output")
            
        f_method_str = fusion_method if model_type == 'parallel' else 'seq'
        output_filename = f"./output/discharge_GRU_LSTM_{model_type}_{f_method_str}.csv"
        surv_df.to_csv(output_filename, index=True)

        # Calculate metrics
        survival_predictions = pd.Series(trapezoid(surv.values.T, surv.index), index=df_test.index)
        l1_hinge = l1(df_test.value, df_test.label, survival_predictions, l1_type='hinge')
        l1_margin = l1(df_test.value, df_test.label, survival_predictions, df_train.value, df_train.label, l1_type='margin')

        ev = EvalSurv(surv, durations_test, events_test, censor_surv='km')
        c_index = ev.concordance_td('antolini')
        time_grid = np.linspace(durations_test.min(), durations_test.max(), 100)
        brier = ev.integrated_brier_score(time_grid)

        # AUC calculation with noise addition to break ties
        min_time, max_time = df_test['value'].min(), df_test['value'].max()
        time_range = max_time - min_time
        eval_times = np.linspace(min_time + 0.1 * time_range, max_time - 0.1 * time_range, 20)
        
        labels_train = np.array([(e, t) for e, t in zip(df_train['label'], df_train['value'])], dtype=[('label', 'bool'), ('value', 'float')])
        labels_test = np.array([(e, t) for e, t in zip(df_test['label'], df_test['value'])], dtype=[('label', 'bool'), ('value', 'float')])

        surv_times = surv.index.values
        
        auc_scores = []
        
        # Suppress warnings temporarily
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            
            for eval_time in eval_times: 
                try:
                    if eval_time < surv_times.min() or eval_time > surv_times.max():
                        continue
                        
                    time_idx = np.searchsorted(surv_times, eval_time)
                    if time_idx >= len(surv_times):
                        time_idx = len(surv_times) - 1
                    
                    surv_values_at_eval_time = surv.iloc[time_idx].values
                    estimated_risks = 1 - surv_values_at_eval_time

                    # Add small noise to break ties when all risk scores are identical
                    if len(np.unique(estimated_risks)) < len(estimated_risks) * 0.8:
                        noise = np.random.normal(0, 1e-8, len(estimated_risks))
                        estimated_risks = estimated_risks + noise
                    
                    # Ensure risks are in valid range [0, 1]
                    estimated_risks = np.clip(estimated_risks, 1e-8, 1 - 1e-8)

                    if np.min(estimated_risks) == np.max(estimated_risks) or len(np.unique(estimated_risks)) < 2:
                        continue  

                    auc = cumulative_dynamic_auc(labels_train, labels_test, estimated_risks, times=[eval_time])[0][0]
                    if not np.isnan(auc) and not np.isinf(auc) and 0 <= auc <= 1:
                        auc_scores.append(auc)
                except Exception as e:
                    continue

        AUC_scores.append(np.mean(auc_scores) if auc_scores else 0.5) 

        CI.append(c_index)
        IBS.append(brier)
        L1_hinge.append(l1_hinge)
        L1_margin.append(l1_margin)

    def safe_stat(data):
        return round(statistics.mean(data), 3), round(statistics.stdev(data), 3) if len(data) > 1 else (0.0, 0.0)

    auc_mean, auc_std = safe_stat(AUC_scores)

    print('\n' + '='*60)
    print(f'HYBRID GRU+LSTM MODEL ({model_type.upper()}) - FINAL RESULTS')
    if model_type == 'parallel':
        print(f'Fusion Method: {fusion_method.upper()}')
    print('='*60)
    print('CI:', round(statistics.mean(CI), 3), '±', round(statistics.stdev(CI), 3))
    print('IBS:', round(statistics.mean(IBS), 3), '±', round(statistics.stdev(IBS), 3))
    print('L1_hinge:', round(statistics.mean(L1_hinge), 3), '±', round(statistics.stdev(L1_hinge), 3))
    print('L1_margin:', round(statistics.mean(L1_margin), 3), '±', round(statistics.stdev(L1_margin), 3))
    print(f'AUC: {auc_mean} ± {auc_std}')
    print('='*60)

    

    # ==========================================
    # PLOTTING BLOCK (Discharge Version - Final Style)
    # ==========================================
    import matplotlib.pyplot as plt

    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)

    
    axes[0].set_ylabel('Survival Probability', fontsize=14, labelpad=10)

    
    samples_per_plot = 7 
    total_samples = surv.shape[1]
    group_titles = ["G1", "G2", "G3", "G4"]

    for i, ax in enumerate(axes):
        start_idx = i * 10 
        end_idx = start_idx + samples_per_plot
        
        if start_idx >= total_samples:
            break
            
        subset = surv.iloc[:, start_idx:end_idx]
        
        
        ax.plot(subset.index, subset.values, drawstyle='steps-post', linewidth=1.5, alpha=0.8)
        
        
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

    
    
    
    if model_type == 'parallel':
        plot_label = f"Hybrid Parallel ({fusion_method})"
        file_suffix = f"parallel_{fusion_method}"
    else:
        plot_label = "Hybrid Sequential"
        file_suffix = "sequential"
        
    
    fig.text(0.5, -0.01, plot_label, ha='center', va='top', fontsize=18, weight='bold')

    
    fig.text(0.5, 0.04, 'Time (Cycle)', ha='center', va='bottom', fontsize=14)

    
    plt.tight_layout()
    plt.subplots_adjust(left=0.08, bottom=0.15)

    
    save_path = f"./output/discharge_hybrid_survival_{file_suffix}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Plot saved to: {save_path}")
    # ==========================================


if __name__ == "__main__":
    # Run different configurations
    print("Running Parallel GRU+LSTM with Concatenation Fusion...")
    run_hybrid_model(model_type='parallel', fusion_method='concat')
    
    print("\n" + "="*80 + "\n")
    
    print("Running Parallel GRU+LSTM with Attention Fusion...")
    run_hybrid_model(model_type='parallel', fusion_method='attention')
    
    print("\n" + "="*80 + "\n")
    
    print("Running Sequential GRU→LSTM Model...")
    run_hybrid_model(model_type='sequential')