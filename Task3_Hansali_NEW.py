from sklearn.preprocessing import MinMaxScaler
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import mean_squared_error, mean_absolute_error
from preprocessing import impute, INDICATOR_COLUMNS
import matplotlib.pyplot as plt
import pandas as pd
import math
torch.manual_seed(42)
np.random.seed(42)

window_length = 10 
output_window = 5
train=0.70 
val= 0.15

data = pd.read_csv(r"C:\\Users\\Hansali\\Downloads\\world_bank_data_dev80-23++.csv")

#Imputation- Step 1
data_imputed = impute(data)

#Appendix C
def preprocess_data(data, input_window=window_length, output_window=output_window, indicator_columns=None,
                    train=train, val=val):
    target_var_index = indicator_columns.index("GDPpc_2017$")
    data = data[data["GDPpc_2017$"] > 0].reset_index(drop=True)  # Ignore GDP <= 0

    # Apply log transform to GDP globally
    data['GDPpc_2017$'] = np.log(data['GDPpc_2017$'])

    # Normalisation- MinMax scalar applied globally
    scaler = MinMaxScaler()
    data[indicator_columns] = scaler.fit_transform(data[indicator_columns])

    unique_countries = data['country'].unique()
    all_sequences = []

    for country in unique_countries:
        country_data = data[data['country'] == country].copy()

        #Sorting by year
        country_data = country_data.sort_values('date').reset_index(drop=True)
        n = len(country_data)

        #Building sequences on full country data using sliding window
        for start_idx in range(n - input_window - output_window + 1):
            input_seq  = country_data.iloc[start_idx : start_idx + input_window]
            output_seq = country_data.iloc[start_idx + input_window : start_idx + input_window + output_window]

            window_values = input_seq[indicator_columns].values
            target        = output_seq[indicator_columns].values[:, target_var_index]

            all_sequences.append({
                'country':    country,
                'date_start': input_seq['date'].iloc[0],
                'date_end':   input_seq['date'].iloc[-1],
                'sequence':   window_values,
                'target':     target,
            })

    #Spliting sequences chronologically
    n_seq      = len(all_sequences)
    train_end  = int(n_seq * train)
    val_end    = int(n_seq * (train + val))

    train_sequences = all_sequences[:train_end]
    val_sequences   = all_sequences[train_end:val_end]
    test_sequences  = all_sequences[val_end:]

    print(f"Sequences - Train: {len(train_sequences)}, Val: {len(val_sequences)}, Test: {len(test_sequences)}")

    #Combine sequences across countries
    train_df = pd.DataFrame(train_sequences)
    val_df   = pd.DataFrame(val_sequences)
    test_df  = pd.DataFrame(test_sequences)

    return train_df, val_df, test_df

# Preprocess the data
train_df, val_df, test_df = preprocess_data(
    data_imputed, input_window=window_length, output_window=output_window, indicator_columns=INDICATOR_COLUMNS,
    train=train, val=val
)
print(train_df.head())

# Stack sequences into single 3D arrays: (num_samples, 10, features)
X_train = np.stack(train_df['sequence'].values)
y_train = np.stack(train_df['target'].values)

X_val   = np.stack(val_df['sequence'].values)
y_val   = np.stack(val_df['target'].values)

X_test  = np.stack(test_df['sequence'].values)
y_test  = np.stack(test_df['target'].values)

print(f"X_train shape: {X_train.shape}")
print(f"X_val   shape: {X_val.shape}")
print(f"X_test  shape: {X_test.shape}")

# Dataset class
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# DataLoaders
train_dataset = TimeSeriesDataset(X_train, y_train)
val_dataset   = TimeSeriesDataset(X_val,   y_val)
test_dataset  = TimeSeriesDataset(X_test,  y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=64, shuffle=False)

nb_epochs = 60
def train_model(model, train_loader, val_loader, optimizer, criterion, epochs=nb_epochs):
    train_losses = []
    val_losses   = []
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                val_loss += criterion(outputs, y_batch).item()

        train_losses.append(train_loss / len(train_loader))
        val_losses.append(val_loss / len(val_loader))
        scheduler.step(val_losses[-1])

        if epoch % 10 == 0:
            print(f"Epoch {epoch+1}, Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}")

    return train_losses, val_losses


# Parameters
input_size  = 10
hidden_size = 64
num_layers  = 2
output_size = 5  # predicting next 5 years
criterion = nn.MSELoss()

# LSTM model
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.lstm    = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(0.2)
        self.fc      = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)

# CNN-LSTM model
class CNNLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(CNNLSTMModel, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_size, out_channels=32, kernel_size=2, padding=0)
        self.relu  = nn.ReLU()
        self.pool  = nn.MaxPool1d(kernel_size=2)
        self.lstm  = nn.LSTM(32, hidden_size, num_layers, batch_first=True)
        self.fc    = nn.Linear(hidden_size, output_size)
        self.skip  = nn.Linear(input_size, output_size)

    def forward(self, x):
        skip = self.skip(x[:, -1, :])
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]) + skip


# Transformer model
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)].unsqueeze(0)

class TransformerModel(nn.Module):
    def __init__(self, input_size, d_model, n_heads, num_layers, output_size, dropout=0.1):
        super().__init__()
        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model*4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc   = nn.Linear(d_model, output_size)
        self.skip = nn.Linear(input_size, output_size)

    def forward(self, x):
        skip = self.skip(x[:, -1, :])
        x = self.input_projection(x)
        x = self.pos_enc(x)
        x = self.drop(x)
        x = self.transformer_encoder(x)
        return self.fc(x[:, -1, :]) + skip

# LSTM
lstm_model = LSTMModel(input_size, hidden_size, num_layers, output_size)
optimizer  = torch.optim.Adam(lstm_model.parameters(), lr=0.001, weight_decay=1e-5)
lstm_train_losses, lstm_val_losses = train_model(lstm_model, train_loader, val_loader, optimizer, criterion)

# CNN-LSTM
cnn_lstm_model = CNNLSTMModel(input_size, hidden_size, num_layers, output_size)
optimizer = torch.optim.Adam(cnn_lstm_model.parameters(), lr=0.001, weight_decay=1e-5)
cnn_lstm_train_losses, cnn_lstm_val_losses = train_model(cnn_lstm_model, train_loader, val_loader, optimizer, criterion)

# Transformer
transformer_model = TransformerModel(
    input_size=input_size,
    d_model=64,
    n_heads=4,
    num_layers=2,
    output_size=output_size,
    dropout=0.1
)
optimizer = torch.optim.Adam(transformer_model.parameters(), lr=0.001, weight_decay=1e-5)
transformer_train_losses, transformer_val_losses = train_model(transformer_model, train_loader, val_loader, optimizer, criterion)

# Evaluation
def evaluate_model(model, test_loader):
    model.eval()
    predictions, actuals = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            predictions.append(model(X_batch).numpy())
            actuals.append(y_batch.numpy())
    predictions = np.concatenate(predictions)
    actuals     = np.concatenate(actuals)

    mse  = mean_squared_error(actuals, predictions)
    mae  = mean_absolute_error(actuals, predictions)
    mape = np.mean(np.abs((predictions - actuals) / (actuals + 1e-7))) * 100
    print(f"MSE: {mse:.4f} | MAE: {mae:.4f} | MAPE: {mape:.4f}%")
    return predictions, actuals, mse, mae, mape

print("\nLSTM:");        lstm_preds,        actuals, *_ = evaluate_model(lstm_model,        test_loader)
print("\nCNN-LSTM:");    cnn_lstm_preds,    _,       *_ = evaluate_model(cnn_lstm_model,    test_loader)
print("\nTransformer:"); transformer_preds, _,       *_ = evaluate_model(transformer_model, test_loader)


# Prediction vs Actual across test samples
plt.figure(figsize=(10, 5))
plt.plot(actuals.flatten(),          label='Actual',      color='black', linewidth=1)
plt.plot(lstm_preds.flatten(),        label='LSTM',        linestyle='--')
plt.plot(cnn_lstm_preds.flatten(),    label='CNN-LSTM',    linestyle='-.')
plt.plot(transformer_preds.flatten(), label='Transformer', linestyle=':')
plt.xlabel("Test Sample")
plt.ylabel("GDP (normalised)")
plt.title("GDP Forecast: Model Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Training vs Validation Loss Plot
plt.figure(figsize=(10, 5))
plt.plot(lstm_train_losses,        label="LSTM Train")
plt.plot(lstm_val_losses,          label="LSTM Val")
plt.plot(cnn_lstm_train_losses,    label="CNN-LSTM Train")
plt.plot(cnn_lstm_val_losses,      label="CNN-LSTM Val")
plt.plot(transformer_train_losses, label="Transformer Train")
plt.plot(transformer_val_losses,   label="Transformer Val")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()