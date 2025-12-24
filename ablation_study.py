# =========================
# Ablation Study Script for DDoS Detection Framework
# Addresses Rev #2-18: Ablation Studies
# =========================

import os, json, time, random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, Input, callbacks
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc
)
from imblearn.over_sampling import SMOTE
from pyswarm import pso

# ---- Reproducibility ----
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

# ---- GPU Configuration ----
# Enable GPU memory growth to prevent TensorFlow from allocating all GPU memory at once
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU acceleration enabled! Found {len(gpus)} GPU(s)")
        print(f"   GPU devices: {[gpu.name for gpu in gpus]}")
        
        # Enable mixed precision for faster training (optional, comment out if issues)
        # tf.keras.mixed_precision.set_global_policy('mixed_float16')
        # print("   Mixed precision enabled for faster training")
    except RuntimeError as e:
        print(f"⚠️ GPU configuration error: {e}")
else:
    print("ℹ️ No GPU detected, using CPU")

# ---- Settings ----
BATCH_SIZE = 256
LATENT_DIM = 32
EPOCHS_WGAN = 150  # Reduced for ablation
EPOCHS_LSTM = 80   # Reduced for ablation
ES_PATIENCE_WGAN = 20
ES_PATIENCE_LSTM = 10
MIN_DELTA = 1e-4

# Dataset sampling (set to 1.0 to use full dataset, 0.5 for 50%, etc.)
DATASET_SAMPLE_FRACTION = 0.5  # Use 50% of data for faster experiments

RUN_TAG = time.strftime("%Y%m%d-%H%M%S")
OUTDIR = f"ablation_runs/ablation-{RUN_TAG}"
os.makedirs(OUTDIR, exist_ok=True)

# =========================
# Data Loading
# =========================
print("=" * 60)
print("ABLATION STUDY - DDoS Detection Framework")
print("=" * 60)

print("\nLoading datasets...")

# Load CIC-DDoS2019 from parquet files
DDOS_DIR = "cicddos2019_dataset"
BENIGN_PATH = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

if not os.path.exists(DDOS_DIR):
    print(f"⚠️ DDoS dataset directory not found: {DDOS_DIR}")
    print("Please ensure the cicddos2019_dataset folder exists in the PAPER CODE directory")
    exit(1)

if not os.path.exists(BENIGN_PATH):
    print(f"⚠️ Benign dataset file not found: {BENIGN_PATH}")
    print("Please ensure Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv exists in the PAPER CODE directory")
    exit(1)

# Load all parquet files from cicddos2019_dataset directory
print(f"Loading DDoS data from {DDOS_DIR}...")
ddos_files = [f for f in os.listdir(DDOS_DIR) if f.endswith('.parquet')]
if not ddos_files:
    print(f"⚠️ No parquet files found in {DDOS_DIR}")
    exit(1)

print(f"Found {len(ddos_files)} parquet files")
ddos_dfs = []
for i, file in enumerate(ddos_files, 1):
    file_path = os.path.join(DDOS_DIR, file)
    df = pd.read_parquet(file_path)
    ddos_dfs.append(df)
    print(f"  [{i}/{len(ddos_files)}] Loaded {file}: {len(df)} samples")

ddos_data = pd.concat(ddos_dfs, axis=0, ignore_index=True)
print(f"Total DDoS samples: {len(ddos_data)}")

# Load benign data
print(f"\nLoading benign data from {BENIGN_PATH}...")
benign_data = pd.read_csv(BENIGN_PATH)
print(f"Total benign samples: {len(benign_data)}")

# Ensure Label columns exist
if 'Label' not in ddos_data.columns:
    # For CIC-DDoS2019, check if there's a label column with different name
    label_cols = [col for col in ddos_data.columns if 'label' in col.lower()]
    if label_cols:
        ddos_data['Label'] = ddos_data[label_cols[0]]
    else:
        ddos_data['Label'] = 'Attack'

if 'Label' not in benign_data.columns:
    benign_data['Label'] = 'Benign'

# Find common columns
common_cols = list(set(ddos_data.columns).intersection(set(benign_data.columns)))
print(f"\nCommon columns: {len(common_cols)}")

ddos_data = ddos_data[common_cols]
benign_data = benign_data[common_cols]

# Combine datasets
data = pd.concat([ddos_data, benign_data], axis=0).reset_index(drop=True)
print(f"Combined dataset: {len(data)} total samples")

X = data.drop(columns=['Label'])
y = data['Label'].apply(lambda x: 0 if str(x).lower() == 'benign' else 1).astype(int)

print(f"Attack samples: {y.sum()}, Benign samples: {(y == 0).sum()}")

# Sample dataset if requested for faster experiments
if DATASET_SAMPLE_FRACTION < 1.0:
    print(f"\n🔽 Sampling {DATASET_SAMPLE_FRACTION*100:.0f}% of dataset for faster experiments...")
    from sklearn.model_selection import train_test_split as sample_split
    X, _, y, _ = sample_split(
        X, y, 
        train_size=DATASET_SAMPLE_FRACTION, 
        random_state=SEED, 
        stratify=y
    )
    print(f"Sampled dataset size: {len(y)} samples")
    print(f"Sampled Attack: {y.sum()} ({y.sum()/len(y)*100:.1f}%), Benign: {(y==0).sum()} ({(y==0).sum()/len(y)*100:.1f}%)")

# Check class distribution
attack_pct = (y.sum() / len(y)) * 100
benign_pct = ((y == 0).sum() / len(y)) * 100
print(f"Class distribution: Attack={attack_pct:.2f}%, Benign={benign_pct:.2f}%")

# Remove outliers via IQR
print("\nRemoving outliers...")
Q1, Q3 = X.quantile(0.25), X.quantile(0.75)
IQR = Q3 - Q1
mask = ~((X < (Q1 - 1.5*IQR)) | (X > (Q3 + 1.5*IQR))).any(axis=1)
X, y = X[mask], y[mask]
print(f"Samples after outlier removal: {len(y)}")

# Numeric cleanup - MORE LENIENT to preserve features
print("Cleaning features...")
X = X.apply(pd.to_numeric, errors='coerce')

# Only drop columns that are 100% null or have 0 variance
print(f"Features before cleanup: {X.shape[1]}")
X = X.loc[:, X.isnull().mean() < 0.95]  # Changed from 1.0 to 0.95 to be more lenient
print(f"Features after null removal: {X.shape[1]}")

# Check variance
variance_check = X.var()
constant_cols = variance_check[variance_check == 0].index
print(f"Removing {len(constant_cols)} constant columns")
X = X.loc[:, X.nunique() > 1]
print(f"Features after variance filter: {X.shape[1]}")

# Handle inf/nan
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.mean())

feature_names = list(X.columns)
n_features = X.shape[1]
print(f"Final feature count: {n_features}")

if n_features < 20:
    print(f"⚠️ WARNING: Only {n_features} features remain! Expected 70+")
    print("This may indicate dataset mismatch or aggressive feature filtering.")

# Scale
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split: Train / Val / Test = 60/20/20
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_scaled, y.values, test_size=0.20, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.25, random_state=SEED, stratify=y_train_full
)

print(f"\nData split: Train={len(y_train)}, Val={len(y_val)}, Test={len(y_test)}")
print(f"Train class dist: Attack={y_train.sum()}/{len(y_train)} ({y_train.sum()/len(y_train)*100:.1f}%)")
print(f"Features: {n_features}")

# =========================
# Model Builders
# =========================
@tf.keras.utils.register_keras_serializable(package="ablation")
class Attention(tf.keras.layers.Layer):
    def build(self, input_shape):
        feat_dim = int(input_shape[-1])
        self.W = self.add_weight(name="att_weight", shape=(feat_dim, 1),
                                 initializer="glorot_uniform", trainable=True)
        self.b = self.add_weight(name="att_bias", shape=(1,),
                                 initializer="zeros", trainable=True)
    def call(self, inputs):
        score = tf.nn.tanh(tf.matmul(inputs, self.W) + self.b)
        weights = tf.nn.softmax(score, axis=1)
        return tf.reduce_sum(inputs * weights, axis=1)


def build_lstm_only(n_features):
    """Config 1: LSTM Only - No WGAN, No Attention, No PSO"""
    inp = Input(shape=(1, n_features))
    x = layers.LSTM(256, return_sequences=True)(inp)
    x = layers.LSTM(128, return_sequences=False)(x)  # No attention
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_lstm_no_attention(n_features):
    """Config 2: WGAN + LSTM (No Attention)"""
    inp = Input(shape=(1, n_features))
    x = layers.LSTM(512, return_sequences=True)(inp)
    x = layers.LSTM(256, return_sequences=False)(x)  # No attention
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_lstm_with_attention(n_features):
    """Config 3 & 4: WGAN + LSTM + Attention"""
    inp = Input(shape=(1, n_features))
    x = layers.LSTM(512, return_sequences=True)(inp)
    x = layers.LSTM(256, return_sequences=True)(x)
    x = layers.Dropout(0.5)(x)
    x = Attention()(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


# =========================
# WGAN-GP Components
# =========================
def build_generator(latent_dim, output_dim):
    noise = Input(shape=(latent_dim,))
    x = layers.Dense(64, activation='relu')(noise)
    x = layers.Dense(128, activation='relu')(x)
    out = layers.Dense(output_dim, activation='tanh')(x)
    return models.Model(noise, out, name="Generator")


def build_discriminator(input_dim):
    inputs = Input(shape=(input_dim,))
    x = layers.Dense(128)(inputs)
    x = layers.LeakyReLU(0.01)(x)
    x = layers.Dropout(0.3)(x, training=True)
    x = layers.Dense(64)(x)
    x = layers.LeakyReLU(0.01)(x)
    out = layers.Dense(1)(x)
    return models.Model(inputs, out, name="Discriminator")


def train_wgan(X_train, epochs=EPOCHS_WGAN, patience=ES_PATIENCE_WGAN):
    """Train WGAN-GP and return augmented data + validation losses for convergence plot"""
    generator = build_generator(LATENT_DIM, n_features)
    discriminator = build_discriminator(n_features)
    
    g_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5, beta_2=0.999)
    d_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5, beta_2=0.999)
    
    dataset = tf.data.Dataset.from_tensor_slices(X_train.astype('float32')).shuffle(10000).batch(BATCH_SIZE)
    
    d_losses, g_losses, val_losses = [], [], []
    best_loss, patience_counter = float('inf'), 0
    
    for epoch in range(epochs):
        d_epoch, g_epoch, n = 0.0, 0.0, 0
        
        for real_batch in dataset:
            # Train discriminator
            for _ in range(5):
                noise = tf.random.normal([tf.shape(real_batch)[0], LATENT_DIM])
                fake = generator(noise, training=True)
                
                # Gradient penalty
                alpha = tf.random.uniform([tf.shape(real_batch)[0], 1], 0.0, 1.0)
                interpolated = alpha * real_batch + (1 - alpha) * fake
                
                with tf.GradientTape() as tape:
                    tape.watch(interpolated)
                    pred = discriminator(interpolated, training=True)
                grads = tape.gradient(pred, [interpolated])[0]
                grad_norms = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-12)
                gp = tf.reduce_mean(tf.square(grad_norms - 1.0))
                
                with tf.GradientTape() as tape:
                    real_out = discriminator(real_batch, training=True)
                    fake_out = discriminator(fake, training=True)
                    d_loss = tf.reduce_mean(fake_out) - tf.reduce_mean(real_out) + 10.0 * gp
                
                d_grads = tape.gradient(d_loss, discriminator.trainable_variables)
                d_opt.apply_gradients(zip(d_grads, discriminator.trainable_variables))
            
            # Train generator
            noise = tf.random.normal([tf.shape(real_batch)[0], LATENT_DIM])
            with tf.GradientTape() as tape:
                fake = generator(noise, training=True)
                fake_out = discriminator(fake, training=True)
                g_loss = -tf.reduce_mean(fake_out)
            
            g_grads = tape.gradient(g_loss, generator.trainable_variables)
            g_opt.apply_gradients(zip(g_grads, generator.trainable_variables))
            
            d_epoch += float(d_loss.numpy())
            g_epoch += float(g_loss.numpy())
            n += 1
        
        avg_d = d_epoch / max(1, n)
        avg_g = g_epoch / max(1, n)
        total = avg_d + avg_g
        
        d_losses.append(avg_d)
        g_losses.append(avg_g)
        
        # Compute validation loss (discriminator on held-out data)
        val_noise = tf.random.normal([min(1000, len(X_val)), LATENT_DIM])
        val_fake = generator(val_noise, training=False)
        val_real = X_val[:len(val_fake)].astype('float32')
        val_real_out = discriminator(val_real, training=False)
        val_fake_out = discriminator(val_fake, training=False)
        val_loss = float(tf.reduce_mean(val_fake_out) - tf.reduce_mean(val_real_out))
        val_losses.append(abs(val_loss))  # Use absolute for tracking
        
        if (epoch + 1) % 20 == 0:
            print(f"  WGAN Epoch {epoch+1}/{epochs} - D:{avg_d:.4f} G:{avg_g:.4f} Val:{val_loss:.4f}")
        
        # Early stopping
        if total < best_loss - MIN_DELTA:
            best_loss = total
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  WGAN Early stopping at epoch {epoch+1}")
                break
    
    # Generate synthetic samples
    noise = tf.random.normal([len(X_train), LATENT_DIM])
    synthetic = generator(noise, training=False).numpy()
    
    return synthetic, d_losses, g_losses, val_losses


def apply_pso_threshold(probs_val, y_val, probs_test):
    """Config 4: Apply PSO-optimized threshold"""
    def cost_fn(th):
        yhat = (probs_val >= th).astype(int)
        cm = confusion_matrix(y_val, yhat)
        TN, FP, FN, TP = cm.ravel()
        FPR = FP / (FP + TN + 1e-12)
        FNR = FN / (TP + FN + 1e-12)
        return 1.2 * FPR + 0.8 * FNR
    
    th_opt, _ = pso(lambda t: cost_fn(t[0]), [0.01], [0.99], swarmsize=10, maxiter=15)
    threshold = max(0.5, float(th_opt[0]))
    y_pred = (probs_test >= threshold).astype(int)
    return threshold, y_pred


def evaluate_model(y_true, y_pred, y_prob):
    """Compute evaluation metrics"""
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()
    
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score = auc(fpr, tpr)
    
    fpr_val = FP / (FP + TN + 1e-12)
    fnr_val = FN / (TP + FN + 1e-12)
    
    return {
        'Accuracy': acc,
        'F1-Score': f1,
        'Precision': prec,
        'Recall': rec,
        'AUC': auc_score,
        'FPR': fpr_val,
        'FNR': fnr_val
    }


# =========================
# Run Ablation Experiments
# =========================
results = []
wgan_val_losses = None  # Store for convergence plot

# ---- Config 1: LSTM Only ----
print("\n" + "="*60)
print("CONFIG 1: LSTM Only (No WGAN, No Attention, No PSO)")
print("="*60)

# Use original data without WGAN augmentation
# Apply SMOTE with intelligent sampling
train_attack_ratio = y_train.sum() / len(y_train)
print(f"Training set class distribution before SMOTE: {train_attack_ratio*100:.1f}% attack")

if 0.3 < train_attack_ratio < 0.7:
    print("Classes are relatively balanced, skipping SMOTE")
    X_train_bal, y_train_bal = X_train, y_train
else:
    print("Applying SMOTE to balance classes...")
    smote = SMOTE(random_state=SEED, sampling_strategy='auto')  # Let SMOTE decide
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE: {len(y_train_bal)} samples, {y_train_bal.sum()/len(y_train_bal)*100:.1f}% attack")

X_train_1 = X_train_bal.reshape((-1, 1, n_features))
X_val_1 = X_val.reshape((-1, 1, n_features))
X_test_1 = X_test.reshape((-1, 1, n_features))

model_1 = build_lstm_only(n_features)
cb_1 = [
    callbacks.EarlyStopping(monitor='val_loss', patience=ES_PATIENCE_LSTM, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]
model_1.fit(X_train_1, y_train_bal, epochs=EPOCHS_LSTM, batch_size=64,
            validation_data=(X_val_1, y_val), callbacks=cb_1, verbose=0)

y_prob_1 = model_1.predict(X_test_1, verbose=0).ravel()
y_pred_1 = (y_prob_1 >= 0.5).astype(int)  # Fixed threshold
metrics_1 = evaluate_model(y_test, y_pred_1, y_prob_1)
metrics_1['Config'] = 'LSTM Only'
results.append(metrics_1)
print(f"Results: Acc={metrics_1['Accuracy']:.4f}, F1={metrics_1['F1-Score']:.4f}, AUC={metrics_1['AUC']:.4f}")


# ---- Config 2: WGAN + LSTM (No Attention) ----
print("\n" + "="*60)
print("CONFIG 2: WGAN + LSTM (No Attention, No PSO)")
print("="*60)

print("Training WGAN-GP...")
synthetic, d_losses, g_losses, wgan_val_losses = train_wgan(X_train)

X_aug = np.vstack([X_train, synthetic])
y_aug = np.hstack([y_train, np.ones(len(synthetic))])

print(f"After WGAN augmentation: {len(y_aug)} samples, {y_aug.sum()/len(y_aug)*100:.1f}% attack")

# Apply SMOTE if needed
aug_attack_ratio = y_aug.sum() / len(y_aug)
if 0.3 < aug_attack_ratio < 0.7:
    print("Classes are relatively balanced after WGAN, skipping SMOTE")
    X_aug_bal, y_aug_bal = X_aug, y_aug
else:
    print("Applying SMOTE to further balance...")
    smote2 = SMOTE(random_state=SEED, sampling_strategy='auto')
    X_aug_bal, y_aug_bal = smote2.fit_resample(X_aug, y_aug)
    print(f"After SMOTE: {len(y_aug_bal)} samples, {y_aug_bal.sum()/len(y_aug_bal)*100:.1f}% attack")

X_train_2 = X_aug_bal.reshape((-1, 1, n_features))
model_2 = build_lstm_no_attention(n_features)
cb_2 = [
    callbacks.EarlyStopping(monitor='val_loss', patience=ES_PATIENCE_LSTM, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]
model_2.fit(X_train_2, y_aug_bal, epochs=EPOCHS_LSTM, batch_size=64,
            validation_data=(X_val_1, y_val), callbacks=cb_2, verbose=0)

y_prob_2 = model_2.predict(X_test_1, verbose=0).ravel()
y_pred_2 = (y_prob_2 >= 0.5).astype(int)
metrics_2 = evaluate_model(y_test, y_pred_2, y_prob_2)
metrics_2['Config'] = 'WGAN + LSTM'
results.append(metrics_2)
print(f"Results: Acc={metrics_2['Accuracy']:.4f}, F1={metrics_2['F1-Score']:.4f}, AUC={metrics_2['AUC']:.4f}")


# ---- Config 3: WGAN + LSTM + Attention (No PSO) ----
print("\n" + "="*60)
print("CONFIG 3: WGAN + LSTM + Attention (No PSO)")
print("="*60)

model_3 = build_lstm_with_attention(n_features)
cb_3 = [
    callbacks.EarlyStopping(monitor='val_loss', patience=ES_PATIENCE_LSTM, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]
model_3.fit(X_train_2, y_aug_bal, epochs=EPOCHS_LSTM, batch_size=64,
            validation_data=(X_val_1, y_val), callbacks=cb_3, verbose=0)

y_prob_3 = model_3.predict(X_test_1, verbose=0).ravel()
y_pred_3 = (y_prob_3 >= 0.5).astype(int)
metrics_3 = evaluate_model(y_test, y_pred_3, y_prob_3)
metrics_3['Config'] = 'WGAN + LSTM + Attention'
results.append(metrics_3)
print(f"Results: Acc={metrics_3['Accuracy']:.4f}, F1={metrics_3['F1-Score']:.4f}, AUC={metrics_3['AUC']:.4f}")


# ---- Config 4: Full Method (WGAN + LSTM + Attention + PSO) ----
print("\n" + "="*60)
print("CONFIG 4: Full Method (WGAN + LSTM + Attention + PSO)")
print("="*60)

# Reuse model_3 but apply PSO threshold
y_prob_val = model_3.predict(X_val_1, verbose=0).ravel()
y_prob_4 = model_3.predict(X_test_1, verbose=0).ravel()

print("Optimizing threshold with PSO...")
threshold, y_pred_4 = apply_pso_threshold(y_prob_val, y_val, y_prob_4)
print(f"Optimal threshold: {threshold:.4f}")

metrics_4 = evaluate_model(y_test, y_pred_4, y_prob_4)
metrics_4['Config'] = 'Full Method (Proposed)'
results.append(metrics_4)
print(f"Results: Acc={metrics_4['Accuracy']:.4f}, F1={metrics_4['F1-Score']:.4f}, AUC={metrics_4['AUC']:.4f}")


# =========================
# Save Results to Files
# =========================
results_df = pd.DataFrame(results)
cols_order = ['Config', 'Accuracy', 'F1-Score', 'Precision', 'Recall', 'AUC', 'FPR', 'FNR']
results_df = results_df[cols_order]

# Save to CSV
results_df.to_csv(os.path.join(OUTDIR, "ablation_results.csv"), index=False)

# =========================
# Write comprehensive report to text file
# =========================
report_path = os.path.join(OUTDIR, "ablation_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("=" * 70 + "\n")
    f.write("ABLATION STUDY REPORT - DDoS Detection Framework\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Timestamp: {RUN_TAG}\n")
    f.write(f"Random Seed: {SEED}\n")
    f.write(f"Output Directory: {OUTDIR}\n\n")
    
    f.write("-" * 70 + "\n")
    f.write("EXPERIMENTAL SETTINGS\n")
    f.write("-" * 70 + "\n")
    f.write(f"WGAN Epochs: {EPOCHS_WGAN}\n")
    f.write(f"LSTM Epochs: {EPOCHS_LSTM}\n")
    f.write(f"Batch Size: {BATCH_SIZE}\n")
    f.write(f"Latent Dimension: {LATENT_DIM}\n")
    f.write(f"Number of Features: {n_features}\n")
    f.write(f"Training Samples: {len(y_train)}\n")
    f.write(f"Validation Samples: {len(y_val)}\n")
    f.write(f"Test Samples: {len(y_test)}\n\n")
    
    f.write("-" * 70 + "\n")
    f.write("ABLATION CONFIGURATIONS\n")
    f.write("-" * 70 + "\n")
    f.write("Config 1: LSTM Only (No WGAN, No Attention, No PSO)\n")
    f.write("Config 2: WGAN + LSTM (No Attention, No PSO)\n")
    f.write("Config 3: WGAN + LSTM + Attention (No PSO)\n")
    f.write("Config 4: Full Method (WGAN + LSTM + Attention + PSO) [Proposed]\n\n")
    
    f.write("-" * 70 + "\n")
    f.write("RESULTS SUMMARY\n")
    f.write("-" * 70 + "\n\n")
    f.write(results_df.to_string(index=False))
    f.write("\n\n")
    
    f.write("-" * 70 + "\n")
    f.write("DETAILED METRICS PER CONFIGURATION\n")
    f.write("-" * 70 + "\n\n")
    for i, row in results_df.iterrows():
        f.write(f"Configuration: {row['Config']}\n")
        f.write(f"  Accuracy:  {row['Accuracy']:.6f}\n")
        f.write(f"  F1-Score:  {row['F1-Score']:.6f}\n")
        f.write(f"  Precision: {row['Precision']:.6f}\n")
        f.write(f"  Recall:    {row['Recall']:.6f}\n")
        f.write(f"  AUC:       {row['AUC']:.6f}\n")
        f.write(f"  FPR:       {row['FPR']:.6f}\n")
        f.write(f"  FNR:       {row['FNR']:.6f}\n\n")
    
    f.write("-" * 70 + "\n")
    f.write("IMPROVEMENT ANALYSIS\n")
    f.write("-" * 70 + "\n\n")
    baseline_acc = results_df.iloc[0]['Accuracy']
    baseline_f1 = results_df.iloc[0]['F1-Score']
    for i in range(1, len(results_df)):
        row = results_df.iloc[i]
        acc_imp = (row['Accuracy'] - baseline_acc) * 100
        f1_imp = (row['F1-Score'] - baseline_f1) * 100
        f.write(f"{row['Config']} vs Baseline (LSTM Only):\n")
        f.write(f"  Accuracy improvement: {acc_imp:+.2f}%\n")
        f.write(f"  F1-Score improvement: {f1_imp:+.2f}%\n\n")
    
    f.write("-" * 70 + "\n")
    f.write("LATEX TABLE (Copy to paper)\n")
    f.write("-" * 70 + "\n\n")
    f.write(r"\begin{table}[htbp]" + "\n")
    f.write(r"    \caption{Ablation Study Results}" + "\n")
    f.write(r"    \label{tab:ablation}" + "\n")
    f.write(r"    \centering" + "\n")
    f.write(r"    \begin{tabular}{@{}lccccc@{}}" + "\n")
    f.write(r"        \toprule" + "\n")
    f.write(r"        Configuration & Accuracy & F1-Score & Precision & Recall & AUC \\" + "\n")
    f.write(r"        \midrule" + "\n")
    for _, row in results_df.iterrows():
        f.write(f"        {row['Config']} & {row['Accuracy']:.4f} & {row['F1-Score']:.4f} & {row['Precision']:.4f} & {row['Recall']:.4f} & {row['AUC']:.4f} \\\\\n")
    f.write(r"        \bottomrule" + "\n")
    f.write(r"    \end{tabular}" + "\n")
    f.write(r"\end{table}" + "\n\n")
    
    f.write("-" * 70 + "\n")
    f.write("FILES GENERATED\n")
    f.write("-" * 70 + "\n")
    f.write(f"  - {os.path.join(OUTDIR, 'ablation_results.csv')}\n")
    f.write(f"  - {os.path.join(OUTDIR, 'ablation_report.txt')}\n")
    f.write(f"  - {os.path.join(OUTDIR, 'ablation_meta.json')}\n")
    f.write(f"  - {os.path.join(OUTDIR, 'wgan_convergence.png')}\n")
    f.write("\n" + "=" * 70 + "\n")
    f.write("END OF REPORT\n")
    f.write("=" * 70 + "\n")

print(f"\n" + "="*60)
print("ABLATION STUDY RESULTS")
print("="*60)
print("\n")
print(results_df.to_string(index=False))
print(f"\n✅ Results saved to: {os.path.join(OUTDIR, 'ablation_results.csv')}")
print(f"✅ Full report saved to: {report_path}")

# =========================
# WGAN Convergence Plot (Rev #2-16)
# =========================
if wgan_val_losses:
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(d_losses, label='Discriminator Loss', alpha=0.7)
    plt.plot(g_losses, label='Generator Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('WGAN Training Loss (Oscillations Expected)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(wgan_val_losses, label='Validation Loss', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('|Wasserstein Distance|')
    plt.title('WGAN Validation Loss (Convergence)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'wgan_convergence.png'), dpi=150)
    plt.close()
    print(f"✅ WGAN convergence plot saved to: {os.path.join(OUTDIR, 'wgan_convergence.png')}")

# Save metadata
with open(os.path.join(OUTDIR, "ablation_meta.json"), "w") as f:
    json.dump({
        "seed": SEED,
        "dataset_sample_fraction": DATASET_SAMPLE_FRACTION,
        "epochs_wgan": EPOCHS_WGAN,
        "epochs_lstm": EPOCHS_LSTM,
        "n_features": n_features,
        "train_size": len(y_train),
        "val_size": len(y_val),
        "test_size": len(y_test),
        "timestamp": RUN_TAG
    }, f, indent=2)

print(f"\n✅ Ablation study complete! All results saved to: {OUTDIR}")

