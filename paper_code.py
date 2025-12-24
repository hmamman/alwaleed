# =========================
# v62 — DDoS Pipeline + Robust SHAP + Research-grade training
# =========================

# ---- Imports & Reproducibility ----
import os, json, time, random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, Input, callbacks
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score, brier_score_loss
)
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from pyswarm import pso
import shap

# ---- Versioning ----
SEED = 42
VERSION = 62
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

RUN_TAG = time.strftime("%Y%m%d-%H%M%S")
OUTDIR  = f"runs/v{VERSION}-{RUN_TAG}"
os.makedirs(OUTDIR, exist_ok=True)

# ---- Basic settings (Research-friendly) ----
BATCH_SIZE = 256
LATENT_DIM = 32
EPOCHS_WGAN        = 300
EPOCHS_LSTM        = 120
EPOCHS_CNN         = 80
EPOCHS_TRANSFORMER = 100
ES_PATIENCE_MAIN = 12
ES_PATIENCE_WGAN = 30
LR_PATIENCE      = 6
MIN_DELTA        = 1e-4

# Loss weights (will be optimized by PSO)
L1, L2, L3 = 1.0, 5.0, 2.0

# =========================
# Load + prepare data
# =========================
print("Loading datasets...")
ddos_data   = pd.read_csv("cicddos2019_dataset.csv")
benign_data = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

if 'Label' not in ddos_data.columns:   ddos_data['Label']   = 'Attack'
if 'Label' not in benign_data.columns: benign_data['Label'] = 'Benign'

common_cols  = list(set(ddos_data.columns).intersection(set(benign_data.columns)))
ddos_data    = ddos_data[common_cols]
benign_data  = benign_data[common_cols]
data         = pd.concat([ddos_data, benign_data], axis=0).reset_index(drop=True)

X = data.drop(columns=['Label'])
y = data['Label'].apply(lambda x: 0 if str(x).lower() == 'benign' else 1).astype(int)

# Remove outliers via IQR (عمودياً)
Q1, Q3 = X.quantile(0.25), X.quantile(0.75)
IQR    = Q3 - Q1
mask   = ~((X < (Q1 - 1.5*IQR)) | (X > (Q3 + 1.5*IQR))).any(axis=1)
X, y   = X[mask], y[mask]

# Numeric cleanup
X = X.apply(pd.to_numeric, errors='coerce')
X = X.loc[:, X.isnull().mean() < 1.0]
X = X.loc[:, X.nunique() > 1]
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.mean())
assert np.isfinite(X.to_numpy()).all(), "There are still invalid values!"
feature_names = list(X.columns)

# Scale
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Strict split: Train / Val / Test = 60/20/20
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.25, random_state=SEED, stratify=y_train_full
)

with open(os.path.join(OUTDIR, "split_meta.json"), "w") as f:
    json.dump({
        "version": VERSION, "seed": SEED,
        "splits": {"train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test))},
        "scaler": "MinMaxScaler", "timestamp": RUN_TAG
    }, f, indent=2)

# =========================
# WGAN-GP (MoE Generator + Bayesian Disc) + PSO on TRAIN only
# =========================
def build_moe_generator(latent_dim, output_dim, n_experts=3):
    noise   = Input(shape=(latent_dim,))
    experts = [layers.Dense(64, activation='relu')(noise) for _ in range(n_experts)]
    merged  = layers.Average()(experts)
    x = layers.Dense(128, activation='relu')(merged)
    out = layers.Dense(output_dim, activation='tanh')(x)
    return models.Model(noise, out, name="MoE_Generator")

def build_bayesian_discriminator(input_dim):
    inputs = Input(shape=(input_dim,))
    x = layers.Dense(128)(inputs); x = layers.LeakyReLU(0.01)(x)
    x = layers.Dropout(0.3)(x, training=True)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(64)(x); x = layers.LeakyReLU(0.01)(x)
    outputs = layers.Dense(1)(x)
    return models.Model(inputs, outputs, name="Bayesian_Discriminator")

generator     = build_moe_generator(LATENT_DIM, X_train.shape[1])
discriminator = build_bayesian_discriminator(X_train.shape[1])

g_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5, beta_2=0.999, clipvalue=1.0)
d_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5, beta_2=0.999, clipvalue=1.0)

def gradient_penalty(real, fake):
    alpha = tf.random.uniform([tf.shape(real)[0], 1], 0.0, 1.0)
    interpolated = alpha*real + (1 - alpha)*fake
    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        pred = discriminator(interpolated, training=True)
    grads = tape.gradient(pred, [interpolated])[0]
    grad_norms = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-12)
    return tf.reduce_mean(tf.square(grad_norms - 1.0))

# ثابت لتقليل الكلفة
feature_extractor = models.Model(discriminator.input, discriminator.layers[-2].output)

@tf.function
def _is_finite(x):
    return tf.reduce_all(tf.math.is_finite(x))

@tf.function
def train_discriminator(real_data, l1_tf):
    l1_tf = tf.cast(l1_tf, tf.float32)
    noise = tf.random.normal([tf.shape(real_data)[0], LATENT_DIM])
    fake  = generator(noise, training=True)
    with tf.GradientTape() as tape:
        real_out = discriminator(real_data, training=True)
        fake_out = discriminator(fake, training=True)
        d_loss   = tf.reduce_mean(fake_out) - tf.reduce_mean(real_out)
        gp       = gradient_penalty(real_data, fake)
        total    = d_loss + l1_tf * gp
        total = tf.where(tf.math.is_finite(total), total, tf.constant(0.0, dtype=total.dtype))
    grads = tape.gradient(total, discriminator.trainable_variables)
    grads = [tf.clip_by_norm(g, 1.0) if g is not None else None for g in grads]
    d_optimizer.apply_gradients([(g, v) for g, v in zip(grads, discriminator.trainable_variables) if g is not None])
    return total

@tf.function
def train_generator(real_batch, l1_tf, l2_tf, l3_tf):
    l1_tf = tf.cast(l1_tf, tf.float32)
    l2_tf = tf.cast(l2_tf, tf.float32)
    l3_tf = tf.cast(l3_tf, tf.float32)
    bs = tf.shape(real_batch)[0]
    noise = tf.random.normal([bs, LATENT_DIM])
    with tf.GradientTape() as tape:
        fake = generator(noise, training=True)
        fake_out = discriminator(fake, training=True)
        real_feat = feature_extractor(real_batch, training=False)
        fake_feat = feature_extractor(fake, training=False)
        feature_loss   = tf.reduce_mean(tf.abs(fake_feat - real_feat))
        recon_loss     = tf.reduce_mean(tf.square(fake - real_batch))
        diversity_loss = tf.reduce_mean(tf.math.reduce_std(fake, axis=0))
        diversity_loss = tf.clip_by_value(diversity_loss, 0.0, 1.0)  # صمام أمان
        wgan_loss = -tf.reduce_mean(fake_out)
        total = wgan_loss + l1_tf*feature_loss + l2_tf*recon_loss - l3_tf*diversity_loss
        total = tf.where(tf.math.is_finite(total), total, tf.constant(0.0, dtype=total.dtype))
    grads = tape.gradient(total, generator.trainable_variables)
    g_optimizer.apply_gradients([(g, v) for g, v in zip(grads, generator.trainable_variables) if g is not None])
    return total

def objective_function(params):
    l1_, l2_, l3_ = [float(p) for p in params]
    dataset = tf.data.Dataset.from_tensor_slices(X_train.astype('float32')).shuffle(10000, seed=SEED).batch(BATCH_SIZE)
    d_epoch, g_epoch, n = 0.0, 0.0, 0
    for real_batch in dataset.take(10):
        for _ in range(5):
            d_loss = train_discriminator(real_batch, tf.constant(l1_, dtype=tf.float32))
        g_loss = train_generator(real_batch,
                                 tf.constant(l1_, dtype=tf.float32),
                                 tf.constant(l2_, dtype=tf.float32),
                                 tf.constant(l3_, dtype=tf.float32))
        d_epoch += float(d_loss.numpy()); g_epoch += float(g_loss.numpy()); n += 1
    return (d_epoch + g_epoch)/max(1, n)

print("Optimizing WGAN parameters with PSO...")
lb, ub = [0.1, 0.5, 0.1], [15.0, 20.0, 15.0]
optimal_params, optimal_value = pso(objective_function, lb, ub, swarmsize=12, maxiter=25)
L1, L2, L3 = [float(optimal_params[i]) for i in range(3)]
print(f"Optimal Parameters: L1={L1:.4f}, L2={L2:.4f}, L3={L3:.4f}")
print(f"Optimal Loss: {optimal_value:.4f}")

# Checkpoints
ckpt_g = tf.train.Checkpoint(model=generator, optimizer=g_optimizer)
ckpt_d = tf.train.Checkpoint(model=discriminator, optimizer=d_optimizer)
ckpt_mgr_g = tf.train.CheckpointManager(ckpt_g, os.path.join(OUTDIR, "ckpt_g"), max_to_keep=1)
ckpt_mgr_d = tf.train.CheckpointManager(ckpt_d, os.path.join(OUTDIR, "ckpt_d"), max_to_keep=1)

# Train WGAN on TRAIN only
dataset = tf.data.Dataset.from_tensor_slices(X_train.astype('float32')).shuffle(10000, seed=SEED).batch(BATCH_SIZE)
best_loss, patience_counter = float('inf'), 0
for epoch in range(EPOCHS_WGAN):
    d_epoch, g_epoch, n = 0.0, 0.0, 0
    for real_batch in dataset:
        for _ in range(5):
            d_loss = train_discriminator(real_batch, tf.constant(L1, dtype=tf.float32))
        g_loss = train_generator(real_batch,
                                 tf.constant(L1, dtype=tf.float32),
                                 tf.constant(L2, dtype=tf.float32),
                                 tf.constant(L3, dtype=tf.float32))
        d_epoch += float(d_loss.numpy()); g_epoch += float(g_loss.numpy()); n += 1
    avg_d, avg_g = d_epoch/max(1,n), g_epoch/max(1,n)
    total = avg_d + avg_g
    print(f"Epoch {epoch+1}/{EPOCHS_WGAN} - D: {avg_d:.4f}  G: {avg_g:.4f}  total:{total:.4f}")

    # NaN guard on epoch aggregate
    if not np.isfinite(total):
        print("⚠️ NaN detected in WGAN losses — restoring best and stopping.")
        break

    if total < best_loss - MIN_DELTA:
        best_loss = total; patience_counter = 0
        ckpt_mgr_g.save(); ckpt_mgr_d.save()
    else:
        patience_counter += 1
        if patience_counter >= ES_PATIENCE_WGAN:
            print(f"Early stopping WGAN at epoch {epoch+1}")
            break

# Restore best G
ckpt_g.restore(ckpt_mgr_g.latest_checkpoint).expect_partial()

# =========================
# Augment + SMOTE (TRAIN only)
# =========================
print("Generating synthetic DDoS samples...")
noise = tf.random.normal([len(X_train), LATENT_DIM])
fake  = generator(noise, training=False).numpy()
fake_labels = np.ones(len(fake))

X_aug = np.vstack([X_train, fake]); y_aug = np.hstack([y_train, fake_labels])

print("Applying SMOTE to balance TRAIN...")
smote = SMOTE(random_state=SEED, sampling_strategy=0.8)
X_aug_balanced, y_aug_balanced = smote.fit_resample(X_aug, y_aug)

# Prepare shapes for DL models
X_train_LSTM = X_aug_balanced.reshape((X_aug_balanced.shape[0], 1, X_aug_balanced.shape[1]))
X_val_LSTM   = X_val.reshape((X_val.shape[0], 1, X_val.shape[1]))
X_test_LSTM  = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

X_train_CNN  = X_aug_balanced.reshape((X_aug_balanced.shape[0], X_aug_balanced.shape[1], 1))
X_val_CNN    = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
X_test_CNN   = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# =========================
# Common callbacks
# =========================
def common_callbacks(name):
    return [
        callbacks.ModelCheckpoint(
            filepath=os.path.join(OUTDIR, f"best_{name}_v{VERSION}.keras"),
            monitor="val_loss", save_best_only=True, save_weights_only=False, verbose=0
        ),
        callbacks.EarlyStopping(
            monitor="val_loss", patience=ES_PATIENCE_MAIN, restore_best_weights=True,
            min_delta=MIN_DELTA, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=LR_PATIENCE, min_lr=1e-6, verbose=1
        )
    ]

# =========================
# Attention-like layers (registered for serialization)
# =========================
@tf.keras.utils.register_keras_serializable(package="custom")
class Attention(tf.keras.layers.Layer):
    def build(self, input_shape):
        feat_dim = int(input_shape[-1])
        self.W = self.add_weight(
            name="att_weight",
            shape=(feat_dim, 1),
            initializer=tf.keras.initializers.GlorotUniform(),
            trainable=True,
            dtype=self.dtype,
        )
        self.b = self.add_weight(
            name="att_bias",
            shape=(1,),
            initializer=tf.keras.initializers.Zeros(),
            trainable=True,
            dtype=self.dtype,
        )
    def call(self, inputs):
        score = tf.nn.tanh(tf.matmul(inputs, self.W) + self.b)  # (batch, time, 1)
        weights = tf.nn.softmax(score, axis=1)                  # (batch, time, 1)
        return tf.reduce_sum(inputs * weights, axis=1)          # (batch, feat_dim)

@tf.keras.utils.register_keras_serializable(package="custom")
class _Att(layers.Layer):  # for hybrid
    def build(self, input_shape):
        feat_dim = int(input_shape[-1])
        self.W = self.add_weight(
            name="att_w",
            shape=(feat_dim, 1),
            initializer=tf.keras.initializers.GlorotUniform(),
            trainable=True,
            dtype=self.dtype,
        )
        self.b = self.add_weight(
            name="att_b",
            shape=(1,),
            initializer=tf.keras.initializers.Zeros(),
            trainable=True,
            dtype=self.dtype,
        )
    def call(self, inputs):
        s = tf.nn.tanh(tf.matmul(inputs, self.W) + self.b)
        w = tf.nn.softmax(s, axis=1)
        return tf.reduce_sum(inputs * w, axis=1)

# =========================
# LSTM + Attention
# =========================
inp_lstm = Input(shape=(1, X_train.shape[1]))
x = layers.LSTM(512, return_sequences=True)(inp_lstm)
x = layers.LSTM(256, return_sequences=True)(x)
x = layers.Dropout(0.5)(x)
x = Attention()(x)
x = layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
out = layers.Dense(1, activation='sigmoid')(x)
attention_model = models.Model(inp_lstm, out)
attention_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])

print("Training LSTM + Attention...")
h_lstm = attention_model.fit(
    X_train_LSTM, y_aug_balanced,
    epochs=EPOCHS_LSTM, batch_size=64,
    validation_data=(X_val_LSTM, y_val),
    class_weight={0: 2.5, 1: 1.0},
    callbacks=common_callbacks("lstm_attention"), verbose=1
)

# =========================
# 1D-CNN
# =========================
inp_cnn = Input(shape=(X_train.shape[1], 1))
z = layers.Conv1D(64, 5, activation='relu', padding='same')(inp_cnn)
z = layers.BatchNormalization()(z); z = layers.MaxPooling1D(2)(z)
z = layers.Conv1D(128,5, activation='relu', padding='same')(z)
z = layers.BatchNormalization()(z); z = layers.MaxPooling1D(2)(z)
z = layers.Conv1D(256,5, activation='relu', padding='same')(z)
z = layers.BatchNormalization()(z)
z = layers.Flatten()(z)
z = layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(z)
z = layers.Dropout(0.5)(z)
out_cnn = layers.Dense(1, activation='sigmoid')(z)
cnn_model = models.Model(inp_cnn, out_cnn)
cnn_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])

print("Training 1D-CNN...")
h_cnn = cnn_model.fit(
    X_train_CNN, y_aug_balanced,
    epochs=EPOCHS_CNN, batch_size=128,
    validation_data=(X_val_CNN, y_val),
    class_weight={0: 1.5, 1: 1.0},
    callbacks=common_callbacks("cnn1d"), verbose=1
)

# =========================
# Transformer (registered for serialization)
# =========================
@tf.keras.utils.register_keras_serializable(package="custom")
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = models.Sequential([layers.Dense(ff_dim, activation="relu"), layers.Dense(embed_dim)])
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.do1 = layers.Dropout(rate); self.do2 = layers.Dropout(rate)
    def call(self, inputs, training=False):
        a = self.att(inputs, inputs, training=training); a = self.do1(a, training=training)
        o1 = self.ln1(inputs + a)
        f  = self.ffn(o1); f = self.do2(f, training=training)
        return self.ln2(o1 + f)
    def get_config(self):
        cfg = super().get_config()
        cfg.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads, "ff_dim": self.ff_dim, "rate": self.rate})
        return cfg

embed_dim, num_heads, ff_dim = 64, 8, 128
inp_tr = Input(shape=(1, X_train.shape[1]))
t = layers.Dense(embed_dim)(inp_tr)
t = TransformerBlock(embed_dim, num_heads, ff_dim)(t)
t = layers.GlobalAveragePooling1D()(t)
t = layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(t)
t = layers.Dropout(0.5)(t)
out_tr = layers.Dense(1, activation='sigmoid')(t)
transformer_model = models.Model(inp_tr, out_tr)
transformer_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])

print("Training Transformer...")
h_tr = transformer_model.fit(
    X_train_LSTM, y_aug_balanced,
    epochs=EPOCHS_TRANSFORMER, batch_size=64,
    validation_data=(X_val_LSTM, y_val),
    class_weight={0: 2.0, 1: 1.0},
    callbacks=common_callbacks("transformer"), verbose=1
)

# =========================
# CNN+LSTM (Hybrid)
# =========================
def build_cnn_lstm_hybrid(n_features):
    inp = Input(shape=(n_features, 1))
    x = layers.Conv1D(64,5, activation='relu', padding='same')(inp); x = layers.BatchNormalization()(x); x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128,5,activation='relu', padding='same')(x);  x = layers.BatchNormalization()(x); x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(256,5,activation='relu', padding='same')(x);  x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Reshape((1, 256))(x)
    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.LSTM(64,  return_sequences=True)(x)
    x = layers.Dropout(0.5)(x)
    x = _Att()(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    return models.Model(inp, out)

hybrid_model = build_cnn_lstm_hybrid(X_train.shape[1])
hybrid_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])

print("Training CNN+LSTM (Hybrid)...")
h_hybrid = hybrid_model.fit(
    X_train_CNN, y_aug_balanced,
    epochs=EPOCHS_CNN, batch_size=128,
    validation_data=(X_val_CNN, y_val),
    class_weight={0: 1.5, 1: 1.0},
    callbacks=common_callbacks("cnn_lstm_hybrid"), verbose=1
)

# =========================
# Load best checkpoints with custom_objects
# =========================
att_best = tf.keras.models.load_model(
    os.path.join(OUTDIR, f"best_lstm_attention_v{VERSION}.keras"),
    compile=False,
    custom_objects={"Attention": Attention}
)
cnn_best = tf.keras.models.load_model(
    os.path.join(OUTDIR, f"best_cnn1d_v{VERSION}.keras"),
    compile=False
)
tr_best = tf.keras.models.load_model(
    os.path.join(OUTDIR, f"best_transformer_v{VERSION}.keras"),
    compile=False,
    custom_objects={"TransformerBlock": TransformerBlock}
)
hyb_best = tf.keras.models.load_model(
    os.path.join(OUTDIR, f"best_cnn_lstm_hybrid_v{VERSION}.keras"),
    compile=False,
    custom_objects={"_Att": _Att}
)

# Predictions (VAL & TEST)
y_pred_prob_lstm = att_best.predict(X_test_LSTM, verbose=0).ravel()
y_val_prob_lstm  = att_best.predict(X_val_LSTM,  verbose=0).ravel()

y_pred_prob_cnn = cnn_best.predict(X_test_CNN, verbose=0).ravel()
y_val_prob_cnn  = cnn_best.predict(X_val_CNN,  verbose=0).ravel()

y_pred_prob_transformer = tr_best.predict(X_test_LSTM, verbose=0).ravel()
y_val_prob_tr           = tr_best.predict(X_val_LSTM,  verbose=0).ravel()

y_pred_prob_hybrid = hyb_best.predict(X_test_CNN, verbose=0).ravel()
y_val_prob_hyb    = hyb_best.predict(X_val_CNN,  verbose=0).ravel()

# =========================
# Random Forest (train on TRAIN only) + Test
# =========================
param_grid_rf = {
    'n_estimators': [200, 300, 500, 800],
    'max_depth':   [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf' : [1, 2, 4]
}
rf_model = RandomizedSearchCV(
    RandomForestClassifier(random_state=SEED, class_weight={0:2.0, 1:1.0}, n_jobs=-1),
    param_grid_rf, n_iter=20, cv=5, random_state=SEED, n_jobs=-1
)
idx = np.random.RandomState(SEED).choice(len(X_aug_balanced), size=int(0.6*len(X_aug_balanced)), replace=False)
rf_model.fit(X_aug_balanced[idx], y_aug_balanced[idx])
y_pred_prob_rf = rf_model.predict_proba(X_test)[:,1]
y_val_prob_rf  = rf_model.predict_proba(X_val)[:,1]

# =========================
# Threshold optimization (PSO) on VAL then apply to TEST
# =========================
def best_threshold_via_pso(probs_val, y_val, alpha=1.2, beta=0.8):
    def cost_fn(th):
        yhat = (probs_val >= th).astype(int)
        cm = confusion_matrix(y_val, yhat)
        TN, FP, FN, TP = cm.ravel()
        FPR = FP / (FP + TN + 1e-12)
        FNR = FN / (TP + FN + 1e-12)
        return alpha*FPR + beta*FNR
    th_opt, _ = pso(lambda t: cost_fn(t[0]), [0.01], [0.99], swarmsize=10, maxiter=15)
    return float(th_opt[0])

def apply_model(probs_val, probs_test):
    th = best_threshold_via_pso(probs_val, y_val, alpha=1.2, beta=0.8)
    y_pred = (probs_test >= max(0.5, th)).astype(int)
    return th, y_pred

th_lstm, y_pred_lstm          = apply_model(y_val_prob_lstm, y_pred_prob_lstm)
th_cnn,  y_pred_cnn           = apply_model(y_val_prob_cnn,  y_pred_prob_cnn)
th_tr,   y_pred_transformer   = apply_model(y_val_prob_tr,   y_pred_prob_transformer)
th_hyb,  y_pred_hybrid        = apply_model(y_val_prob_hyb,  y_pred_prob_hybrid)
th_rf,   y_pred_rf            = apply_model(y_val_prob_rf,   y_pred_prob_rf)

print(f"Optimal Thresholds -> LSTM:{th_lstm:.3f} | CNN:{th_cnn:.3f} | TR:{th_tr:.3f} | HYB:{th_hyb:.3f} | RF:{th_rf:.3f}")

# =========================
# Metrics, ROC/PR, Confusion, Calibration, Learning Curves
# =========================
def summarize(y_true, y_pred, prob, fpr, tpr):
    cm = confusion_matrix(y_true, y_pred); TN, FP, FN, TP = cm.ravel()
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred)
    auc_val = auc(fpr, tpr)
    ap  = average_precision_score(y_true, prob)
    FPR = FP / (FP + TN + 1e-12)
    FNR = FN / (TP + FN + 1e-12)
    bs  = brier_score_loss(y_true, prob)
    return {"Accuracy":acc, "F1":f1, "AUC":auc_val, "AP":ap, "FPR":FPR, "FNR":FNR, "Brier":bs, "TP":TP, "TN":TN, "FP":FP, "FN":FN}

def bootstrap_ci(y_true, y_pred, n=1000, seed=SEED):
    rs = np.random.RandomState(seed)
    accs, f1s = [], []
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    for _ in range(n):
        idx = rs.choice(len(y_true), size=len(y_true), replace=True)
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
        f1s.append(f1_score(y_true[idx], y_pred[idx]))
    def ci(a): lo, hi = np.percentile(a, [2.5, 97.5]); return (float(lo), float(hi))
    return {"ACC_CI95": ci(accs), "F1_CI95": ci(f1s)}

# ROC/PR
fpr_lstm, tpr_lstm, _ = roc_curve(y_test, y_pred_prob_lstm)
fpr_cnn,  tpr_cnn,  _ = roc_curve(y_test, y_pred_prob_cnn)
fpr_tr,   tpr_tr,   _ = roc_curve(y_test, y_pred_prob_transformer)
fpr_hyb,  tpr_hyb,  _ = roc_curve(y_test, y_pred_prob_hybrid)
fpr_rf,   tpr_rf,   _ = roc_curve(y_test, y_pred_prob_rf)

# Save ROC plot
plt.figure()
plt.plot(fpr_lstm, tpr_lstm, label=f'LSTM ROC (AUC = {auc(fpr_lstm, tpr_lstm):.2f})')
plt.plot(fpr_cnn, tpr_cnn, label=f'CNN ROC (AUC = {auc(fpr_cnn, tpr_cnn):.2f})')
plt.plot(fpr_tr, tpr_tr, label=f'Transformer ROC (AUC = {auc(fpr_tr, tpr_tr):.2f})')
plt.plot(fpr_hyb, tpr_hyb, label=f'CNN+LSTM ROC (AUC = {auc(fpr_hyb, tpr_hyb):.2f})')
plt.plot(fpr_rf, tpr_rf, label=f'RF ROC (AUC = {auc(fpr_rf, tpr_rf):.2f})')
plt.plot([0,1],[0,1],'k--'); plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC Curves'); plt.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'roc_curves_v62.png')); plt.close()

# PR
prec_lstm, rec_lstm, _ = precision_recall_curve(y_test, y_pred_prob_lstm)
ap_lstm = average_precision_score(y_test, y_pred_prob_lstm)
prec_cnn, rec_cnn, _  = precision_recall_curve(y_test, y_pred_prob_cnn)
ap_cnn = average_precision_score(y_test, y_pred_prob_cnn)
prec_tr, rec_tr, _    = precision_recall_curve(y_test, y_pred_prob_transformer)
ap_tr = average_precision_score(y_test, y_pred_prob_transformer)
prec_hyb, rec_hyb, _  = precision_recall_curve(y_test, y_pred_prob_hybrid)
ap_hyb = average_precision_score(y_test, y_pred_prob_hybrid)
prec_rf, rec_rf, _    = precision_recall_curve(y_test, y_pred_prob_rf)
ap_rf = average_precision_score(y_test, y_pred_prob_rf)

plt.figure()
plt.plot(rec_lstm, prec_lstm, label=f'LSTM (AP={ap_lstm:.3f})')
plt.plot(rec_cnn,  prec_cnn,  label=f'CNN (AP={ap_cnn:.3f})')
plt.plot(rec_tr,   prec_tr,   label=f'Transformer (AP={ap_tr:.3f})')
plt.plot(rec_hyb,  prec_hyb,  label=f'CNN+LSTM (AP={ap_hyb:.3f})')
plt.plot(rec_rf,   prec_rf,   label=f'RF (AP={ap_rf:.3f})')
plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('Precision-Recall Curves'); plt.legend(loc='lower left')
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'pr_curves_v62.png')); plt.close()

# Confusion matrices
def plot_and_save_cm(cm, title, fname):
    plt.figure(figsize=(4.8, 4.3))
    plt.imshow(cm, interpolation='nearest')
    plt.title(title); plt.colorbar()
    ticks = np.arange(2); plt.xticks(ticks, ['Benign','Attack']); plt.yticks(ticks, ['Benign','Attack'])
    thresh = cm.max()/2.
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm[i,j], 'd'), ha="center", va="center",
                     color="white" if cm[i,j] > thresh else "black")
    plt.ylabel('True'); plt.xlabel('Predicted'); plt.tight_layout(); plt.savefig(fname); plt.close()

cm_lstm = confusion_matrix(y_test, y_pred_lstm)
cm_cnn  = confusion_matrix(y_test, y_pred_cnn)
cm_tr   = confusion_matrix(y_test, y_pred_transformer)
cm_hyb  = confusion_matrix(y_test, y_pred_hybrid)
cm_rf   = confusion_matrix(y_test, y_pred_rf)
plot_and_save_cm(cm_lstm, 'LSTM+Attention', os.path.join(OUTDIR, 'cm_lstm_v62.png'))
plot_and_save_cm(cm_cnn,  '1D-CNN',        os.path.join(OUTDIR, 'cm_cnn_v62.png'))
plot_and_save_cm(cm_tr,   'Transformer',   os.path.join(OUTDIR, 'cm_transformer_v62.png'))
plot_and_save_cm(cm_hyb,  'CNN+LSTM',      os.path.join(OUTDIR, 'cm_hybrid_v62.png'))
plot_and_save_cm(cm_rf,   'Random Forest', os.path.join(OUTDIR, 'cm_rf_v62.png'))

# Calibration curves
def reliability_curve(probs, y_true, title, fname):
    bins = np.linspace(0, 1, 11)
    digit = np.digitize(probs, bins) - 1
    accs, confs = [], []
    for b in range(10):
        idx = (digit == b)
        if np.sum(idx) > 0:
            accs.append(np.mean(y_true[idx]))
            confs.append(np.mean(probs[idx]))
    plt.figure(figsize=(5.5,5))
    plt.plot([0,1],[0,1],'k--')
    plt.plot(confs, accs, marker='o')
    plt.xlabel('Predicted probability'); plt.ylabel('Empirical accuracy')
    plt.title(f'Reliability Curve - {title}')
    plt.tight_layout(); plt.savefig(fname); plt.close()

reliability_curve(y_pred_prob_lstm, y_test, 'LSTM+Attention', os.path.join(OUTDIR, 'calibration_lstm_v62.png'))
reliability_curve(y_pred_prob_cnn,  y_test, '1D-CNN',        os.path.join(OUTDIR, 'calibration_cnn_v62.png'))
reliability_curve(y_pred_prob_transformer, y_test, 'Transformer', os.path.join(OUTDIR, 'calibration_transformer_v62.png'))
reliability_curve(y_pred_prob_hybrid, y_test, 'CNN+LSTM', os.path.join(OUTDIR, 'calibration_hybrid_v62.png'))
reliability_curve(y_pred_prob_rf,   y_test, 'Random Forest', os.path.join(OUTDIR, 'calibration_rf_v62.png'))

# Learning curves (saved for DL models)
def plot_learning_curves(hist, title, prefix):
    if 'loss' in hist.history:
        plt.figure(figsize=(6,4))
        plt.plot(hist.history['loss'], label='Train Loss')
        if 'val_loss' in hist.history:
            plt.plot(hist.history['val_loss'], label='Val Loss')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title(f'{title} - Loss')
        plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,f'{prefix}_loss_v62.png')); plt.close()
    if 'accuracy' in hist.history:
        plt.figure(figsize=(6,4))
        plt.plot(hist.history['accuracy'], label='Train Acc')
        if 'val_accuracy' in hist.history:
            plt.plot(hist.history['val_accuracy'], label='Val Acc')
        plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title(f'{title} - Accuracy')
        plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,f'{prefix}_acc_v62.png')); plt.close()

plot_learning_curves(h_lstm,  'LSTM+Attention', 'lstm')
plot_learning_curves(h_cnn,   '1D-CNN',        'cnn')
plot_learning_curves(h_tr,    'Transformer',   'transformer')
plot_learning_curves(h_hybrid,'CNN+LSTM',      'hybrid')

# Summary table (+ bootstrap CI for Acc/F1)
def summarize_and_ci(name, y_true, y_pred, prob, fpr, tpr):
    s = summarize(y_true, y_pred, prob, fpr, tpr)
    ci = bootstrap_ci(y_true, y_pred, n=1000, seed=SEED)
    s.update(ci); s['Model'] = name
    return s

results = []
results.append(summarize_and_ci('LSTM+Attention', y_test, y_pred_lstm, y_pred_prob_lstm, fpr_lstm, tpr_lstm))
results.append(summarize_and_ci('1D-CNN',        y_test, y_pred_cnn,  y_pred_prob_cnn,  fpr_cnn,  tpr_cnn))
results.append(summarize_and_ci('Transformer',   y_test, y_pred_transformer, y_pred_prob_transformer, fpr_tr,  tpr_tr))
results.append(summarize_and_ci('CNN+LSTM',      y_test, y_pred_hybrid, y_pred_prob_hybrid, fpr_hyb, tpr_hyb))
results.append(summarize_and_ci('RandomForest',  y_test, y_pred_rf, y_pred_prob_rf, fpr_rf, tpr_rf))

metrics_df = pd.DataFrame(results)
metrics_df.to_csv(os.path.join(OUTDIR, "metrics_summary_with_CI_v62.csv"), index=False)

print("\nSaved figures: roc_curves_v62.png, pr_curves_v62.png, cm_*.png, calibration_*.png, *_loss_v62.png, *_acc_v62.png")
print("Saved metrics table: metrics_summary_with_CI_v62.csv")

# =========================
# Robust SHAP for available models (optional)
# =========================
def _align_shap_and_features(shap_vals, feats_2d):
    vals = shap_vals
    if isinstance(vals, list):
        vals = vals[0]
    vals = np.array(vals)
    if vals.ndim == 3:
        if vals.shape[-1] == 2:
            vals = vals[:, :, 1]
        else:
            vals = vals.mean(-1)
    if vals.shape == (feats_2d.shape[1], feats_2d.shape[0]):
        vals = vals.T
    if vals.shape[1] > feats_2d.shape[1]:
        vals = vals[:, :feats_2d.shape[1]]
    n = min(vals.shape[0], feats_2d.shape[0])
    return vals[:n], feats_2d[:n]

def run_shap_all(
    rf_model=None,
    attention_model=None,
    cnn_model=None,
    transformer_model=None,
    hybrid_model=None,
    X_test=None,
    X_test_LSTM=None,
    X_train_LSTM=None,
    feature_names=None,
    max_samples_rf=100,
    max_samples_dl=50
):
    print("\n=== SHAP (robust) for all classifiers ===")
    if feature_names is None:
        feature_names_local = np.array([f"feat_{i}" for i in range(X_test.shape[1])])
    else:
        feature_names_local = np.asarray(feature_names)[:X_test.shape[1]]

    # RF
    print("[SHAP] RF ...")
    try:
        n_samp = min(max_samples_rf, X_test.shape[0])
        X_rf_te = pd.DataFrame(X_test[:n_samp], columns=feature_names_local)
        expl_rf = shap.Explainer(rf_model.best_estimator_)
        sv_rf = expl_rf(X_rf_te)
        vals_rf, feats_rf = _align_shap_and_features(sv_rf.values, X_rf_te.values)
        shap.summary_plot(vals_rf, feats_rf, feature_names=feature_names_local, show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_RF_summary_v62.png')); plt.close()
        shap.summary_plot(vals_rf, feats_rf, feature_names=feature_names_local, plot_type='bar', show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_RF_bar_v62.png')); plt.close()
    except Exception as e:
        print(f"⚠️ RF SHAP failed: {e}")

    # LSTM + Attention
    print("[SHAP] LSTM-Attention ...")
    try:
        n_samp = min(max_samples_dl, X_test_LSTM.shape[0])
        X_bg_lstm = X_train_LSTM[:n_samp] if X_train_LSTM is not None else X_test_LSTM[:n_samp]
        X_te_lstm = X_test_LSTM[:n_samp]
        try:
            expl_lstm = shap.Explainer(attention_model, X_bg_lstm)
            sv_lstm = expl_lstm(X_te_lstm).values
        except Exception:
            expl_lstm = shap.GradientExplainer(attention_model, X_bg_lstm)
            sv_lstm = expl_lstm.shap_values(X_te_lstm)
            if isinstance(sv_lstm, list): sv_lstm = sv_lstm[0]
        feats_lstm = X_te_lstm.reshape(X_te_lstm.shape[0], -1)
        vals_lstm, feats_lstm = _align_shap_and_features(sv_lstm, feats_lstm)
        lstm_feat_names = feature_names_local[:feats_lstm.shape[1]]
        shap.summary_plot(vals_lstm, feats_lstm, feature_names=lstm_feat_names, show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_LSTM_Attention_summary_v62.png')); plt.close()
        shap.summary_plot(vals_lstm, feats_lstm, feature_names=lstm_feat_names, plot_type='bar', show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_LSTM_Attention_bar_v62.png')); plt.close()
    except Exception as e:
        print(f"⚠️ LSTM SHAP failed: {e}")

    # 1D-CNN
    print("[SHAP] 1D-CNN ...")
    try:
        n_samp = min(max_samples_dl, X_test.shape[0])
        X_bg_cnn = X_test[:n_samp].reshape(n_samp, X_test.shape[1], 1)
        X_te_cnn = X_bg_cnn.copy()
        try:
            expl_cnn = shap.Explainer(cnn_model, X_bg_cnn)
            sv_cnn = expl_cnn(X_te_cnn).values
        except Exception:
            expl_cnn = shap.GradientExplainer(cnn_model, X_bg_cnn)
            sv_cnn = expl_cnn.shap_values(X_te_cnn)
            if isinstance(sv_cnn, list): sv_cnn = sv_cnn[0]
        feats_cnn = X_te_cnn.reshape(X_te_cnn.shape[0], -1)
        vals_cnn, feats_cnn = _align_shap_and_features(sv_cnn, feats_cnn)
        shap.summary_plot(vals_cnn, feats_cnn, feature_names=feature_names_local[:feats_cnn.shape[1]], show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_1D_CNN_summary_v62.png')); plt.close()
        shap.summary_plot(vals_cnn, feats_cnn, feature_names=feature_names_local[:feats_cnn.shape[1]], plot_type='bar', show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_1D_CNN_bar_v62.png')); plt.close()
    except Exception as e:
        print(f"⚠️ CNN SHAP failed: {e}")

    # Transformer
    print("[SHAP] Transformer ...")
    try:
        n_samp = min(max_samples_dl, X_test_LSTM.shape[0])
        X_bg_tr = X_train_LSTM[:n_samp] if X_train_LSTM is not None else X_test_LSTM[:n_samp]
        X_te_tr = X_test_LSTM[:n_samp]
        try:
            expl_tr = shap.Explainer(transformer_model, X_bg_tr)
            sv_tr = expl_tr(X_te_tr).values
        except Exception:
            expl_tr = shap.GradientExplainer(transformer_model, X_bg_tr)
            sv_tr = expl_tr.shap_values(X_te_tr)
            if isinstance(sv_tr, list): sv_tr = sv_tr[0]
        feats_tr = X_te_tr.reshape(X_te_tr.shape[0], -1)
        vals_tr, feats_tr = _align_shap_and_features(sv_tr, feats_tr)
        shap.summary_plot(vals_tr, feats_tr, feature_names=feature_names_local[:feats_tr.shape[1]], show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_Transformer_summary_v62.png')); plt.close()
        shap.summary_plot(vals_tr, feats_tr, feature_names=feature_names_local[:feats_tr.shape[1]], plot_type='bar', show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_Transformer_bar_v62.png')); plt.close()
    except Exception as e:
        print(f"⚠️ Transformer SHAP failed: {e}")

    # CNN+LSTM (Hybrid)
    print("[SHAP] CNN+LSTM (Hybrid) ...")
    try:
        n_samp = min(max_samples_dl, X_test.shape[0])
        X_bg_h = X_test[:n_samp].reshape(n_samp, X_test.shape[1], 1)
        X_te_h = X_bg_h.copy()
        try:
            expl_h = shap.Explainer(hybrid_model, X_bg_h)
            sv_h = expl_h(X_te_h).values
        except Exception:
            expl_h = shap.GradientExplainer(hybrid_model, X_bg_h)
            sv_h = expl_h.shap_values(X_te_h)
            if isinstance(sv_h, list): sv_h = sv_h[0]
        feats_h = X_te_h.reshape(X_te_h.shape[0], -1)
        vals_h, feats_h = _align_shap_and_features(sv_h, feats_h)
        shap.summary_plot(vals_h, feats_h, feature_names=np.asarray(feature_names_local)[:feats_h.shape[1]], show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_CNN_LSTM_summary_v62.png')); plt.close()
        shap.summary_plot(vals_h, feats_h, feature_names=np.asarray(feature_names_local)[:feats_h.shape[1]], plot_type='bar', show=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,'SHAP_CNN_LSTM_bar_v62.png')); plt.close()
    except Exception as e:
        print(f"⚠️ CNN+LSTM SHAP failed: {e}")

    print("✅ Saved SHAP plots for available models (RF, LSTM+Attention, 1D-CNN, Transformer, CNN+LSTM).")

try:
    run_shap_all(
        rf_model=rf_model,
        attention_model=att_best,
        cnn_model=cnn_best,
        transformer_model=tr_best,
        hybrid_model=hyb_best,
        X_test=X_test,
        X_test_LSTM=X_test_LSTM,
        X_train_LSTM=X_train_LSTM,
        feature_names=feature_names,
        max_samples_rf=100,
        max_samples_dl=50
    )
except Exception as e:
    print(f"⚠️ SHAP stage skipped due to error: {e}")

print(f"\n✅ Version: v{VERSION}  |  Run saved to: {OUTDIR}")
