"""
Train FogNet from scratch on the ERA5 input cubes and METAR fog labels, then write
class probabilities, skill-score reports, per-station scores and plots to the
output directory.

Usage:
  python src/train.py -n BaseCase_S3 -d ./data/ -o <output_dir> -t 6 --stations EICK,EIKN --seed 1
"""

import os
import os.path
# Needed for deterministic cuBLAS; must be set before CUDA initialises
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import gc
import resource
import random
import json
import pandas
from optparse import OptionParser
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Sampler
import numpy as np

import cnn_evaluate
import sys
from FogNet import FogNet
from fognet_data import (FogNetDataset, load_split, sample_keys, compute_norm_stats,
                         save_norm_stats)

def log_mem(tag):
    """Print the peak resident memory of this process (ru_maxrss is in kB on Linux)."""
    mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[MEM] {tag}: {mb:.0f} MB", flush=True)

class ChunkSampler(Sampler):
    """
    Shuffle the order of the station-year files, then the samples within each file.

    Batches are then drawn from one file at a time, so only a few memory-mapped
    cubes are in use at once, while the sample order is still random.
    """
    def __init__(self, dataset):
        self.dataset = dataset
        
    def __iter__(self):
        boundaries = [0] + self.dataset._cum_sizes
        file_indices = list(range(len(self.dataset._cum_sizes)))
        random.shuffle(file_indices)  # order of station-years
        
        final_indices = []
        for fi in file_indices:
            start = boundaries[fi]
            end = boundaries[fi+1]
            chunk_indices = list(range(start, end))
            random.shuffle(chunk_indices)  # samples within the station-year
            final_indices.extend(chunk_indices)
            
        return iter(final_indices)

    def __len__(self):
        return len(self.dataset)

def predict(model, data_loader, device):
    """Softmax class probabilities (N, 2) for all samples of data_loader."""
    model.eval()
    all_preds = []
    with torch.no_grad():
        for inputs, _ in data_loader:
            inputs = [inp.to(device) for inp in inputs]
            outputs = model(*inputs)
            probs = torch.softmax(outputs, dim=1)
            all_preds.append(probs.cpu().numpy())
    return np.vstack(all_preds)

class DummyHistory:
    """Per-epoch curves in the Keras History layout expected by plot_loss_function."""
    def __init__(self, t_loss, v_loss, t_acc, v_acc):
        self.history = {'loss': t_loss, 'val_loss': v_loss, 'accuracy': t_acc, 'val_accuracy': v_acc}

# Command-line options
parser = OptionParser()
parser.add_option("-n", "--name",
    help="Model name [default = %default].",
    default="test")

# Directories
parser.add_option("-d", "--directory",
    help="Fog dataset directory\n[default = %default].",
    default="/data1/fog/Dataset/") 
parser.add_option("-o", "--output_directory",
    help="Output results directory [default = %default].")
parser.add_option(      "--force",
    help="Force overwrite of existing output directory [default = %default].",
    default=False, action="store_true")

# Data
parser.add_option("-t", "--time_horizon",
    help="Prediction time horizon [default = %default].",
    default="24")
parser.add_option(      "--train_years",
    help="Comma-delimited list of training years [default = %default].",
    default="2013,2014,2015,2016,2017")
parser.add_option(      "--val_years",
    help="Comma-delimited list of validation years [default = %default].",
    default="2009,2010,2011,2012")
parser.add_option(      "--test_years",
    help="Comma-delimited list of testing years [default = %default].",
    default="2018,2019,2020")
parser.add_option(      "--label_tag",
    help="Label set: '' = fog at the label time, '_W3' = fog within +/-3 h (folder <lead>HOURS<tag>) [default = %default].",
    default="")
parser.add_option(      "--stations",
    help="Comma-delimited station IDs; every year is used for every station [default = %default].",
    default="EICK")

# Fog definitions
parser.add_option("-v", "--visibility_class",
    help="Visibility class [default = %default].",
    default=0)

# Hyperparameters
parser.add_option("-b", "--batch_size",
    help="Training batch size [default = %default].",
    default=32, type="int")
parser.add_option("-e", "--epochs",
    help="Training epochs [default = %default].",
    default=50, type="int")
parser.add_option(      "--learning_rate",
    help="Learning rate [default = %default].",
    default=0.0009, type="float")
parser.add_option(      "--weight_penalty",
    help="L2 penalty on convolution weights, added to the loss as L2 * sum(w^2) [default = %default].",
    default=0.001, type="float")
parser.add_option(      "--filters",
    help="Number of filters [default = %default].",
    default=48, type="int")
parser.add_option(      "--dropout",
    help="Droput rate [default = %default].",
    default=0.4, type="float")
parser.add_option(      "--patience",
    help="Early stopping patience in epochs [default = %default].",
    default=5, type="int")
parser.add_option(      "--select_by",
    help="Criterion for keeping the best epoch and for early stopping: val_loss (default), val_hss "
         "(highest validation HSS over all thresholds) or last (no early stopping: all epochs are "
         "trained and the final one is kept) [default = %default].",
    default="val_loss", choices=["val_loss", "val_hss", "last"])
parser.add_option(      "--class_weights",
    help="Weight the loss by inverse class frequency [default = %default].",
    default=False, action="store_true")
parser.add_option(      "--seed",
    help="Random seed for weight initialisation, data order and dropout [default = %default].",
    default=1, type="int")
parser.add_option(      "--num_gpus",
    help="Number of GPUs to use [default = %default].",
    default=4, type="int")
(options, args) = parser.parse_args()

print("")
print("FogNet")
print("------")

model_name = options.name
print("Model name: {}".format(model_name))
horizon = options.time_horizon
print("Prediction horizon: {} hours".format(horizon))


dataDir = options.directory
if not os.path.isdir(dataDir):
    print("Cannot find data directory: {}".format(dataDir))
    print("Exiting...")
    exit(1)
print("Data directory: {}".format(dataDir))

outDir = options.output_directory
force=options.force
if outDir is None:
    print("Must specify an output directory with `-o`")
    print("Exiting...")
    exit(1)
if os.path.isdir(outDir) and force==False:
    print("Output directory {} already exists! Use '--force' to overwrite.".format(outDir))
    print("Exiting...")
    exit(1)
if not os.path.isdir(outDir):
    os.makedirs(outDir)
print("Output directory: {}".format(outDir))

trainYears = options.train_years.split(",")
print("Training years: {}".format(trainYears))
valYears = options.val_years.split(",")
print("Validation years: {}".format(valYears))
testYears = options.test_years.split(",")
print("Testing years: {}".format(testYears))

stations = [st.strip().upper() for st in options.stations.split(",") if st.strip()]
print("Stations: {}".format(stations))
trainKeys = sample_keys(trainYears, stations)
valKeys   = sample_keys(valYears, stations)
testKeys  = sample_keys(testYears, stations)

batchSize = options.batch_size
epochs = options.epochs
learningRate = options.learning_rate
wd = options.weight_penalty
filters = options.filters
dropout = options.dropout
nGPU = options.num_gpus
patience = options.patience
seed = options.seed

# Seed every random source and use deterministic GPU kernels, so a run with the same
# seed repeats almost exactly; different seeds measure run-to-run variability.
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

print("Hyperparameters:")
print("    batch size: {}".format(batchSize))
print("    learning rate: {}".format(learningRate))
print("    weight penalty: {}".format(wd))
print("    number of filters: {}".format(filters))
print("    dropout rate: {}".format(dropout))
print("    early stopping patience: {}".format(patience))
print("    class-weighted loss: {}".format(options.class_weights))
print("    epoch selection: {}".format(options.select_by))
print("    random seed: {}".format(seed))

def _get_device():
    """CUDA device if one can be used, otherwise CPU. FOGNET_FORCE_CPU=1 forces the CPU."""
    force_cpu = os.environ.get('FOGNET_FORCE_CPU', '').lower() in ('1', 'true', 'yes')
    if force_cpu:
        print("Using device: cpu (forced via FOGNET_FORCE_CPU)")
        return torch.device('cpu')
    
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        print(f"Using device: {dev} ({torch.cuda.get_device_name(0)})")
        return dev
    
    # Some partitioned GPUs are not reported by is_available() but accept allocations
    try:
        _ = torch.zeros(1).cuda()
        dev = torch.device('cuda')
        print(f"Using device: {dev} (forced allocation succeeded)")
        return dev
    except Exception as e:
        pass
    
    print("WARNING: No CUDA device found. Falling back to CPU. Training will be slow!")
    print("  If you have a GPU, ensure CUDA_VISIBLE_DEVICES is set correctly.")
    print("  For MIG: export CUDA_VISIBLE_DEVICES=MIG-<UUID>")
    return torch.device('cpu')

device = _get_device()

subdir_name = outDir + "/"
if not os.path.exists(subdir_name):
    os.makedirs(subdir_name)

# Samples of each split: cube files, the cube rows used at this lead time, and labels
labelTag = options.label_tag
print("Label set: {}".format(labelTag or "exact time (+/-30 min)"))
train_files, train_rows, train_targets = load_split(dataDir, trainKeys, horizon, labelTag)
val_files,   val_rows,   val_targets   = load_split(dataDir, valKeys, horizon, labelTag)
test_files,  test_rows,  test_targets  = load_split(dataDir, testKeys, horizon, labelTag)
Training_targets   = train_targets['VIS_Cat'].to_numpy(dtype=np.int64)
Validation_targets = val_targets['VIS_Cat'].to_numpy(dtype=np.int64)
Testing_targets    = test_targets['VIS_Cat'].to_numpy(dtype=np.int64)
for name, t in [('Training', train_targets), ('Validation', val_targets), ('Testing', test_targets)]:
    counts = t.groupby('Station')['VIS_Cat'].agg(samples='size', fog=lambda v: int((v == 0).sum()))
    print(f"{name} samples: {len(t)} ({int((t['VIS_Cat'] == 0).sum())} fog) | "
          + ", ".join(f"{st} {r.samples} ({r.fog} fog)" for st, r in counts.iterrows()))

log_mem("before dataset construction")

# Per-variable standardisation from the training years only; saved with the model.
print("Computing input normalisation statistics from the training years...", flush=True)
norm_stats = compute_norm_stats(train_files, train_rows)
save_norm_stats(os.path.join(subdir_name, 'norm_stats.npz'), norm_stats)
log_mem("after normalisation statistics")

# ChunkSampler reads one station-year at a time, so a cache of 2 files per group is
# enough for training; validation and test are read in order.
N_CACHE = 2
print(f"Dataset cache: {N_CACHE} files per group (out of {len(train_files[0])} training station-years)", flush=True)

train_dataset = FogNetDataset(train_files, train_rows, Training_targets, norm_stats, max_cache_files=N_CACHE, log=log_mem)
log_mem("after train_dataset (lazy, no full numpy copy)")
val_dataset = FogNetDataset(val_files, val_rows, Validation_targets, norm_stats, max_cache_files=1, log=log_mem)
log_mem("after val_dataset")
test_dataset = FogNetDataset(test_files, test_rows, Testing_targets, norm_stats, max_cache_files=1, log=log_mem)
log_mem("after test_dataset")

gc.collect()

train_sampler = ChunkSampler(train_dataset)
train_loader      = DataLoader(train_dataset, batch_size=batchSize, sampler=train_sampler, num_workers=4, pin_memory=(device.type=='cuda'))
train_eval_loader = DataLoader(train_dataset, batch_size=batchSize, shuffle=False, num_workers=4, pin_memory=(device.type=='cuda'))
val_loader        = DataLoader(val_dataset,   batch_size=batchSize, shuffle=False, num_workers=4, pin_memory=(device.type=='cuda'))
test_loader       = DataLoader(test_dataset,  batch_size=batchSize, shuffle=False, num_workers=4, pin_memory=(device.type=='cuda'))

model = FogNet(
    *train_dataset.shapes,
    filters=filters, dropout=dropout, num_classes=2
).to(device)
log_mem("after model init")

# L2 penalty wd * sum(w^2) on the Conv3d weights only: its gradient 2 * wd * w is
# applied through Adam's weight_decay.
conv_weights = [m.weight for m in model.modules() if isinstance(m, nn.Conv3d)]
conv_weight_ids = {id(w) for w in conv_weights}
other_params = [p for p in model.parameters() if id(p) not in conv_weight_ids]
optimizer = optim.Adam([
    {'params': conv_weights, 'weight_decay': 2 * wd},
    {'params': other_params, 'weight_decay': 0.0},
], lr=learningRate)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=4)

# Class imbalance is handled by the HSS-optimal threshold; inverse-frequency class
# weights in the loss are only used with --class_weights.
class_counts = np.bincount(Training_targets, minlength=2)
print(f"Training class counts (0=Fog, 1=Non-Fog): {class_counts}")
if not options.class_weights or np.any(class_counts == 0):
    weights = torch.ones(2)
else:
    weights = torch.tensor([1.0 / class_counts[0], 1.0 / class_counts[1]], dtype=torch.float32)
    weights = weights / weights.sum() * 2.0  # weights sum to 2
    
print(f"Applied class weights: {weights.numpy()}")
weights = weights.to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

select_by = options.select_by
best_val_loss = float('inf')
best_val_hss = -float('inf')
best_epoch = 0
patience_counter = 0

train_losses, val_losses = [], []
train_accs, val_accs = [], []
val_hsss = []
learning_rates = []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in train_loader:
        inputs = [inp.to(device) for inp in inputs]
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(*inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * labels.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    
    # Validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    val_p_nonfog, val_labels = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = [inp.to(device) for inp in inputs]
            labels = labels.to(device)
            outputs = model(*inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
            val_p_nonfog.append(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())
            val_labels.append(labels.cpu().numpy())

    val_epoch_loss = val_loss / val_total
    val_epoch_acc = val_correct / val_total
    # Highest validation HSS over all thresholds (epoch selection only; the reported
    # threshold is still chosen on training data after training)
    val_epoch_hss, _ = cnn_evaluate.max_hss(np.concatenate(val_labels), np.concatenate(val_p_nonfog))

    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc)
    val_losses.append(val_epoch_loss)
    val_accs.append(val_epoch_acc)
    val_hsss.append(val_epoch_hss)
    learning_rates.append(optimizer.param_groups[0]['lr'])

    print(f"Epoch {epoch+1}/{epochs} - loss: {epoch_loss:.4f} - accuracy: {epoch_acc:.4f} - val_loss: {val_epoch_loss:.4f} - val_accuracy: {val_epoch_acc:.4f} - val_HSS: {val_epoch_hss:.4f}")

    # The learning rate always follows the validation loss, whatever the selection criterion
    scheduler.step(val_epoch_loss)

    if select_by == 'last':        # no early stopping: every epoch replaces the previous one
        improved = True
    elif select_by == 'val_loss':
        improved = val_epoch_loss < best_val_loss
    else:
        improved = val_epoch_hss > best_val_hss
    if improved:
        best_val_loss = val_epoch_loss
        best_val_hss = val_epoch_hss
        best_epoch = epoch + 1
        patience_counter = 0
        torch.save(model.state_dict(), os.path.join(subdir_name, 'best_model.pth'))
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered")
            break

pandas.DataFrame({
    'epoch': range(1, len(train_losses) + 1), 'loss': train_losses, 'val_loss': val_losses,
    'accuracy': train_accs, 'val_accuracy': val_accs, 'val_HSS': val_hsss, 'learning_rate': learning_rates,
}).to_csv(os.path.join(subdir_name, 'training_history.csv'), index=False)
print(f"Kept epoch {best_epoch} of {len(train_losses)} (selected by {select_by}): "
      f"validation loss {best_val_loss:.4f}, validation HSS {best_val_hss:.4f}")

# Evaluate the kept epoch
model.load_state_dict(torch.load(os.path.join(subdir_name, 'best_model.pth')))

history = DummyHistory(train_losses, val_losses, train_accs, val_accs)
loss_name = subdir_name + 'loss.png'
_ = cnn_evaluate.plot_loss_function(history, loss_name)

column_names = ["C0_Prob", "C1_Prob"]
y_training_cat_prob = predict(model, train_eval_loader, device)
VIS_Prob_TRAIN = pandas.DataFrame(y_training_cat_prob, columns = column_names)
VIS_Prob_TRAIN.to_csv(subdir_name + 'VIS_Prob_TRAIN.csv')

y_validation_cat_prob = predict(model, val_loader, device)
VIS_Prob_VALID = pandas.DataFrame(y_validation_cat_prob, columns = column_names)
VIS_Prob_VALID.to_csv(subdir_name + 'VIS_Prob_VALID.csv')

y_testing_cat_prob = predict(model, test_loader, device)
VIS_Prob_TEST = pandas.DataFrame(y_testing_cat_prob, columns = column_names)
VIS_Prob_TEST.to_csv(subdir_name + 'VIS_Prob_TEST.csv')

def generate_saliency_map(mdl, d_loader, dev, save_name):
    """Gradient saliency map of the fog score for the first fog sample in d_loader (input group 1)."""
    import matplotlib.pyplot as plt
    mdl.eval()
    for inputs, labels in d_loader:
        fog_idx = (labels == 0).nonzero(as_tuple=True)[0]
        if len(fog_idx) == 0:
            continue
        idx = fog_idx[0]
        inputs_grad = [inp[idx:idx+1].clone().detach().to(dev).requires_grad_(True) for inp in inputs]
        outputs = mdl(*inputs_grad)
        score = outputs[0, 0] # fog logit
        mdl.zero_grad()
        score.backward()
        
        # Gradient magnitude for input group 1
        saliency = inputs_grad[0].grad.data.abs().cpu().numpy()   # (1, 1, D, H, W)
        # Mean over the variable axis gives an (H, W) map
        saliency_2d = saliency.reshape(-1, *saliency.shape[-2:]).mean(axis=0)
            
        plt.figure(figsize=(6,6))
        plt.imshow(saliency_2d, cmap='hot', interpolation='nearest')
        plt.colorbar(label='Gradient Magnitude')
        plt.title("CNN Spatial Saliency for Fog Prediction")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_name, dpi=150)
        plt.close()
        break

print("Generating XAI Saliency Map...")
generate_saliency_map(model, test_loader, device, subdir_name + 'XAI_Saliency_Map.png')

# Skill scores: threshold chosen on the training data, applied to validation and test
threshold, (tr_acc, val_acc, test_acc) = cnn_evaluate.evaluate_with_training_threshold(
    (Training_targets, y_training_cat_prob),
    (Validation_targets, y_validation_cat_prob),
    (Testing_targets, y_testing_cat_prob))

splits = [('training', Training_targets, y_training_cat_prob, tr_acc),
          ('validation', Validation_targets, y_validation_cat_prob, val_acc),
          ('testing', Testing_targets, y_testing_cat_prob, test_acc)]
for split, ytrue, yprob, scores in splits:
    cnn_evaluate.write_metrics_report(f"{subdir_name}{model_name}_{split}_report.txt", threshold, scores, split)
    cnn_evaluate.plot_confusion_matrix(ytrue, yprob, f"{subdir_name}{split.capitalize()}_Confusion_Matrix.png",
                                       title=f"{split.capitalize()} Confusion Matrix", threshold=threshold)

def fmt(v):
    return f'{v:.4f}' if v == v else 'NaN'

print(f"\n=== Evaluation Results (threshold {threshold:.3f}, chosen on training data) ===")
for split, _, _, scores in splits:
    print(f"{split.capitalize():<11}-> HSS: {fmt(scores[9])}, PSS: {fmt(scores[8])}, POD: {fmt(scores[4])}, FAR: {fmt(scores[6])}")
print(f"Reports saved to: {subdir_name}")

# Per-station scores, with the global threshold and with one threshold per station
tables = dict(zip(cnn_evaluate.SPLIT_NAMES, [train_targets, val_targets, test_targets]))
station_rows, _, station_thresholds = cnn_evaluate.station_score_table(
    {split: (ytrue, yprob, tables[split]['Station'].to_numpy()) for split, ytrue, yprob, _ in splits})
station_scores = pandas.DataFrame(station_rows)
station_scores.to_csv(os.path.join(subdir_name, 'station_scores.csv'), index=False)
print("\nPer station (HSS; global threshold | per-station thresholds "
      + ", ".join(f"{st} {t:.3f}" for st, t in station_thresholds.items()) + "):")
for split in ['validation', 'testing']:
    sub = station_scores[station_scores.split == split]
    cells = []
    for st in ['all'] + stations:
        g = sub[(sub.station == st) & (sub.thresholds == 'global')]
        ps = sub[(sub.station == st) & (sub.thresholds == 'per_station')]
        if len(g):
            cells.append(f"{st} {g.HSS.iloc[0]:.3f} | {ps.HSS.iloc[0]:.3f} ({g.fog.iloc[0]} fog)")
    print(f"  {split.capitalize():<11}" + "   ".join(cells))

# Per-sample predictions with station and dates
pandas.concat([pandas.DataFrame({'split': split, 'Station': tables[split]['Station'].to_numpy(),
                                 'InputDate': tables[split]['InputDate'].to_numpy(),
                                 'Date': tables[split]['Date'].to_numpy(), 'VIS_Cat': ytrue,
                                 'P_fog': yprob[:, 0], 'P_nonfog': yprob[:, 1]})
               for split, ytrue, yprob, _ in splits]).to_csv(os.path.join(subdir_name, 'predictions.csv'), index=False)

# Settings and scores of this run
with open(os.path.join(subdir_name, 'run_summary.json'), 'w') as fh:
    json.dump({
        'seed': seed, 'learning_rate': learningRate, 'weight_penalty': wd, 'dropout': dropout,
        'filters': filters, 'batch_size': batchSize, 'patience': patience,
        'best_val_loss': best_val_loss, 'best_val_hss': best_val_hss, 'best_epoch': best_epoch,
        'epochs_run': len(train_losses), 'select_by': select_by, 'class_weights': bool(options.class_weights),
        'threshold': threshold, 'station_thresholds': {k: float(v) for k, v in station_thresholds.items()},
        'stations': stations, 'lead_hours': int(horizon), 'label_tag': labelTag,
        'train_years': trainYears, 'val_years': valYears, 'test_years': testYears, 'data_dir': dataDir,
        'scores': {split: dict(zip(cnn_evaluate.REPORT_LABELS, [float(v) for v in scores]))
                   for split, _, _, scores in splits},
        'station_scores': {f"{r['thresholds']}/{r['split']}/{r['station']}": {k: float(r[k]) for k in ('HSS', 'PSS', 'POD', 'FAR')}
                           for _, r in station_scores.iterrows()},
    }, fh, indent=2)
