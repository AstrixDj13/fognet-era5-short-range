"""
Verification scores for the binary fog forecasts, and the training-loss and
confusion-matrix plots.

Labels: 0 = fog (the event), 1 = non-fog. Predictions are (N, 2) arrays of
[P(fog), P(non-fog)]; fog is forecast when P(non-fog) <= threshold.
Score vectors follow REPORT_LABELS: Hit, Miss, FA, CR, POD, F, FAR, CSI, PSS,
HSS, ORSS, CSS, SEDI.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from math import log


def Optimal_Thr(ytrue, ypred):
    """Contingency counts and scores at the thresholds 0, 0.001, ..., 0.999.

    Returns (thresholds, results), results of shape (1000, 12) with the columns
    Hit, Miss, FA, CR, POD, F, FAR, CSI, PSS, HSS, ORSS, CSS.
    """
    ypred_ = np.zeros_like(ytrue)
    results = np.empty(shape = (1000, 12), dtype='float')
    th_list = np.arange(0, 1, 0.001).tolist()
    for j in range(1000):
        th = th_list[j]
        for i in range(len(ytrue)):
            prob = ypred[i, 1] 
            if prob > th:
                ypred_[i] = 1
            else:
                ypred_[i] = 0    
        Hit, miss, FA, CR = confusion_matrix(ytrue, ypred_, labels=[0, 1]).ravel()
        results[j, 0] = int(Hit)
        results[j, 1] = int(miss)
        results[j, 2] = int(FA)
        results[j, 3] = int(CR)
        
        POD = Hit/(Hit+miss+1e-6)
        results[j, 4] = POD
        
        F   = FA/(FA+CR+1e-6)
        results[j, 5] = F

        FAR  = FA/(Hit+FA+1e-6)
        results[j, 6] = FAR

        CSI = Hit/(Hit+FA+miss+1e-6)
        results[j, 7] = CSI

        PSS = ((Hit*CR)-(FA*miss))/((FA+CR)*(Hit+miss)+1e-6)
        results[j, 8] = PSS

        HSS = (2*((Hit*CR)-(FA*miss)))/(((Hit+miss)*(miss+CR))+((Hit+FA)*(FA+CR))+1e-6)
        results[j, 9] = HSS

        ORSS = ((Hit*CR)-(FA*miss))/((Hit*CR)+(FA*miss)+1e-6)
        results[j, 10] = ORSS

        CSS = ((Hit*CR)-(FA*miss))/((Hit+FA)*(miss+CR)+1e-6)
        results[j, 11] = CSS
        
        
    return th_list, results


def skilled_metrics(ytrue, ypred, metric=None):
    """Threshold that maximises `metric` ('PSS', 'HSS' or 'CSS'; last of tied maxima).

    Returns (threshold, scores at that threshold with SEDI appended, full Optimal_Thr table).
    POD and F are clipped to [0.001, 0.999] before SEDI is computed, and the clipped
    values are the ones returned.
    """

    threshold_list, result_list = Optimal_Thr(ytrue, ypred)

    if metric == 'PSS':
        PSS  = result_list[:, 8]
        raws = np.where(PSS == np.amax(PSS))[-1] 
        length_raws = len(raws) 
        if length_raws == 1:
            accuray_list      = result_list[raws[0], :] 
            optimal_threshold = threshold_list[raws[0]]
        else:
            accuray_list      = result_list[raws[-1], :] 
            optimal_threshold = threshold_list[raws[-1]]

    
    elif metric == 'HSS':
        
        HSS  = result_list[:, 9]
        raws = np.where(HSS == np.amax(HSS))[-1] 
        length_raws = len(raws) 
        if length_raws == 1:
            accuray_list      = result_list[raws[0], :] 
            optimal_threshold = threshold_list[raws[0]]
        else:
            accuray_list      = result_list[raws[-1], :]
            optimal_threshold = threshold_list[raws[-1]]
            
    elif metric == 'CSS':
        CSS  = result_list[:, 11]
        CSS = [x for x in CSS if np.isnan(x) == False]
        raws = np.where(CSS == np.amax(CSS))[-1] 
        length_raws = len(raws) 
        if length_raws == 1:
            accuray_list = result_list[raws[0], :] 
            optimal_threshold = threshold_list[raws[0]]
        else:
            accuray_list = result_list[raws[-1], :]
            optimal_threshold = threshold_list[raws[-1]]
            
    if accuray_list[4] >= 1.0:
        accuray_list[4] = 0.999
    if accuray_list[4] <= 0.0:
        accuray_list[4] = 0.001

    if accuray_list[5] >= 1.0:
        accuray_list[5] = 0.999
    if accuray_list[5] <= 0:
        accuray_list[5] = 0.001

    try:
        SEDI = (log(accuray_list[5]) - log(accuray_list[4]) - log(1-accuray_list[5]) + log(1-accuray_list[4]))/(log(accuray_list[5]) + log(accuray_list[4]) + log(1-accuray_list[5]) + log(1-accuray_list[4]))
    except (ValueError, ZeroDivisionError):
        SEDI = float('nan')
    accuray_list = np.append(accuray_list, SEDI)
    return optimal_threshold, accuray_list, result_list


def test_eval(ytrue, ypred, threshold = None): 
    """Scores at a fixed threshold on P(non-fog), in REPORT_LABELS order."""
    length = len(ypred) 
    ypred_ = [0]*length

    for i in range(length):
        prob = ypred[i, 1] 
        if prob > threshold:
            ypred_[i] = 1
        else:
            ypred_[i] = 0
            
            
    ypred_ = np.array(ypred_)

    Hit, MISS, FA, CR = confusion_matrix(ytrue, ypred_, labels=[0, 1]).ravel()
    
    POD  = Hit/(Hit+MISS+1e-6)
    F    = FA/(FA+CR+1e-6)
    FAR  = FA/(Hit+FA+1e-6)
    CSI  = Hit/(Hit+FA+MISS+1e-6)
    PSS  = ((Hit*CR)-(FA*MISS))/((FA+CR)*(Hit+MISS)+1e-6)
    HSS  = (2*((Hit*CR)-(FA*MISS)))/(((Hit+MISS)*(MISS+CR))+((Hit+FA)*(FA+CR))+1e-6)
    ORSS = ((Hit*CR)-(FA*MISS))/((Hit*CR)+(FA*MISS)+1e-6)
    CSS  = ((Hit*CR)-(FA*MISS))/((Hit+FA)*(MISS+CR)+1e-6)
    

    # SEDI is undefined at POD or F of exactly 0 or 1; clip as in skilled_metrics
    POD_s = min(max(POD, 0.001), 0.999)
    F_s   = min(max(F, 0.001), 0.999)
    try:
        SEDI = (log(F_s) - log(POD_s) - log(1-F_s) + log(1-POD_s))/(log(F_s) + log(POD_s) + log(1-F_s) + log(1-POD_s))
    except ZeroDivisionError:
        SEDI = float('nan')
    
    
    output = [Hit, MISS, FA, CR, POD, F, FAR, CSI, PSS, HSS, ORSS, CSS, SEDI]
    
    return output


REPORT_LABELS = ['Hit', 'Miss', 'FA', 'CR', 'POD', 'F', 'FAR', 'CSI', 'PSS', 'HSS', 'ORSS', 'CSS', 'SEDI']


def evaluate_with_training_threshold(train, val, test, metric='HSS'):
    """
    Choose the threshold that maximises `metric` on the training data and apply it
    unchanged to validation and test (Kamangir et al. 2021, Sec. 3.1).
    Each argument is (ytrue, ypred).
    Returns (threshold, [train_scores, val_scores, test_scores]).
    """
    threshold, train_scores, _ = skilled_metrics(train[0], train[1], metric)
    return threshold, [list(train_scores), test_eval(val[0], val[1], threshold), test_eval(test[0], test[1], threshold)]


SPLIT_NAMES = ('training', 'validation', 'testing')


def max_hss(ytrue, p_nonfog):
    """Highest HSS and its threshold over the same thresholds as Optimal_Thr (vectorised).

    Returns (hss, threshold); the last of tied maxima is kept.
    """
    thresholds = np.arange(0, 1, 0.001)
    obs = (np.asarray(ytrue) == 0)[:, None]
    pred = np.asarray(p_nonfog)[:, None] <= thresholds[None, :]
    a, b = (pred & obs).sum(0), (pred & ~obs).sum(0)
    c, d = (~pred & obs).sum(0), (~pred & ~obs).sum(0)
    hss = 2 * (a * d - b * c) / ((a + c) * (c + d) + (a + b) * (b + d) + 1e-6)
    best = np.where(hss == hss.max())[0][-1]
    return float(hss[best]), float(thresholds[best])


def evaluate_with_station_thresholds(train, val, test, metric='HSS'):
    """
    As evaluate_with_training_threshold, but with one threshold per station, chosen on
    that station's training samples. A station without training fog cases uses the
    pooled training threshold.
    Each argument is (ytrue, ypred, station), station holding the station id of each sample.
    Returns (thresholds {station: thr}, pooled [train, val, test] scores,
             {station: [train, val, test] scores}); None where a split has no samples
    of that station.
    """
    global_thr = skilled_metrics(np.asarray(train[0]), np.asarray(train[1]), metric)[0]
    y_tr, p_tr, s_tr = (np.asarray(a) for a in train)
    thresholds = {}
    for st in sorted(set(s_tr)):
        sel = s_tr == st
        thresholds[st] = skilled_metrics(y_tr[sel], p_tr[sel], metric)[0] if (y_tr[sel] == 0).any() else global_thr
    pooled, per_station = [], {st: [] for st in thresholds}
    for split in (train, val, test):
        ytrue, ypred, station = (np.asarray(a) for a in split)
        thr = np.array([thresholds.get(s, global_thr) for s in station], dtype=float)
        # Apply each sample's own threshold by shifting: P(non-fog) > thr  <=>  P(non-fog) - thr + 0.5 > 0.5
        shifted = np.c_[np.zeros(len(thr)), ypred[:, 1] - thr + 0.5]
        pooled.append(test_eval(ytrue, shifted, 0.5))
        for st in thresholds:
            sel = station == st
            per_station[st].append(test_eval(ytrue[sel], ypred[sel], thresholds[st]) if sel.any() else None)
    return thresholds, pooled, per_station


def station_score_table(split_data, metric='HSS'):
    """
    Pooled ('all') and per-station scores under two threshold rules:
      thresholds='global'       one threshold chosen on all training samples
      thresholds='per_station'  one threshold per station, chosen on its training samples
    split_data maps each of SPLIT_NAMES to (ytrue, ypred, station).
    Returns (rows, global threshold, {station: threshold}).
    """
    data = [tuple(np.asarray(a) for a in split_data[s]) for s in SPLIT_NAMES]
    g_thr, g_scores = evaluate_with_training_threshold(*[(y, p) for y, p, _ in data], metric=metric)
    s_thr, s_pooled, _ = evaluate_with_station_thresholds(*data, metric=metric)
    rows = []
    for i, split in enumerate(SPLIT_NAMES):
        y, p, st = data[i]

        def add(mode, station, thr, scores, sel):
            rows.append({'thresholds': mode, 'split': split, 'station': station, 'threshold': thr,
                         'samples': int(sel.sum()), 'fog': int((y[sel] == 0).sum()),
                         **dict(zip(REPORT_LABELS, [float(v) for v in scores]))})

        everything = np.ones(len(y), bool)
        add('global', 'all', g_thr, g_scores[i], everything)
        add('per_station', 'all', float('nan'), s_pooled[i], everything)
        for station in sorted(set(st)):
            sel = st == station
            add('global', station, g_thr, test_eval(y[sel], p[sel], g_thr), sel)
            thr = s_thr.get(station, g_thr)
            add('per_station', station, thr, test_eval(y[sel], p[sel], thr), sel)
    return rows, g_thr, s_thr


def write_metrics_report(filename, threshold, scores, split_name):
    """Write one '<label>: <value>' line per score."""
    with open(filename, 'w') as f:
        f.write(f'Threshold: {threshold:.4f} (HSS-optimal on the training data)\n')
        f.write(f'Split: {split_name}\n')
        for label, val in zip(REPORT_LABELS, scores):
            f.write(f'{label}: {val:.4f}\n' if val == val else f'{label}: NaN\n')


def plot_loss_function(history, save_name):
    """Accuracy and loss curves per epoch; history.history holds the Keras-style keys."""
    import matplotlib
    matplotlib.use('Agg')  # no display needed

    train_acc = history.history['accuracy']
    val_acc   = history.history['val_accuracy']
    train_loss = history.history['loss']
    val_loss   = history.history['val_loss']
    epochs = range(1, len(val_acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    ax1.plot(epochs, train_acc,  'o-', label='Training Accuracy')
    ax1.plot(epochs, val_acc,    'o-', label='Validation Accuracy')
    ax1.set_title('Accuracy Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, train_loss, 'o-', label='Training Loss')
    ax2.plot(epochs, val_loss,   'o-', label='Validation Loss')
    ax2.set_title('Loss Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_confusion_matrix(ytrue, ypred, save_name, title="Confusion Matrix", threshold=0.5):
    """
    Confusion-matrix heatmap.
    ytrue: true labels (0 = fog, 1 = non-fog).
    ypred: (N, 2) probabilities, class 1 where ypred[:, 1] > threshold (as in test_eval),
           or already a vector of predicted classes.
    """
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    
    if ypred.ndim == 2:
        y_pred_class = (ypred[:, 1] > threshold).astype(int)
    else:
        y_pred_class = ypred
        
    cm = confusion_matrix(ytrue, y_pred_class, labels=[0, 1])
    
    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                     xticklabels=['Fog (0)', 'No Fog (1)'],
                     yticklabels=['Fog (0)', 'No Fog (1)'],
                     annot_kws={"size": 16})
    
    plt.title(title, fontsize=18)
    plt.ylabel('True Label', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14, rotation=0)
    plt.tight_layout()
    plt.savefig(save_name, dpi=150)
    plt.close()


# Default font sizes for all figures
FONT_SIZE = 20
plt.rc('font', size=FONT_SIZE)
plt.rc('axes', titlesize=FONT_SIZE)
plt.rc('axes', labelsize=FONT_SIZE)
plt.rc('xtick', labelsize=FONT_SIZE)
plt.rc('ytick', labelsize=FONT_SIZE)
plt.rc('legend', fontsize=FONT_SIZE)
plt.rc('figure', titlesize=FONT_SIZE)
