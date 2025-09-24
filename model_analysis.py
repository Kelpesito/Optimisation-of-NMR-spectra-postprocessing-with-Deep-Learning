import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from scipy.stats import skew, kurtosis
import pandas as pd
from IPython.display import display
import os
import itertools
from statannotations.Annotator import Annotator

from losses import *
from peak_areas import calculate_peak_int_errors, map_peak_spectrum
from peak_snr import calculate_snr
from get_dataset import prepare_dataset, prepare_multioutput_dataset


def plot_example_prediction(model_name, n, x_test, y_pred, y_test):
    plt.subplots(1,2, figsize=(10,3))
    plt.subplot(1,2,1)
    plt.plot(y_pred[n], label="Prediction", alpha=0.7, color="blue", linewidth=2)
    plt.plot(y_test[n], label="Ground-truth", alpha=0.7, color="green", linewidth=2)
    plt.plot(x_test[n], label="Input", alpha=0.7, color="gray", linewidth=2)
    plt.plot(np.ravel(y_pred[n]) - y_test[n], label="Error", alpha=0.7, color="red", linewidth=2)
    plt.legend()
    plt.xlabel("n")
    plt.ylabel("Intensity (A.U.)")
    plt.title("Comparison between Prediction, Ground Truth and Error", weight="bold")

    plt.subplot(1,2,2)
    plt.plot(np.ravel(y_pred[n]) - y_test[n], label="Error", alpha=0.7, color="red", linewidth=2)
    plt.xlabel("n")
    plt.ylabel("Intensity (A.U.)")
    plt.title("Error between Ground Truth and Prediction", weight="bold")

    plt.suptitle(f"Example of a prediction spectrum. {model_name}")
    sns.despine()
    plt.tight_layout()
    plt.savefig("model_analysis/example_" + model_name + ".png", dpi=300, bbox_inches='tight')
    plt.show()
    
    
def plot_example_prediction_2(n, x_test, y_pred, y_test, title, save=None):
    plt.subplots(2,1, figsize=(5,5), sharey=True)
    plt.subplot(2,1,1)
    plt.plot(y_pred[n], label="Prediction", alpha=0.7, color="blue", linewidth=2)
    plt.plot(y_test[n], label="Ground-truth", alpha=0.7, color="green", linewidth=2)
    plt.plot(x_test[n], label="Input", alpha=0.5, color="gray", linewidth=2)
    plt.legend(loc="upper left", bbox_to_anchor=(1.05, 1), borderaxespad=0.)
    plt.xlabel("n")
    plt.ylabel("Intensity (A.U.)")
    plt.title("Comparison between Input, Prediction\nand Ground Truth", weight="bold")

    plt.subplot(2,1,2)
    plt.plot(y_test[n]-np.ravel(y_pred[n]), label="Error", alpha=0.7, color="red", linewidth=2)
    plt.xlabel("n")
    plt.ylabel("Intensity (A.U.)")
    plt.title("Error between Ground Truth and Prediction", weight="bold")


    plt.suptitle(f"Example of a prediction spectrum.\n{title}")
    sns.despine()
    plt.tight_layout()
    if save:
        plt.savefig("model_analysis/example_figs/" + save + ".png", dpi=300, bbox_inches='tight')
    plt.show()
    

def calculate_metrics(y_test, y_pred):
    MAEs = []
    RMSEs = []
    SSIMs = []
    SARs = []
    cors = []
    int_difs = []
    for y_true_i, y_pred_i in zip(y_test, y_pred):
        y_pred_i = tf.cast(np.ravel(y_pred_i), tf.float32)
        
        mae = float(MAE(y_true_i, y_pred_i))
        rmse = float(RMSE(y_true_i, y_pred_i))
        ssim = float(SSIM(y_true_i, y_pred_i))
        sar = float(relative_SAR(y_true_i, y_pred_i))
        corr = cross_corr(y_true_i, y_pred_i)
        int_dif = int_dif_error(y_true_i, y_pred_i)
        
        MAEs += [mae]
        RMSEs += [rmse]
        SSIMs += [ssim]
        SARs += [sar]
        cors += [corr]
        int_difs += [int_dif]
    
    return MAEs, RMSEs, SSIMs, SARs, cors, int_difs


def plot_metric(metric):
    sns.histplot(metric, kde=True)
    plt.axvline(np.mean(metric), color="red", linewidth=2, linestyle="--", label=f"Mean = {np.mean(metric):.5f}")
    plt.axvline(np.median(metric), color="orange", linewidth=2, linestyle="--", label=f"Median = {np.median(metric):.5f}")
    plt.axvline(np.quantile(metric, 0.25), color="lime", linewidth=2, linestyle="-.", label=f"Q1 = {np.quantile(metric, 0.25):.5f}")
    plt.axvline(np.quantile(metric, 0.75), color="lime", linewidth=2, linestyle="-.", label=f"Q3 = {np.quantile(metric, 0.75):.5f}")
    plt.axvline(np.quantile(metric, 0.05), color="darkorchid", linewidth=2, linestyle="-.", label=f"p5 = {np.quantile(metric, 0.05):.5f}")
    plt.axvline(np.quantile(metric, 0.95), color="darkorchid", linewidth=2, linestyle="-.", label=f"p95 = {np.quantile(metric, 0.95):.5f}")
    plt.legend(fontsize=10)


def plot_metrics(model_name, MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals=None, peak_snr_improvements=None):
    
    nrows = 4 if peak_snr_finals is None else 5
    
    plt.subplots(nrows,2, figsize=(10,3*nrows))
    plt.subplot(nrows,2,1)
    plot_metric(MAEs)
    plt.xlabel("Mean Absolute Error (A.U.)", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Distribution of Mean Absolute Errors", weight="bold", fontsize=14)

    plt.subplot(nrows,2,2)
    plot_metric(RMSEs)
    plt.xlabel("Root Mean Square Error (A.U.)", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Distribution of RMSEs", weight="bold", fontsize=14)

    plt.subplot(nrows,2,3)
    plot_metric(SSIMs)
    plt.xlabel("Structural Similarity Index Measure", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Distribution of SSIMs", weight="bold", fontsize=14)

    plt.subplot(nrows,2,4)
    plot_metric(cors)
    plt.xlabel("Normalized Cross-Correlation", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Distribution of normalized Cross-Correlation", weight="bold", fontsize=14)
    
    plt.subplot(nrows,2,5)
    plot_metric(SARs)
    plt.xlabel("Signal to Artifact Ratio (dB)", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Distribution of SAR", weight="bold", fontsize=14)
    
    plt.subplot(nrows,2,6)
    plt.axis(False)

    plt.subplot(nrows,2,7)
    plot_metric(int_difs)
    plt.xlabel("Relative integral difference (%)", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Distribution of relative integral difference", weight="bold", fontsize=14)

    plt.subplot(nrows,2,8)
    plot_metric(peak_int_errors)
    plt.xlabel("Relative peak area error (%)", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("Distribution of relative peak area error", weight="bold", fontsize=14)
    
    if peak_snr_finals is not None:
        plt.subplot(nrows,2,9)
        plot_metric(peak_snr_finals)
        plt.xlabel("Peak Signal to Noise Ratio (dB)", fontsize=12)
        plt.ylabel("Count", fontsize=12)
        plt.title("Distribution of pSNR", weight="bold", fontsize=14)
        
        plt.subplot(nrows,2,10)
        plot_metric(peak_snr_improvements)
        plt.xlabel("Peak Signal to Noise Ratio improvement (dB)", fontsize=12)
        plt.ylabel("Count", fontsize=12)
        plt.title(r"Distribution of $\Delta$pSNR", weight="bold", fontsize=14)

    plt.suptitle(f"Test metrics for model:\n{model_name}", fontsize=14)
    sns.despine()
    plt.tight_layout()
    plt.savefig("model_analysis/metrics_" + model_name + ".png", dpi=300, bbox_inches='tight')
    plt.show()
    

def calc_stats(array):
    return {
        'mean': np.mean(array),
        'median': np.median(array),
        'std': np.std(array),
        'Q1': np.percentile(array, 25),
        'Q3': np.percentile(array, 75),
        'IQR': np.percentile(array, 75) - np.percentile(array, 25),
        "p5": np.percentile(array, 5),
        "p95": np.percentile(array, 95),
        "p95 - p5": np.percentile(array, 95) - np.percentile(array, 5),
        'skewness': skew(array),
        'kurtosis': kurtosis(array),
    }


def get_df_stats(MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals=None, peak_snr_improvements=None):
    metrics = {
        "MAE (A.U.)": MAEs,
        "RMSE (A.U.)": RMSEs,
        "SSIM": SSIMs,
        "SAR (dB)": SARs,
        "cross-corr": cors,
        "integral-error (%)": int_difs,
        "peak-area-error (%)": peak_int_errors}
    if peak_snr_finals is not None:
        metrics["peak-SNR (dB)"] = peak_snr_finals
        metrics["peak-SNR improvement (dB)"] = peak_snr_improvements

    df_stats = pd.DataFrame({nombre: calc_stats(valores) for nombre, valores in metrics.items()}).T
    
    return df_stats


def bootstrap_ci(data, stat_func=np.mean, n_bootstrap=10000, ci=95, seed=452025, name="mean"):
    if seed:
        np.random.seed(seed)
    n = len(data)
    stats = []
    
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        stat = stat_func(sample)
        stats.append(stat)
    
    alpha = 100 - ci
    lower = np.percentile(stats, alpha / 2)
    upper = np.percentile(stats, 100 - alpha / 2)
    
    return {f"{name} lower_CI": lower, f"{name} upper_CI": upper}


def get_df_ci(MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals=None, peak_snr_improvements=None,
              seed=45205, stat_func=np.mean, name="mean"):
    metrics = {
        "MAE (A.U.)": MAEs,
        "RMSE (A.U.)": RMSEs,
        "SSIM": SSIMs,
        "SAR (dB)": SARs,
        "cross-corr": cors,
        "integral-error (%)": int_difs,
        "peak-area-error (%)": peak_int_errors}
    
    if peak_snr_finals is not None:
        metrics["peak-SNR (dB)"] = peak_snr_finals
        metrics["peak-SNR improvement (dB)"] = peak_snr_improvements
    
    df_ci = pd.DataFrame({nombre: bootstrap_ci(valores, seed=seed, stat_func=stat_func, name=name) for nombre, valores in metrics.items()}).T
    return df_ci


def model_analysis(model_name, model_path, x_test, y_test, seed=4052025, multioutput=None, loss=None, noised=None, **kwargs):
    
    np.random.seed(seed)
    
    # Load model
    if loss:
        model = tf.keras.models.load_model(model_path,
                                           custom_objects={"SSIM": SSIM, "relative_SAR": relative_SAR, "loss": loss(**kwargs),
                                                           "MAE_metric": MAE_metric, "SSIM_metric": SSIM_metric,
                                                           "relative_SAR_metric": relative_SAR_metric, "RMSE_metric": RMSE_metric})
    else:
        model = tf.keras.models.load_model(model_path,
                                           custom_objects={"SSIM": SSIM, "relative_SAR": relative_SAR,
                                                           "MAE_metric": MAE_metric, "SSIM_metric": SSIM_metric,
                                                           "relative_SAR_metric": relative_SAR_metric, "RMSE": RMSE,
                                                           "RMSE_metric": RMSE_metric})
    
    # Evaluate model
    print("Evaluating model...")
    model.evaluate(x_test, y_test)
    
    # Get predictions
    print("Obtaining predictions...")
    y_pred = model.predict(x_test)
    
    if multioutput:
        y_pred = y_pred[:,-1,:]
        y_test = y_test[:,-1,:]
    
    y_pred = y_pred[:,:,0]
    
    # Example of prediction
    n = np.random.randint(len(y_pred))  # Select a random spectrum
    plot_example_prediction(model_name, n, x_test, y_pred, y_test)
    
    # Calculate metrics
    MAEs, RMSEs, SSIMs, SARs, cors, int_difs = calculate_metrics(y_test, y_pred)
    peak_int_errors = calculate_peak_int_errors(model_name, y_test, y_pred, n)
    peak_int_errors = np.array(peak_int_errors)
    peak_int_errors = peak_int_errors[~np.isnan(peak_int_errors)]
    if noised is not None:
        peak_snr_initials = np.array(calculate_snr(x_test, noised - y_test, y_test))
        peak_snr_finals = np.array(calculate_snr(y_pred, y_pred - y_test, y_test))
        peak_snr_improvements = peak_snr_finals - peak_snr_initials
        peak_snr_improvements = peak_snr_improvements[~np.isnan(peak_snr_improvements)]
    else:
        peak_snr_finals, peak_snr_improvements = None, None
    
    plot_metrics(model_name, MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals, peak_snr_improvements)
    
    # DataFrames with statistics and confidence intervals
    df_stats = get_df_stats(MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals, peak_snr_improvements)
    display(df_stats)
    df_stats.to_csv("model_analysis/stats_" + model_name + ".csv")
    
    df_ci_mean = get_df_ci(MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals, peak_snr_improvements, seed=seed)
    df_ci_median = get_df_ci(MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals, peak_snr_improvements, seed=seed,
                          stat_func=np.median, name="median")
    df_ci_std = get_df_ci(MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals, peak_snr_improvements, seed=seed,
                          stat_func=np.std, name="std")
    df_ci_p5 = get_df_ci(MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals, peak_snr_improvements, seed=seed,
                         stat_func=lambda x: np.percentile(x, 5), name="p5")
    df_ci_p95 = get_df_ci(MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals, peak_snr_improvements, seed=seed,
                         stat_func=lambda x: np.percentile(x, 95), name="p95")
    df_ci_p95_p5 = get_df_ci(MAEs, RMSEs, SSIMs, SARs, cors, int_difs, peak_int_errors, peak_snr_finals, peak_snr_improvements, seed=seed,
                             stat_func=lambda x: np.percentile(x, 95) - np.percentile(x, 5), name="p95 - p5")
    df_ci = pd.concat([df_ci_mean, df_ci_median, df_ci_std, df_ci_p5, df_ci_p95, df_ci_p95_p5], axis=1)
    display(df_ci)
    df_ci.to_csv("model_analysis/confidence_intervals_" + model_name + ".csv")
    
    
def comparison_models(param):
    stats = ["Mean", "Median", "Std", "p5", "p95", "p95 - p5"]
    files_list = os.listdir("model_analysis")
    dic = {}
    for file in files_list:
        if file.endswith(".csv") and file.startswith("confidence_intervals_"):
            name = file.split("confidence_intervals_")[1].split(".csv")[0]
            try:
                dic[name] = {}
                
                df_ci = pd.read_csv("model_analysis/" + file, index_col=0)
                df_stats = pd.read_csv("model_analysis/stats_" + name + ".csv", index_col=0)
                for stat in stats:
                    l_ci = df_ci.loc[param][stat.lower() + " lower_CI"]
                    u_ci = df_ci.loc[param][stat.lower() + " upper_CI"]
                    x = df_stats.loc[param][stat.lower()]
                    
                    dic[name][stat] = f"{x:.4f} [{l_ci:.4f}, {u_ci:.4f}]"
            
            except KeyError:
                del dic[name]
    
    df = pd.DataFrame(dic).T
    display(df)
    df.to_csv("model_analysis/comparison_" + param + ".csv")


def bootstrap_pval(stat_func, *groups, n_bootstrap=10000, seed=162025):
    if seed:
        np.random.seed(seed)

    n_groups = len(groups)
    sizes = [len(g) for g in groups]
    all_data = np.concatenate(groups)
    
    # Estadísticos reales
    observed = [stat_func(g) for g in groups]
    
    # Diferencias observadas entre pares
    pair_indices = list(itertools.combinations(range(n_groups), 2))
    diffs = {pair: abs(observed[pair[0]] - observed[pair[1]]) for pair in pair_indices}
    
    # Distribución nula
    null_diffs = {pair: [] for pair in pair_indices}

    for _ in range(n_bootstrap):
        np.random.shuffle(all_data)
        samples = [all_data[sum(sizes[:i]):sum(sizes[:i+1])] for i in range(n_groups)]
        values = [stat_func(s) for s in samples]
        for i, j in pair_indices:
            diff = abs(values[i] - values[j])
            null_diffs[(i, j)].append(diff)
    
    # Cálculo de p-valores empíricos
    p_vals = {
        pair: np.mean(np.array(null_diffs[pair]) >= diffs[pair])
        for pair in pair_indices
    }

    return observed, diffs, p_vals


def build_pval_table(metrics, stats_dict, n):
    table = []
    for metric_name in metrics:
        for stat_name, stat_func in stats_dict.items():
            groups = [metrics[metric_name][i] for i in range(n)]
            obs, diffs, pvals = bootstrap_pval(stat_func, *groups)

            for (i, j), d in diffs.items():
                row = {
                    "Metric": metric_name,
                    "Statistic": stat_name,
                    "Group 1": f"g{i+1}",
                    "Group 2": f"g{j+1}",
                    "Value 1": obs[i],
                    "Value 2": obs[j],
                    "Difference": d,
                    "p-value": pvals[(i, j)]
                }
                table.append(row)

    df = pd.DataFrame(table)
    df = df[["Metric", "Statistic", "Group 1", "Group 2", "Value 1", "Value 2", "Difference", "p-value"]]
    df = df.sort_values(by=["Metric", "Statistic", "Group 1", "Group 2"]).reset_index(drop=True)
    display(df)
    
    return df


def get_p_values(n, input_dataset, output_dataset, model_paths, losses, multioutputs_dataset, multioutputs_model, table_path,
                 noised=False, included_noise=None):
    x_train = {}
    y_train = {}
    x_test = {}
    y_test = {}
    y_pred = {}
    model = {}
    
    metrics = {"RMSE (A.U.)": {}, 
               "cross-corr": {},
               "SAR (dB)": {},
               "integral-error (%)": {},
               "peak-area-error (%)": {}}
    if noised:
        noise = {}
        metrics["peak-SNR (dB)"] = {}
        metrics["peak-SNR improvement (dB)"] = {}
    
    for i in range(n):
        # Get datasets
        print("Preparing dataset...")
        if not multioutputs_dataset[i]:
            (x_train[i], y_train[i]), (x_test[i], y_test[i]) = prepare_dataset(input_dataset[i], output_dataset[i])
        else:
            (x_train[i], y_train[i]), (x_test[i], y_test[i]) = prepare_multioutput_dataset(input_dataset[i], output_dataset[i])
            
        if noised:
            noise[i] = y_test[i][:,0,:]
            if not included_noise[i]:
                y_test[i] = y_test[i][:,1:,:]
        
        # Get models
        print("Loading model...")
        if losses[i] is None:
            model[i] = tf.keras.models.load_model(model_paths[i],
                                                  custom_objects={"SSIM": SSIM, "relative_SAR": relative_SAR,
                                                                  "MAE_metric": MAE_metric, "SSIM_metric": SSIM_metric,
                                                                  "relative_SAR_metric": relative_SAR_metric, "RMSE": RMSE,
                                                                  "RMSE_metric": RMSE_metric})
        else:
            model[i] = tf.keras.models.load_model(model_paths[i],
                                                  custom_objects={"SSIM": SSIM, "relative_SAR": relative_SAR, "loss": losses[i],
                                                                  "MAE_metric": MAE_metric, "SSIM_metric": SSIM_metric,
                                                                  "relative_SAR_metric": relative_SAR_metric, "RMSE_metric": RMSE_metric})
        
        # Get predicts
        print("Getting predictions...")
        y_pred[i] = model[i].predict(x_test[i])
        
        # Process predicts
        if multioutputs_model[i]:
            y_pred[i] = y_pred[i][:,-1,:]
        if multioutputs_dataset[i]:
            y_test[i] = y_test[i][:,-1,:]
        
        y_pred[i] = y_pred[i][:,:,0]
        
        print(y_pred[i].shape,  y_test[i].shape)
        
        # Get metrics
        print("Getting metrics...")
        metrics["RMSE (A.U.)"][i] = []
        metrics["cross-corr"][i] = []
        metrics["SAR (dB)"][i] = []
        metrics["integral-error (%)"][i] = []
        for y_true_i, y_pred_i in zip(y_test[i], y_pred[i]):
            y_pred_i = tf.cast(np.ravel(y_pred_i), tf.float32)
            rmse = float(RMSE(y_true_i, y_pred_i))
            corr = cross_corr(y_true_i, y_pred_i)
            sar = float(relative_SAR(y_true_i, y_pred_i))
            int_dif = int_dif_error(y_true_i, y_pred_i)
            metrics["RMSE (A.U.)"][i] += [rmse]
            metrics["cross-corr"][i] += [corr]
            metrics["SAR (dB)"][i] += [sar]
            metrics["integral-error (%)"][i] += [int_dif]
        metrics["peak-area-error (%)"][i] = calculate_peak_int_errors(model_name=None, y_test=y_test[i], y_pred=y_pred[i], n=None, plot=False)
        metrics["peak-area-error (%)"][i] = np.array(metrics["peak-area-error (%)"][i])
        metrics["peak-area-error (%)"][i] = metrics["peak-area-error (%)"][i][~np.isnan(metrics["peak-area-error (%)"][i])]
        if noised:
            peak_snr_initials = np.array(calculate_snr(x_test[i], noise[i] - y_test[i], y_test[i]))
            metrics["peak-SNR (dB)"][i] = np.array(calculate_snr(y_pred[i], y_pred[i] - y_test[i], y_test[i]))
            metrics["peak-SNR improvement (dB)"][i] = metrics["peak-SNR (dB)"][i] - peak_snr_initials
            metrics["peak-SNR improvement (dB)"][i] = metrics["peak-SNR improvement (dB)"][i][~np.isnan(metrics["peak-SNR improvement (dB)"][i])]
        
    stats = {"Mean": lambda x: np.mean(x),
             "Median": lambda x: np.median(x),
             "Std": lambda x: np.std(x),
             "p5": lambda x: np.percentile(x, 5),
             "p95": lambda x: np.percentile(x, 95),
             "p95 - p5": lambda x: np.percentile(x, 95) - np.percentile(x, 5)}
    
    # Calculate p-values
    for metric in metrics:
        print(f"\nMetric: {metric}")
        for name, func in stats.items():
            groups = [metrics[metric][i] for i in range(n)]
            obs, diffs, pvals = bootstrap_pval(func, *groups)

            print(f"\nStatistics: {name}")

            # Show observed values
            for i, val in enumerate(obs):
                print(f"  g{i+1}: {val:.4f}")

            # Show differences and p-values
            for (i, j), d in diffs.items():
                p = pvals[(i, j)]
                print(f"  g{i+1} vs g{j+1}: Δ = {d:.4f}, p = {p}")
    
    # Show table
    print("Preparing p-values table...")
    df = build_pval_table(metrics, stats, n)
    df.to_csv(f"{table_path}.csv", index=False)


def get_significance_stars(p):
    if p <= 0.0001:
        return "****"
    if p <= 0.001:
        return "***"
    if p <= 0.01:
        return "**"
    if p <= 0.05:
        return "*"
    return None   # <- en vez de "n.s.", devuelve None


def plot_significance(pvalues_path, ci_paths, colors, model_names, figure_path, x_fig=12):
    # Load dataframes
    pvalues_df = pd.read_csv(pvalues_path)
    ci_dfs = {group: pd.read_csv(path) for group, path in ci_paths.items()}
    
    metrics = pvalues_df['Metric'].unique()  # Metric names
    statistics = pvalues_df['Statistic'].unique()  # Statistics names
    groups = list(ci_paths.keys())  # Groups (models)
    box_pairs = list(itertools.combinations(groups, 2))  # Pairs of groups
    
    for metric in metrics:
        # Create figure for metric
        fig, axs = plt.subplots(3, 2, figsize=(x_fig, 10), constrained_layout=True)
        fig.suptitle(f"Metric: {metric}", fontsize=18, y=1.02, weight="bold")
        for i, stat in enumerate(statistics):
            ax = axs.ravel()[i]
            
            # Get observed value for each group
            observed = {}
            for group in groups:
                row = pvalues_df[(pvalues_df['Metric'] == metric) 
                                 & (pvalues_df['Statistic'] == stat)
                                 & (pvalues_df['Group 1']   == group)]
                if not row.empty:
                    observed[group] = row['Value 1'].iloc[0]
                else:
                    row = pvalues_df[(pvalues_df['Metric'] == metric) 
                                     & (pvalues_df['Statistic'] == stat) 
                                     & (pvalues_df['Group 2']   == group)]
                    observed[group] = row['Value 2'].iloc[0]
            
            # Get confidence interval for each group
            heights = []
            ci_lower = []
            ci_upper = []
            for grp in groups:
                df_ci = ci_dfs[grp]
                metric_col = df_ci.columns[0]
                row_ci = df_ci[df_ci[metric_col] == metric].iloc[0]
                
                val = observed[grp]
                heights.append(val)
                
                lower_col = f"{stat.lower()} lower_CI"
                upper_col = f"{stat.lower()} upper_CI"
                lower_val = row_ci[lower_col]
                upper_val = row_ci[upper_col]
                
                ci_lower.append(val - lower_val)
                ci_upper.append(upper_val - val)
            
            # Barplot
            df_plot = pd.DataFrame({'group': groups, 'value': heights})
            bars = sns.barplot(data=df_plot, x='group', y='value', hue='group', width=0.4, dodge=False,
                               palette=colors, errorbar=None, legend=False, ax=ax)
            ax.set_xlabel("Model", fontsize=12)
            ax.set_ylabel("Value", fontsize=12)
            ax.set_title(stat, fontsize=14, weight="bold")
            
            ax.set_xticks(groups)
            ax.set_xticklabels(model_names)
            
            # Errorbars
            x_positions = list(range(len(groups)))
            ax.errorbar(x_positions, heights, yerr=[ci_lower, ci_upper],
                        fmt='none', ecolor='black', capsize=5, lw=1.5)
            
            # Añadir etiquetas con los valores observados
            ymin, ymax = ax.get_ylim()
            yrange = max(ymax - ymin, 1e-9)
            new_ymin = min(ymin, 0) - 0.02 * yrange
            new_ymax = max(ymax, 0) + 0.02 * yrange
            ax.set_ylim(new_ymin, new_ymax)
            # Posición de las etiquetas: un poco por encima de 0
            label_y = 0 + 0.02 * (new_ymax - new_ymin)

            for x, val in zip(x_positions, heights):
                ax.text(
                    x, label_y, f"{val:.3g}",
                    ha='center', va='bottom', fontsize=10
                )
            
            # Get p-values
            sig_pairs = []
            sig_stars = []
            for (group_a, group_b) in box_pairs:
                pair_row = pvalues_df[(pvalues_df['Metric'] == metric)
                                      & (pvalues_df['Statistic'] == stat)
                                      & (((pvalues_df['Group 1'] == group_a)
                                          & (pvalues_df['Group 2'] == group_b))
                                         | ((pvalues_df['Group 1'] == group_b) 
                                            & (pvalues_df['Group 2'] == group_a)))]
                pval = pair_row['p-value'].iloc[0]
                star = get_significance_stars(pval)
                if star is not None:   # solo guarda las significativas
                    sig_pairs.append((group_a, group_b))
                    sig_stars.append(star)

            # Solo anotar si hay significancia
            if sig_pairs:
                annot = Annotator(ax, sig_pairs, data=df_plot, x="group", y="value")
                annot.configure(verbose=0, fontsize=12)
                annot.set_custom_annotations(sig_stars) 
                annot.annotate()
            
        sns.despine()
        fig.savefig(f"{figure_path}_{metric}.png", dpi=300, bbox_inches="tight")
        plt.show()


def noise_ampt(noised, y_test):
    ampts = []
    for i in range(1000):
        ampts += [np.std(np.abs(noised[i,:] - y_test[i,:]))]
    return ampts


def test_analysis(x_test, y_test, y_pred, noised):
    # Get global metrics
    MAEs, RMSEs, SSIMs, SARs, cors, int_difs = calculate_metrics(y_test, y_pred)
    n_ampt = noise_ampt(noised, y_test)
    
    # Global pairplot
    plt.figure()
    data = pd.DataFrame({"MAE": MAEs, "RMSE": RMSEs, "SSIM": SSIMs, "SAR": SARs, "cor": cors, "|int_dif|": np.abs(int_difs), "noise_std": n_ampt})
    g = sns.pairplot(data, corner=True, diag_kind="kde")
    for ax in g.axes.flat:
        if ax is not None:
            ax.set_xlabel(ax.get_xlabel(), fontsize=16) 
            ax.set_ylabel(ax.get_ylabel(), fontsize=16)
    plt.suptitle("Global metric distributions", fontweight="bold", fontsize=16)
    plt.savefig("model_analysis/Final_analysis_Global_metrics.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Global correlation matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(data.corr(method='spearman'), annot=True, fmt=".2f", cmap="bwr", center=0)
    plt.title("Correlation matrix - Global metrics", fontweight="bold", fontsize=16)
    plt.savefig("model_analysis/Final_analysis_Global_corr_matrix.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    
    # Get peak metrics
    peak_int_errors = calculate_peak_int_errors("", y_test, y_pred, n=None, plot=False)
    peak_int_errors = np.array(peak_int_errors)
    peak_int_errors = peak_int_errors[~np.isnan(peak_int_errors)]

    peak_snr_initials = np.array(calculate_snr(x_test, noised, y_test))
    peak_snr_finals = np.array(calculate_snr(y_pred[:,:,0], y_pred[:,:,0] - y_test, y_test))

    peak_snr_improvements = peak_snr_finals - peak_snr_initials
    peak_snr_improvements = peak_snr_improvements[~np.isnan(peak_snr_improvements)]
    
    spectrum_peak_map = map_peak_spectrum(y_test)
    
    # Peak pairplot
    data_peak = pd.DataFrame({"pSNR_initial": peak_snr_initials, "pSNR_final": peak_snr_finals, "ΔpSNR": peak_snr_improvements,
                              "|pIE|": np.abs(peak_int_errors)})
    g = sns.pairplot(data_peak, corner=True, diag_kind="kde")
    for ax in g.axes.flat:
        if ax is not None:
            ax.set_xlabel(ax.get_xlabel(), fontsize=16) 
            ax.set_ylabel(ax.get_ylabel(), fontsize=16)
    plt.suptitle("Peak metric distributions", fontweight="bold", fontsize=16)
    plt.savefig("model_analysis/Final_analysis_Peak_metrics.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Peak correlation matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(data_peak.corr(method='spearman'), annot=True, fmt=".2f", cmap="bwr", center=0)
    plt.title("Correlation matrix - Peak metrics", fontweight="bold", fontsize=16)
    plt.savefig("model_analysis/Final_analysis_Peak_corr_matrix.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return data, data_peak, spectrum_peak_map
    