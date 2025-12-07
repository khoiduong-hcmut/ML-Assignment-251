import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, roc_auc_score, RocCurveDisplay, PrecisionRecallDisplay, precision_recall_curve
from sklearn.model_selection import cross_val_predict
from statsmodels.stats.contingency_tables import mcnemar
from matplotlib.backends.backend_pdf import PdfPages
from .config import REPORTS_DIR

def evaluate_models(trained_models, X_train, y_train, X_test, y_test):
    print("--- Evaluating Models ---")
    summary_table = []
    report_path = os.path.join(REPORTS_DIR, 'model_comparison.pdf')
    
    with PdfPages(report_path) as pdf:
        # Plot Containers
        fig_curves, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(15, 6))
        
        final_best_models = {}
        model_preds_test = {}

        for name, model in trained_models.items():
            # 1. Optimal Threshold
            y_train_prob = cross_val_predict(model, X_train, y_train, cv=3, method='predict_proba')[:, 1]
            precisions, recalls, thresholds = precision_recall_curve(y_train, y_train_prob)
            f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
            best_thresh = thresholds[np.argmax(f1_scores)]
            
            if best_thresh > 0.95 or best_thresh < 0.05: best_thresh = 0.5
            
            # 2. Predict Test
            y_test_prob = model.predict_proba(X_test)[:, 1]
            y_test_pred = (y_test_prob >= best_thresh).astype(int)
            model_preds_test[name] = y_test_pred # Save for McNemar
            
            # 3. Metrics
            report = classification_report(y_test, y_test_pred, output_dict=True)
            auc_val = roc_auc_score(y_test, y_test_prob)
            
            summary_table.append({
                'Model': name, 'Threshold': best_thresh, 'Accuracy': report['accuracy'],
                'Precision': report['1']['precision'], 'Recall': report['1']['recall'],
                'F1-Score': report['1']['f1-score'], 'AUC-ROC': auc_val
            })
            
            # 4. Plot Curves
            RocCurveDisplay.from_predictions(y_test, y_test_prob, ax=ax_roc, name=f"{name} (AUC={auc_val:.2f})")
            PrecisionRecallDisplay.from_predictions(y_test, y_test_prob, ax=ax_pr, name=name)

        ax_roc.set_title("ROC Curves"); ax_roc.plot([0, 1], [0, 1], 'k--'); ax_roc.grid(True)
        ax_pr.set_title("Precision-Recall Curves"); ax_pr.grid(True)
        plt.tight_layout()
        pdf.savefig(fig_curves)
        plt.close()

        # --- STATS: McNemar ---
        run_mcnemar_test(model_preds_test, y_test, pdf)
        
        # --- FEATURE IMPORTANCE (Best Model) ---
        results_df = pd.DataFrame(summary_table).set_index('Model').sort_values('F1-Score', ascending=False)
        best_model_name = results_df.index[0]
        plot_feature_importance(trained_models[best_model_name], best_model_name, pdf)

    # Save CSV Summary
    results_df.to_csv(os.path.join(REPORTS_DIR, 'summary_metrics.csv'))
    print(f"Reports saved to {REPORTS_DIR}")
    return results_df

def run_mcnemar_test(model_preds, y_true, pdf_obj):
    models_list = list(model_preds.keys())
    p_vals = pd.DataFrame(index=models_list, columns=models_list, dtype=float)
    
    for i in range(len(models_list)):
        for j in range(len(models_list)):
            if i != j:
                name_a, name_b = models_list[i], models_list[j]
                correct_a, correct_b = (model_preds[name_a] == y_true), (model_preds[name_b] == y_true)
                n10 = np.sum(correct_a & ~correct_b)
                n01 = np.sum(~correct_a & correct_b)
                # McNemar formula approx (n10-n01)^2 / (n10+n01)
                # Using statsmodels is better but here is quick logic, or import inside
                table = [[np.sum(correct_a & correct_b), n10], [n01, np.sum(~correct_a & ~correct_b)]]
                p_vals.iloc[i, j] = mcnemar(table, exact=False).pvalue

    plt.figure(figsize=(8, 6))
    sns.heatmap(p_vals, annot=True, fmt=".4f", cmap="RdYlGn_r", vmin=0, vmax=0.05)
    plt.title("McNemar's Test P-values")
    pdf_obj.savefig()
    plt.close()

def plot_feature_importance(model_pipeline, model_name, pdf_obj):
    classifier = model_pipeline.named_steps['classifier']
    preprocessor = model_pipeline.named_steps['preprocessor']
    
    numeric_features = ['startYear', 'runtimeMinutes']
    try:
        ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
        feature_names = numeric_features + list(ohe.get_feature_names_out(['primary_genre']))
    except:
        feature_names = numeric_features + [f"cat_{i}" for i in range(100)]
    
    feature_names.extend(['casts_impact', 'directors_impact'])
    feature_names = np.array(feature_names)

    importances = None
    if hasattr(classifier, 'feature_importances_'):
        importances = classifier.feature_importances_
    elif hasattr(classifier, 'coef_'):
        importances = classifier.coef_.flatten()
    elif hasattr(classifier, 'calibrated_classifiers_'):
         all_coefs = [clf.estimator.coef_ for clf in classifier.calibrated_classifiers_ if hasattr(clf.estimator, 'coef_')]
         if all_coefs: importances = np.mean(all_coefs, axis=0).flatten()

    if importances is not None:
        min_len = min(len(feature_names), len(importances))
        df_imp = pd.DataFrame({'feature': feature_names[:min_len], 'importance': importances[:min_len]})
        df_imp['abs_imp'] = df_imp['importance'].abs()
        df_imp = df_imp.sort_values('abs_imp', ascending=False).head(20)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='importance', y='feature', data=df_imp, palette='viridis')
        plt.title(f'Feature Importance: {model_name}')
        plt.tight_layout()
        pdf_obj.savefig()
        plt.close()