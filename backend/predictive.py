# predictive.py
# train logistic regression and decision tree, compute all the metrics,
# and expose a predict function for the interactive tool on the page
# no streamlit here — just sklearn, numpy, pandas

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)
from .data_loader import SERVICE_VARS


# label encode the categorical columns so sklearn can use them
def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    le = LabelEncoder()
    df = df.copy()
    df['Class_enc']  = le.fit_transform(df['Class'])
    df['Travel_enc'] = le.fit_transform(df['Type of Travel'])
    df['Gender_enc'] = le.fit_transform(df['Gender'])

    feature_cols = SERVICE_VARS + [
        'Age', 'Flight Distance',
        'Class_enc', 'Travel_enc', 'Gender_enc',
    ]
    return df, feature_cols


# compute cohen's kappa from a confusion matrix — measures agreement beyond chance
def cohens_kappa(cm: np.ndarray) -> float:
    total = cm.sum()
    p_o   = np.diag(cm).sum() / total
    p_e   = sum(
        (cm[i, :].sum() / total) * (cm[:, i].sum() / total)
        for i in range(cm.shape[0])
    )
    return round((p_o - p_e) / (1 - p_e), 4)


# main training function — trains both models and returns everything we need for the page
def train_and_evaluate(df: pd.DataFrame,
                       test_size: float = 0.2,
                       random_state: int = 42) -> dict:
    df_enc, feature_cols = encode_features(df)

    X = df_enc[feature_cols]
    y = df_enc['satisfaction_binary']

    # 80/20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # train both models
    log_model  = LogisticRegression(max_iter=1000, random_state=random_state)
    tree_model = DecisionTreeClassifier(max_depth=10, random_state=random_state)
    log_model.fit(X_train,  y_train)
    tree_model.fit(X_train, y_train)

    # get predictions
    log_pred        = log_model.predict(X_test)
    log_pred_proba  = log_model.predict_proba(X_test)[:, 1]
    tree_pred       = tree_model.predict(X_test)
    tree_pred_proba = tree_model.predict_proba(X_test)[:, 1]

    # confusion matrices
    cm_log  = confusion_matrix(y_test, log_pred)
    cm_tree = confusion_matrix(y_test, tree_pred)

    tn_l, fp_l, fn_l, tp_l = cm_log.ravel()
    tn_t, fp_t, fn_t, tp_t = cm_tree.ravel()

    # sensitivity = recall, specificity = true negative rate
    sens_l = tp_l / (tp_l + fn_l)
    spec_l = tn_l / (tn_l + fp_l)
    sens_t = tp_t / (tp_t + fn_t)
    spec_t = tn_t / (tn_t + fp_t)

    # roc curve data — we use youden's j to find the optimal threshold
    fpr, tpr, thresholds = roc_curve(y_test, log_pred_proba)
    opt_idx = int(np.argmax(tpr - fpr))

    # feature importance from the decision tree
    feat_imp = pd.Series(
        tree_model.feature_importances_,
        index=feature_cols,
    ).sort_values(ascending=False)

    # logistic regression coefficients + odds ratios
    lr_coef_df = pd.DataFrame({
        'Feature':     feature_cols,
        'Coefficient': log_model.coef_[0].round(4),
        'Odds Ratio':  np.exp(log_model.coef_[0]).round(4),
    }).sort_values('Coefficient', ascending=False).reset_index(drop=True)

    # classification reports in both text and dict formats
    target_names = ['Dissatisfied', 'Satisfied']
    report_log_str  = classification_report(y_test, log_pred,  target_names=target_names)
    report_tree_str = classification_report(y_test, tree_pred, target_names=target_names)
    report_log_dict  = classification_report(y_test, log_pred,  target_names=target_names, output_dict=True)
    report_tree_dict = classification_report(y_test, tree_pred, target_names=target_names, output_dict=True)

    # pack everything into one big dict so pages can just grab what they need
    return {
        # models
        'log_model':           log_model,
        'tree_model':          tree_model,
        'feature_cols':        feature_cols,
        # split
        'X_train':             X_train,
        'X_test':              X_test,
        'y_train':             y_train,
        'y_test':              y_test,
        'n_train':             len(X_train),
        'n_test':              len(X_test),
        # raw predictions
        'log_pred':            log_pred,
        'log_pred_proba':      log_pred_proba,
        'tree_pred':           tree_pred,
        'tree_pred_proba':     tree_pred_proba,
        # accuracy
        'log_acc':             round(accuracy_score(y_test, log_pred),   4),
        'tree_acc':            round(accuracy_score(y_test, tree_pred),  4),
        # precision / recall / f1
        'log_precision':       round(precision_score(y_test, log_pred),  4),
        'log_recall':          round(recall_score(y_test, log_pred),     4),
        'log_f1':              round(f1_score(y_test, log_pred),         4),
        'tree_precision':      round(precision_score(y_test, tree_pred), 4),
        'tree_recall':         round(recall_score(y_test, tree_pred),    4),
        'tree_f1':             round(f1_score(y_test, tree_pred),        4),
        # auc
        'log_auc':             round(roc_auc_score(y_test, log_pred_proba), 4),
        # confusion matrices
        'cm_log':              cm_log,
        'cm_tree':             cm_tree,
        'tn_log':  tn_l, 'fp_log':  fp_l, 'fn_log':  fn_l, 'tp_log':  tp_l,
        'tn_tree': tn_t, 'fp_tree': fp_t, 'fn_tree': fn_t, 'tp_tree': tp_t,
        'sensitivity_log':     round(sens_l, 4),
        'specificity_log':     round(spec_l, 4),
        'sensitivity_tree':    round(sens_t, 4),
        'specificity_tree':    round(spec_t, 4),
        # kappa
        'kappa_log':           cohens_kappa(cm_log),
        'kappa_tree':          cohens_kappa(cm_tree),
        # balanced accuracy
        'balanced_acc_log':    round((sens_l + spec_l) / 2, 4),
        'balanced_acc_tree':   round((sens_t + spec_t) / 2, 4),
        # classification reports
        'report_log_str':      report_log_str,
        'report_log_dict':     report_log_dict,
        'report_tree_str':     report_tree_str,
        'report_tree_dict':    report_tree_dict,
        # roc curve
        'fpr':                 fpr,
        'tpr':                 tpr,
        'thresholds':          thresholds,
        'optimal_threshold_idx': opt_idx,
        'optimal_fpr':         round(float(fpr[opt_idx]), 4),
        'optimal_tpr':         round(float(tpr[opt_idx]), 4),
        'optimal_threshold':   round(float(thresholds[opt_idx]), 4),
        # feature importance
        'feature_importance':  feat_imp,
        # lr coefficients
        'lr_coef_df':          lr_coef_df,
    }


# predict satisfaction probability for a single passenger — used by the interactive tool
def predict_passenger(results: dict,
                      wifi: int, online_book: int, online_board: int,
                      onboard: int, inflight_svc: int, baggage: int,
                      checkin: int, cleanliness: int,
                      age: int, distance: int,
                      travel_class: str, travel_type: str,
                      gender: str) -> dict:
    # encode the categorical inputs the same way we did during training
    class_map  = {"Business": 0, "Eco": 1, "Eco Plus": 2}
    travel_map = {"Business travel": 0, "Personal Travel": 1}
    gender_map = {"Female": 0, "Male": 1}

    row = pd.DataFrame([[
        wifi, online_book, online_board, onboard,
        inflight_svc, baggage, checkin, cleanliness,
        age, distance,
        class_map[travel_class],
        travel_map[travel_type],
        gender_map[gender],
    ]], columns=results['feature_cols'])

    log_proba  = float(results['log_model'].predict_proba(row)[0][1])
    tree_proba = float(results['tree_model'].predict_proba(row)[0][1])
    composite  = np.mean([wifi, online_book, online_board, onboard,
                          inflight_svc, baggage, checkin, cleanliness])

    return {
        'log_proba':  round(log_proba,  4),
        'tree_proba': round(tree_proba, 4),
        'log_label':  'Satisfied' if log_proba  >= 0.5 else 'Neutral/Dissatisfied',
        'tree_label': 'Satisfied' if tree_proba >= 0.5 else 'Neutral/Dissatisfied',
        'composite':  round(float(composite), 3),
        'agreement':  (log_proba >= 0.5) == (tree_proba >= 0.5),
    }


# side-by-side comparison table of both models — handy for the metrics section
def metrics_comparison_df(results: dict) -> pd.DataFrame:
    return pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall (Sensitivity)',
                   'F1-Score', 'AUC', 'Specificity', "Cohen's Kappa",
                   'Balanced Accuracy'],
        'Logistic Regression': [
            f"{results['log_acc']*100:.2f}%",
            f"{results['log_precision']*100:.2f}%",
            f"{results['log_recall']*100:.2f}%",
            f"{results['log_f1']*100:.2f}%",
            f"{results['log_auc']:.4f}",
            f"{results['specificity_log']*100:.2f}%",
            f"{results['kappa_log']:.4f}",
            f"{results['balanced_acc_log']*100:.2f}%",
        ],
        'Decision Tree': [
            f"{results['tree_acc']*100:.2f}%",
            f"{results['tree_precision']*100:.2f}%",
            f"{results['tree_recall']*100:.2f}%",
            f"{results['tree_f1']*100:.2f}%",
            'N/A',
            f"{results['specificity_tree']*100:.2f}%",
            f"{results['kappa_tree']:.4f}",
            f"{results['balanced_acc_tree']*100:.2f}%",
        ],
    })


# quick test — run this directly to verify training and prediction work
if __name__ == "__main__":
    from .data_loader import load_data

    print("Loading data & training models ...")
    df      = load_data()
    results = train_and_evaluate(df)

    print(f"\n{'='*50}")
    print("LOGISTIC REGRESSION")
    print(f"{'='*50}")
    print(f"  Accuracy  : {results['log_acc']*100:.2f}%")
    print(f"  Precision : {results['log_precision']*100:.2f}%")
    print(f"  Recall    : {results['log_recall']*100:.2f}%")
    print(f"  F1-Score  : {results['log_f1']*100:.2f}%")
    print(f"  AUC       : {results['log_auc']:.4f}")
    print(f"  Kappa     : {results['kappa_log']:.4f}")
    print(f"\n{results['report_log_str']}")

    print(f"\n{'='*50}")
    print("DECISION TREE")
    print(f"{'='*50}")
    print(f"  Accuracy  : {results['tree_acc']*100:.2f}%")
    print(f"  Precision : {results['tree_precision']*100:.2f}%")
    print(f"  Recall    : {results['tree_recall']*100:.2f}%")
    print(f"  F1-Score  : {results['tree_f1']*100:.2f}%")
    print(f"  Kappa     : {results['kappa_tree']:.4f}")
    print(f"\n{results['report_tree_str']}")

    print(f"\n{'='*50}")
    print("FEATURE IMPORTANCE (Top 5)")
    print(f"{'='*50}")
    print(results['feature_importance'].head().to_string())

    print(f"\n{'='*50}")
    print("ROC OPTIMAL THRESHOLD")
    print(f"{'='*50}")
    print(f"  FPR = {results['optimal_fpr']}")
    print(f"  TPR = {results['optimal_tpr']}")
    print(f"  Threshold = {results['optimal_threshold']}")

    print(f"\n{'='*50}")
    print("SINGLE PASSENGER PREDICTION")
    print(f"{'='*50}")
    pred = predict_passenger(
        results,
        wifi=5, online_book=5, online_board=5, onboard=5,
        inflight_svc=5, baggage=5, checkin=5, cleanliness=5,
        age=35, distance=1500,
        travel_class='Business', travel_type='Business travel', gender='Female'
    )
    print(f"  LR  prediction : {pred['log_label']}  (P={pred['log_proba']*100:.1f}%)")
    print(f"  DT  prediction : {pred['tree_label']} (P={pred['tree_proba']*100:.1f}%)")
    print(f"  Composite score: {pred['composite']}")
    print(f"  Models agree   : {pred['agreement']}")
