"""
Quick sanity check — runs all backend modules without Streamlit.
Usage: python test_backend.py
"""
import sys, io, warnings
# Fix Windows console encoding so Unicode chars print correctly
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

from backend.data_loader   import load_data
from backend.descriptive   import dataset_snapshot, mean_service_ratings_by_group, composite_service_stats, delay_stats
from backend.inferential   import pearson_per_variable, pearson_composite, ttest_per_variable, anova_composite, anova_per_variable, chi_square_tests, statistical_summary
from backend.predictive    import train_and_evaluate, predict_passenger, metrics_comparison_df

SEP = "=" * 60

# ── Data ──────────────────────────────────────────────────────
print(SEP)
print("BACKEND TEST — Airline Passenger Satisfaction")
print(SEP)

print("\n[1] Loading & engineering features …")
df = load_data()
print(f"    Shape   : {df.shape}")

snap = dataset_snapshot(df)
print(f"    Satisfied   : {snap['n_satisfied']:,}  ({snap['pct_satisfied']}%)")
print(f"    Dissatisfied: {snap['n_dissatisfied']:,}  ({snap['pct_dissatisfied']}%)")
print(f"    Loyal       : {snap['n_loyal']:,}  ({snap['pct_loyal']}%)")

# ── Descriptive ───────────────────────────────────────────────
print(f"\n[2] Descriptive — Mean service ratings by group")
print(mean_service_ratings_by_group(df).T.to_string())

print(f"\n    Composite service stats:")
print(composite_service_stats(df).to_string(index=False))

print(f"\n    Delay stats:")
print(delay_stats(df).to_string(index=False))

# ── Inferential ───────────────────────────────────────────────
print(f"\n[3] Inferential — Pearson r (per variable)")
print(pearson_per_variable(df).to_string(index=False))

comp = pearson_composite(df)
print(f"\n    Composite r = {comp['r']}  (p = {comp['p_value_str']})")

print(f"\n    T-Test results:")
print(ttest_per_variable(df).to_string(index=False))

anov = anova_composite(df)
print(f"\n    ANOVA  F = {anov['f_stat']}   p = {anov['p_value_str']}   → {anov['decision']}")

print(f"\n    ANOVA per variable:")
print(anova_per_variable(df).to_string(index=False))

print(f"\n    Chi-Square tests:")
print(chi_square_tests(df).to_string(index=False))

print(f"\n    Full statistical summary:")
print(statistical_summary(df).to_string(index=False))

# ── Predictive ────────────────────────────────────────────────
print(f"\n[4] Predictive — Training Logistic Regression & Decision Tree …")
results = train_and_evaluate(df)
print(f"    Train size : {results['n_train']:,}")
print(f"    Test  size : {results['n_test']:,}")

print(f"\n    Logistic Regression:")
print(f"      Accuracy    : {results['log_acc']*100:.2f}%")
print(f"      Precision   : {results['log_precision']*100:.2f}%")
print(f"      Recall      : {results['log_recall']*100:.2f}%")
print(f"      F1-Score    : {results['log_f1']*100:.2f}%")
print(f"      AUC         : {results['log_auc']:.4f}")
print(f"      Sensitivity : {results['sensitivity_log']*100:.2f}%")
print(f"      Specificity : {results['specificity_log']*100:.2f}%")
print(f"      Kappa       : {results['kappa_log']:.4f}")
print(f"\n{results['report_log_str']}")

print(f"    Decision Tree:")
print(f"      Accuracy    : {results['tree_acc']*100:.2f}%")
print(f"      Precision   : {results['tree_precision']*100:.2f}%")
print(f"      Recall      : {results['tree_recall']*100:.2f}%")
print(f"      F1-Score    : {results['tree_f1']*100:.2f}%")
print(f"      Sensitivity : {results['sensitivity_tree']*100:.2f}%")
print(f"      Specificity : {results['specificity_tree']*100:.2f}%")
print(f"      Kappa       : {results['kappa_tree']:.4f}")
print(f"\n{results['report_tree_str']}")

print(f"    Feature Importance (Top 5):")
print(results['feature_importance'].head().to_string())

print(f"\n    ROC Optimal Threshold:")
print(f"      FPR       = {results['optimal_fpr']}")
print(f"      TPR       = {results['optimal_tpr']}")
print(f"      Threshold = {results['optimal_threshold']}")

print(f"\n    LR Coefficients (Top 5):")
print(results['lr_coef_df'].head().to_string(index=False))

print(f"\n    Metrics comparison table:")
print(metrics_comparison_df(results).to_string(index=False))

print(f"\n    Single passenger prediction (all 5-star ratings, Business):")
pred = predict_passenger(
    results,
    wifi=5, online_book=5, online_board=5, onboard=5,
    inflight_svc=5, baggage=5, checkin=5, cleanliness=5,
    age=35, distance=1500,
    travel_class='Business', travel_type='Business travel', gender='Female'
)
print(f"      LR  : {pred['log_label']}  (P={pred['log_proba']*100:.1f}%)")
print(f"      DT  : {pred['tree_label']} (P={pred['tree_proba']*100:.1f}%)")
print(f"      Composite score = {pred['composite']}")
print(f"      Models agree    = {pred['agreement']}")

print(f"\n{SEP}")
print("ALL BACKEND TESTS PASSED ✅")
print(SEP)
