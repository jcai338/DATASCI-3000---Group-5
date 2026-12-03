#!/usr/bin/env python3
"""predict_on_pi.py

Runs inference on a Raspberry Pi using the trained XGBoost model configuration
saved in Stage 2. Uses only the Python standard library.
"""
import argparse
import csv
import json
import time

def load_xgboost_from_json(model_path):
    with open(model_path, 'r') as f:
        # XGBoost save_model() exports a JSON list of tree dictionaries
        return json.load(f)

def evaluate_tree(node, row):
    # Leaf node
    if 'leaf' in node:
        return node['leaf']

    # Internal split node
    split_feature = node['split']
    split_val = node['split_condition']

    # Get feature value from input row, default to 0.0 if missing
    val = float(row.get(split_feature, 0.0))

    # Route to left or right child
    if val < split_val:
        left_id = node['yes']
        for child in node['children']:
            if child['nodeid'] == left_id:
                return evaluate_tree(child, row)
    else:
        right_id = node['no']
        for child in node['children']:
            if child['nodeid'] == right_id:
                return evaluate_tree(child, row)
    return 0.0

def predict_critical_temp(trees, row, base_score=0.5):
    # XGBoost regression prediction is: base_score + sum(tree_predictions)
    prediction = base_score
    for tree in trees:
        prediction += evaluate_tree(tree, row)
    return prediction

def board_name():
    try:
        with open("/proc/device-tree/model") as f:
            return f.read().strip("\x00\n")
    except OSError:
        return "not a Raspberry Pi"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/xgb_model.json")
    ap.add_argument("--config", default="checkpoints/superconduct_xgboost_config.json")
    ap.add_argument("--data", default="superconduct.csv")
    ap.add_argument("--show", type=int, default=25, help="Number of predictions to display")
    ap.add_argument("--delay", type=float, default=0.1, help="Seconds of delay between output")
    args = ap.parse_args()

    # Load model and config metadata
    trees = load_xgboost_from_json(args.model)
    with open(args.config, 'r') as f:
        metadata = json.load(f)

    with open(args.data, newline="") as f:
        readings = list(csv.DictReader(f))

    print(f"Device: {board_name()}")
    print(f"Model: {metadata['model_name']} with {len(metadata['features'])} physical features\n")
    print(f"{'#':>5}  {'Predicted Temp (K)':>20}  {'Actual Temp (K)':>15}  {'Error (K)':>10}")

    compute_s = 0.0
    total_squared_error = 0.0

    for i, row in enumerate(readings):
        t0 = time.perf_counter()
        pred_temp = predict_critical_temp(trees, row, base_score=0.5)
        compute_s += time.perf_counter() - t0

        actual_temp = float(row["critical_temp"])
        error = actual_temp - pred_temp
        total_squared_error += error ** 2

        if i < args.show:
            print(f"{i:>5}  {pred_temp:>20.4f}  {actual_temp:>15.4f}  {error:>10.4f}")
            time.sleep(args.delay)

    n = len(readings)
    rmse = (total_squared_error / n) ** 0.5
    print(f"\nProcessed {n} superconductors.")
    print(f"Overall Dataset RMSE: {rmse:.4f} K")
    print(f"Average compute time per prediction: {1e6 * compute_s / n:.1f} microseconds")

if __name__ == '__main__':
    main()
