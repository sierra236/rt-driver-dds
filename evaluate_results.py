import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    ConfusionMatrixDisplay
)


def load_test_results(filepath):
    expected = []
    actual = []
    rows = []

    with open(filepath, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            expected.append(row['expected_output'].strip())
            actual.append(row['actual_output'].strip())
            rows.append(row)

    return expected, actual, rows


def calculate_metrics(expected, actual):
    labels = sorted(set(expected + actual))
    accuracy = accuracy_score(expected, actual)
    report = classification_report(expected, actual, labels=labels, zero_division=0)

    print("\nclassification report:")
    print(report)
    print(f"overall accuracy: {accuracy:.2%}\n")

    return accuracy


def generate_confusion_matrix(expected, actual, output_path):
    labels = sorted(set(expected + actual))
    cm = confusion_matrix(expected, actual, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 6))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap='Blues', values_format='d')

    ax.set_title('confusion matrix - drowsiness detection', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('predicted label', fontsize=12)
    ax.set_ylabel('true label', fontsize=12)

    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nconfusion matrix saved to: {output_path}")


def print_test_summary(rows):
    print("\ntest results summary:")
    print(f"{'id':<5} {'scenario':<30} {'expected':<20} {'actual':<20} {'result':<8}")
    print("-" * 70)

    success_count = 0
    total = len(rows)

    for row in rows:
        test_id = row['test_id'].strip()
        scenario = row['scenario'].strip()
        expected = row['expected_output'].strip()
        actual = row['actual_output'].strip()
        result = row['result'].strip()

        if result.lower() == 'success':
            success_count += 1

        print(f"{test_id:<5} {scenario:<30} {expected:<20} {actual:<20} {result:<8}")

    print("-" * 70)
    print(f"total: {total} | success: {success_count} | fail: {total - success_count}")
    if total > 0:
        print(f"success rate: {success_count/total:.2%}")


def main():
    results_file = os.path.join('results', 'test_results.csv')
    output_image = os.path.join('results', 'confusion_matrix.png')

    if not os.path.exists(results_file):
        print(f"results file not found: {results_file}")
        print("please create the file with your test results first.")
        return

    os.makedirs('results', exist_ok=True)

    print("loading test results...")
    expected, actual, rows = load_test_results(results_file)

    if not expected:
        print("no test results found in the file.")
        return

    print_test_summary(rows)
    calculate_metrics(expected, actual)
    generate_confusion_matrix(expected, actual, output_image)

    print("\nevaluation complete!")


if __name__ == "__main__":
    main()
