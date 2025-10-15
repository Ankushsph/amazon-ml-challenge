import pandas as pd
import numpy as np

# Training target
train = pd.read_csv('D:/student_resource/student_resource/dataset/train.csv')
train_mean, train_median, train_std = train['price'].mean(), train['price'].median(), train['price'].std()

print("TRAINING TARGET:")
print(f"Mean: {train_mean:.2f}")
print(f"Median: {train_median:.2f}")
print(f"Std: {train_std:.2f}")
print()

# Files to analyze
files = [
    'test_out_FIXED.csv',
    'test_out_FINAL_SAFE.csv', 
    'test_out_ensemble_final.csv',
    'test_out_fast_optimized.csv',
    'test_out_HGB.csv',
    'test_out_GBR.csv',
    'test_out_RF.csv'
]

print("ANALYSIS OF ALL FILES:")
print("="*80)

best_file = None
best_error = float('inf')

for f in files:
    try:
        df = pd.read_csv(f'D:/student_resource/student_resource/dataset/{f}')
        
        mean_diff = abs(df['price'].mean() - train_mean)
        median_diff = abs(df['price'].median() - train_median)
        std_diff = abs(df['price'].std() - train_std)
        total_error = mean_diff + median_diff + std_diff
        
        print(f"{f:30} | Mean: {df['price'].mean():6.2f} | Median: {df['price'].median():6.2f} | Std: {df['price'].std():6.2f} | Error: {total_error:.2f}")
        
        if total_error < best_error:
            best_error = total_error
            best_file = f
            
    except Exception as e:
        print(f"{f:30} | ERROR: {str(e)}")

print()
print("="*80)
print(f"BEST FILE: {best_file}")
print(f"BEST ERROR: {best_error:.2f}")
print("="*80)
