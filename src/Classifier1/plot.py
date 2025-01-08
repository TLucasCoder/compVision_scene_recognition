import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Assuming your CSV file is named "data.csv"
data = pd.read_csv("src/classifier1/configPerformances.csv")

# Create figure and subplots (3x2 grid)
fig, axs = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Accuracy vs K-value by Filter Type', fontsize=16)

# Get unique filters and metrics
filters = data['Filter'].unique()
metrics = data['Metric'].unique()

# Colors for different metrics
colors = {'minkowski': 'blue', 'cosine': 'red', 'manhattan': 'green', "chebyshev": 'purple', "hamming": 'orange'}


# Flatten axs for easier iteration
axs_flat = axs.flatten()

# Create plots for each filter
for idx, filter_type in enumerate(filters):
    # Get data for this filter
    filter_data = data[data['Filter'] == filter_type]
    
    # Plot each metric
    for metric in metrics:
        metric_data = filter_data[filter_data['Metric'] == metric]
        if not metric_data.empty:
            # Sort by K values to get correct line plot
            metric_data = metric_data.sort_values('K')
            axs_flat[idx].plot(metric_data['K'], 
                             metric_data['Accuracy'], 
                             'o-',  # Line with dots
                             label=metric,
                             color=colors.get(metric, 'gray'))
    
    # Customize subplot
    axs_flat[idx].set_title(f'{filter_type} Filter')
    axs_flat[idx].set_xlabel('K Value')
    axs_flat[idx].set_ylabel('Accuracy')
    axs_flat[idx].grid(True, linestyle='--', alpha=0.7)
    axs_flat[idx].legend()

    # Set y-axis limits slightly above and below the data range for better visualization
    y_min = filter_data['Accuracy'].min()
    y_max = filter_data['Accuracy'].max()
    padding = (y_max - y_min) * 0.1  # 10% padding
    axs_flat[idx].set_ylim(y_min - padding, y_max + padding)

# Remove any empty subplots if we have fewer than 6 filters
for idx in range(len(filters), 6):
    fig.delaxes(axs_flat[idx])

# Adjust layout to prevent overlapping
plt.tight_layout()
plt.show()

# Save the plot if needed
# plt.savefig('accuracy_plots.png', dpi=300, bbox_inches='tight')