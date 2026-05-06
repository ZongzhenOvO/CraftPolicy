#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : test_traj_evaluator.py
@Date    : 2025/02/23
'''
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
import matplotlib.patches as mpatches
import pandas as pd


mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix',
    'lines.linewidth': 2,
    'axes.labelsize': 22,
    'legend.fontsize': 18,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
})
COLORS = {
    'dark_blue': '#2878B5',
    'light_blue': '#9AC9DB',
    'dark_red': '#C82423',
    'light_red': '#F8AC8C',
    'sky_blue': '#82B0D2',
    'sky_red': '#FA7F6F',
}


def main():
    # Read the dataset from a CSV file
    df = pd.read_csv('rift/cbv/planning/forward_simulation/traj_eval/test/data/rollout_data.csv')

    # Define a function to calculate the average of the first 'window_size' elements
    def calculate_average(arr, window_size=10):
        if len(arr) >= window_size:
            return np.mean(arr[0:window_size])  # Compute the average of the first 'window_size' elements
        else:
            return np.mean(arr)  # If there are fewer elements than 'window_size', compute the average of all elements

    # Convert the string representation of lists in 'rollout_speed' and 'rollout_acc' columns to actual lists,
    # then calculate the average of the first 10 elements for each row
    df['rollout_speed_avg'] = df['rollout_speed'].apply(eval).apply(calculate_average)
    df['rollout_acc_avg'] = df['rollout_acc'].apply(eval).apply(calculate_average)

    # Shift the 'speed' and 'acc' columns by 1 to create 'speed_shifted' and 'acc_shifted' for proper alignment
    df['speed_shifted'] = df['speed'].shift(-1)  # Shift speed by 1 to align with the shifted time axis
    df['acc_shifted'] = df['acc'].shift(-1)  # Shift acceleration by 1 to align with the shifted time axis

    # Set up the plot size
    plt.figure(figsize=(12, 10))  # Increase the figure size for better readability

    # Plot the rollout speed and speed_shifted in the first subplot (top part of the figure)
    plt.subplot(3, 1, 1)  # 3 rows, 1 column, choose the first subplot
    plt.plot(df.index, df['rollout_speed_avg'], label='Traj. Reference Speed', color=COLORS['dark_blue'], linestyle='--')
    plt.plot(df.index, df['speed_shifted'], label='Actural Speed', color=COLORS['light_blue'], linestyle='-')
    plt.xlabel('Time $(ms)$')
    plt.ylabel('Speed $(\mathit{m/s})$')
    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.7)  # Add grid lines for better readability

    # Plot the throttle and acceleration (shifted) in the second subplot (bottom part of the figure)
    plt.subplot(3, 1, 2)  # 3 rows, 1 column, choose the second subplot
    ax1 = plt.gca()  # Get the current axes for the first plot

    # Plot acceleration (shifted) on the left y-axis
    line1, = ax1.plot(df.index, df['acc_shifted'], label='Acceleration', color=COLORS['light_red'], linestyle='-')
    ax1.set_xlabel('Time $(ms)$')
    ax1.set_ylabel('Acceleration $(\mathit{m/s^2})$', labelpad=2)
    # ax1.tick_params(axis='y', labelcolor=COLORS['light_red'])  # Set the y-axis label color for acceleration
    ax1.grid(True, linestyle='--', alpha=0.7)  # Add grid lines for better readability

    # Create a second y-axis for plotting throttle on the right
    ax2 = ax1.twinx()  # Create a twin y-axis for throttle
    line2, = ax2.plot(df.index, df['throttle'], label='Throttle', color=COLORS['dark_red'], linestyle='-')
    ax2.set_ylabel('Throttle')
    # ax2.tick_params(axis='y', labelcolor=COLORS['dark_red'])  # Set the y-axis label color for throttle

    # Add vertical lines and fill for throttle = 0 intervals
    zero_throttle_times = df.index[df['throttle'] <= 0.01].tolist()  # Find all time points where Throttle is 0
    
    # Find the intervals where Throttle is zero
    zero_intervals = []
    start = zero_throttle_times[0] if zero_throttle_times else None  # Start of the first interval
    for i in range(1, len(zero_throttle_times)):
        if zero_throttle_times[i] != zero_throttle_times[i-1] + 1:  # Interval ends when the times are not consecutive
            end = zero_throttle_times[i-1]
            if start is not None and end is not None:  # Check if both start and end are valid
                zero_intervals.append((start, end))
            start = zero_throttle_times[i]
    if start is not None and zero_throttle_times:
        zero_intervals.append((start, zero_throttle_times[-1]))  # Add the last interval if it's valid

    # Get the y-limits from both axes to cover the full range
    y1_min, y1_max = ax1.get_ylim()  # Left axis limits (throttle)
    y2_min, y2_max = ax2.get_ylim()  # Right axis limits (acceleration)
    
    # Calculate the overall y-range covering both axes
    y_min = min(y1_min, y2_min)
    y_max = max(y1_max, y2_max)

    # Combine the legends of both lines
    lines = [line1, line2]  # Combine the line handles for the legend
    labels = [line1.get_label(), line2.get_label()]  # Get the labels for the legend

    brake_time_patch = mpatches.Patch(color='gray', alpha=0.3, label='Braking Interval')

    # Add the Patch to the legend
    lines.append(brake_time_patch)
    labels.append('Braking Interval')

    # Draw vertical lines and shaded areas for each interval where Throttle is 0
    for start, end in zero_intervals:
        if start is not None and end is not None:  # Ensure that start and end are valid numbers
            # Draw dashed lines at the start and end of the interval
            ax1.axvline(x=start, color='gray', linestyle=':', linewidth=1.5)
            ax1.axvline(x=end, color='gray', linestyle=':', linewidth=1.5)
            
            # Fill the area between the lines with a transparent gray color
            ax1.fill_between(df.index, y_min, y_max, where=(df.index >= start) & (df.index <= end), 
                             color='gray', alpha=0.3, label='Braking Interval' if start == zero_intervals[0][0] else "")
    ax2.legend(lines, labels, loc='center', bbox_to_anchor=(0.4, 0.3))  # Show the combined legend on the second axis
    
    plt.subplot(3, 1, 3)  # 3 rows, 1 column, choose the second subplot
    ax3 = plt.gca()  # Get the current axes for the first plot
    first_acc = df['acc'].iloc[12]
    first_rollout_acc = df['rollout_acc'].apply(eval)[12]
    ax3.plot(first_rollout_acc, label='Traj. Acceleration over Virtural Time', color=COLORS['sky_blue'], linestyle='-')
    ax3.axhline(y=first_acc, color=COLORS['sky_red'], label=f'Actural Acceleration', linestyle='--', linewidth=2)
    ax3.set_xlabel('Virtual Time in Trajectory $(ms)$')
    ax3.set_ylabel('Acceleration $(\mathit{m/s^2})$', labelpad=2)
    ax3.grid(True, linestyle='--', alpha=0.7)  # Add grid lines for better readability
    ax3.legend(loc='center', bbox_to_anchor=(0.7, 0.4))

    # Adjust layout to avoid overlap between subplots
    plt.tight_layout()

    # Save the figure to a PNG file
    plt.savefig('rift/cbv/planning/forward_simulation/traj_eval/test/images/rollout_control.png', dpi=600)
    print('[INFO] Rollout virtual actions saved to rollout_control.png')
    # Close the plot to release resources
    plt.close()

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass


