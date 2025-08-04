#!/usr/bin/env python3
"""
CSAT Score Over Time Chart Generator
Creates a visualization of CSAT scores over the month from the Case Study Dataset
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import numpy as np

def load_and_analyze_csat():
    """Load data and analyze CSAT scores over time"""
    print("Loading dataset...")
    
    try:
        # Load the dataset
        df = pd.read_csv("Case Study Dataset.csv", low_memory=False)
        print(f"Loaded {len(df)} rows")
        
        # Convert date column
        df['created_at'] = pd.to_datetime(df['created_at'])
        
        # Check CSAT data
        print(f"\nCSAT column info:")
        print(f"Total rows: {len(df)}")
        print(f"Non-null CSAT values: {df['csat'].notna().sum()}")
        print(f"Unique CSAT values: {df['csat'].dropna().unique()}")
        
        # Filter to rows with CSAT scores
        csat_df = df[df['csat'].notna()].copy()
        
        if len(csat_df) == 0:
            print("No CSAT data found!")
            return None
            
        print(f"Found {len(csat_df)} rows with CSAT data")
        
        # Convert CSAT to numeric if it's not already
        csat_df['csat_numeric'] = pd.to_numeric(csat_df['csat'], errors='coerce')
        csat_df = csat_df[csat_df['csat_numeric'].notna()]
        
        print(f"CSAT score range: {csat_df['csat_numeric'].min()} to {csat_df['csat_numeric'].max()}")
        
        return csat_df
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def create_csat_chart(csat_df):
    """Create CSAT score chart over time"""
    
    # Group by date and calculate daily metrics
    daily_csat = csat_df.groupby(csat_df['created_at'].dt.date).agg({
        'csat_numeric': ['mean', 'count', 'std']
    }).round(2)
    
    daily_csat.columns = ['avg_csat', 'count', 'std_csat']
    daily_csat = daily_csat.reset_index()
    daily_csat['created_at'] = pd.to_datetime(daily_csat['created_at'])
    
    # Create the chart
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Chart 1: Average CSAT over time
    ax1.plot(daily_csat['created_at'], daily_csat['avg_csat'], 
             marker='o', linewidth=2, markersize=4, color='#2E86AB')
    ax1.fill_between(daily_csat['created_at'], daily_csat['avg_csat'], 
                     alpha=0.3, color='#2E86AB')
    
    ax1.set_title('Average CSAT Score Over Time', fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('Average CSAT Score', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Add trend line
    if len(daily_csat) > 1:
        z = np.polyfit(range(len(daily_csat)), daily_csat['avg_csat'], 1)
        p = np.poly1d(z)
        ax1.plot(daily_csat['created_at'], p(range(len(daily_csat))), 
                "--", alpha=0.8, color='red', label=f'Trend (slope: {z[0]:.3f})')
        ax1.legend()
    
    # Chart 2: CSAT response volume
    ax2.bar(daily_csat['created_at'], daily_csat['count'], 
            alpha=0.7, color='#A23B72', width=0.8)
    ax2.set_title('Daily CSAT Response Volume', fontsize=16, fontweight='bold', pad=20)
    ax2.set_ylabel('Number of CSAT Responses', fontsize=12)
    ax2.set_xlabel('Date', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # Format x-axis dates
    for ax in [ax1, ax2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(daily_csat)//10)))
    
    plt.tight_layout()
    
    # Save the chart
    output_file = 'csat_scores_over_time.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nChart saved as: {output_file}")
    
    # Display summary statistics
    print(f"\n📊 CSAT Summary Statistics:")
    print(f"   Overall average CSAT: {csat_df['csat_numeric'].mean():.2f}")
    print(f"   CSAT range: {csat_df['csat_numeric'].min():.1f} - {csat_df['csat_numeric'].max():.1f}")
    print(f"   Standard deviation: {csat_df['csat_numeric'].std():.2f}")
    print(f"   Total responses: {len(csat_df):,}")
    print(f"   Date range: {daily_csat['created_at'].min().strftime('%Y-%m-%d')} to {daily_csat['created_at'].max().strftime('%Y-%m-%d')}")
    
    return daily_csat

def main():
    """Main function"""
    print("🎯 CSAT Score Analysis")
    print("=" * 50)
    
    # Load and analyze data
    csat_df = load_and_analyze_csat()
    
    if csat_df is not None:
        # Create the chart
        daily_stats = create_csat_chart(csat_df)
        print("\n✅ Analysis complete!")
        
        # Show the chart
        plt.show()
    else:
        print("❌ Could not analyze CSAT data")

if __name__ == "__main__":
    main() 