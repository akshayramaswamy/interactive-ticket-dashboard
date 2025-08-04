import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np

def load_and_process_data(csv_path):
    """Load CSV data and process for ticket deflection analysis"""
    df = pd.read_csv(csv_path)
    
    # Convert created_at to datetime
    df['created_at'] = pd.to_datetime(df['created_at'])
    
    # Create deflection status column
    # Deflected = ticket was not escalated OR escalated but not marked as undeflected
    # Undeflected = escalated AND marked as undeflected (TRUE)
    df['is_deflected'] = ~((df['escalated'] == 'Yes') & (df['undeflected'] == True))
    
    return df

def calculate_deflection_rate_by_day(df):
    """Calculate daily deflection rates"""
    daily_stats = df.groupby(df['created_at'].dt.date).agg({
        'is_deflected': ['count', 'sum'],
        'escalated': lambda x: (x == 'Yes').sum(),
        'undeflected': lambda x: (x == True).sum()
    }).round(4)
    
    daily_stats.columns = ['total_tickets', 'deflected_tickets', 'escalated_tickets', 'undeflected_tickets']
    daily_stats['deflection_rate'] = (daily_stats['deflected_tickets'] / daily_stats['total_tickets'] * 100).round(2)
    daily_stats['escalation_rate'] = (daily_stats['escalated_tickets'] / daily_stats['total_tickets'] * 100).round(2)
    
    return daily_stats

def create_deflection_charts(df, daily_stats):
    """Create comprehensive ticket deflection charts"""
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Ticket Deflection Analysis Dashboard', fontsize=16, fontweight='bold')
    
    # Chart 1: Daily Deflection Rate Over Time
    ax1 = axes[0, 0]
    dates = daily_stats.index
    ax1.plot(dates, daily_stats['deflection_rate'], marker='o', linewidth=2, markersize=6)
    ax1.set_title('Daily Deflection Rate Over Time')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Deflection Rate (%)')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Add trend line
    x_numeric = np.arange(len(dates))
    z = np.polyfit(x_numeric, daily_stats['deflection_rate'], 1)
    p = np.poly1d(z)
    ax1.plot(dates, p(x_numeric), "--", alpha=0.8, color='red', label=f'Trend (slope: {z[0]:.2f})')
    ax1.legend()
    
    # Chart 2: Daily Ticket Volume and Deflection
    ax2 = axes[0, 1]
    ax2_twin = ax2.twinx()
    
    bars = ax2.bar(dates, daily_stats['total_tickets'], alpha=0.6, label='Total Tickets', color='skyblue')
    line = ax2_twin.plot(dates, daily_stats['deflection_rate'], color='red', marker='o', 
                        linewidth=2, label='Deflection Rate (%)')
    
    ax2.set_title('Daily Ticket Volume vs Deflection Rate')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Number of Tickets', color='blue')
    ax2_twin.set_ylabel('Deflection Rate (%)', color='red')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Combine legends
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    # Chart 3: Escalation vs Deflection Breakdown
    ax3 = axes[1, 0]
    
    categories = ['Deflected', 'Escalated & Undeflected']
    values = [
        daily_stats['deflected_tickets'].sum(),
        daily_stats['undeflected_tickets'].sum()
    ]
    colors = ['green', 'orange']
    
    wedges, texts, autotexts = ax3.pie(values, labels=categories, autopct='%1.1f%%', 
                                       colors=colors, startangle=90)
    ax3.set_title('Overall Ticket Deflection Breakdown')
    
    # Chart 4: Weekly Deflection Rate Trend
    ax4 = axes[1, 1]
    
    # Group by week
    df['week'] = df['created_at'].dt.to_period('W')
    weekly_stats = df.groupby('week').agg({
        'is_deflected': ['count', 'sum']
    })
    weekly_stats.columns = ['total_tickets', 'deflected_tickets']
    weekly_stats['deflection_rate'] = (weekly_stats['deflected_tickets'] / weekly_stats['total_tickets'] * 100).round(2)
    
    if len(weekly_stats) > 1:
        ax4.bar(range(len(weekly_stats)), weekly_stats['deflection_rate'], 
                color='lightcoral', alpha=0.7)
        ax4.set_title('Weekly Deflection Rate')
        ax4.set_xlabel('Week')
        ax4.set_ylabel('Deflection Rate (%)')
        ax4.set_xticks(range(len(weekly_stats)))
        ax4.set_xticklabels([str(w) for w in weekly_stats.index], rotation=45)
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'Insufficient data for weekly trend', 
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Weekly Deflection Rate (Insufficient Data)')
    
    plt.tight_layout()
    return fig

def generate_summary_stats(daily_stats):
    """Generate summary statistics"""
    total_tickets = daily_stats['total_tickets'].sum()
    total_deflected = daily_stats['deflected_tickets'].sum()
    overall_deflection_rate = (total_deflected / total_tickets * 100).round(2)
    
    avg_daily_deflection_rate = daily_stats['deflection_rate'].mean().round(2)
    std_daily_deflection_rate = daily_stats['deflection_rate'].std().round(2)
    
    return {
        'total_tickets': total_tickets,
        'total_deflected': total_deflected,
        'overall_deflection_rate': overall_deflection_rate,
        'avg_daily_deflection_rate': avg_daily_deflection_rate,
        'std_daily_deflection_rate': std_daily_deflection_rate,
        'date_range': f"{daily_stats.index.min()} to {daily_stats.index.max()}"
    }

def main():
    """Main function to run the ticket deflection analysis"""
    
    # Load and process data
    csv_path = "Case Study Dataset.csv"
    print("Loading and processing ticket data...")
    df = load_and_process_data(csv_path)
    
    print(f"Loaded {len(df)} tickets")
    print(f"Date range: {df['created_at'].min()} to {df['created_at'].max()}")
    
    # Calculate daily statistics
    daily_stats = calculate_deflection_rate_by_day(df)
    print(f"\nDaily Statistics Summary:")
    print(daily_stats.head())
    
    # Generate summary statistics
    summary = generate_summary_stats(daily_stats)
    print(f"\n--- SUMMARY STATISTICS ---")
    print(f"Total Tickets: {summary['total_tickets']:,}")
    print(f"Total Deflected: {summary['total_deflected']:,}")
    print(f"Overall Deflection Rate: {summary['overall_deflection_rate']}%")
    print(f"Average Daily Deflection Rate: {summary['avg_daily_deflection_rate']}%")
    print(f"Std Dev of Daily Deflection Rate: {summary['std_daily_deflection_rate']}%")
    print(f"Date Range: {summary['date_range']}")
    
    # Create and save charts
    print("\nGenerating charts...")
    fig = create_deflection_charts(df, daily_stats)
    
    # Save the chart
    plt.savefig('ticket_deflection_dashboard.png', dpi=300, bbox_inches='tight')
    print("Charts saved as 'ticket_deflection_dashboard.png'")
    plt.close()
    
    return df, daily_stats, summary

if __name__ == "__main__":
    df, daily_stats, summary = main()