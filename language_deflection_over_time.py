import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np

def load_and_process_data(csv_path):
    """Load CSV data and process for language-specific deflection analysis"""
    df = pd.read_csv(csv_path, low_memory=False)
    
    # Convert created_at to datetime
    df['created_at'] = pd.to_datetime(df['created_at'])
    df['date'] = df['created_at'].dt.date
    
    # Create deflection status column
    df['is_deflected'] = ~((df['escalated'] == 'Yes') & (df['undeflected'] == True))
    
    # Create comprehensive language column including 'not_detected'
    df['language_category'] = df['decagonlanguage'].fillna('not_detected')
    df['language_category'] = df['language_category'].replace('', 'not_detected')
    
    return df

def get_language_daily_stats(df, language):
    """Get daily statistics for a specific language"""
    lang_df = df[df['language_category'] == language]
    
    daily_stats = lang_df.groupby('date').agg({
        'is_deflected': ['count', 'sum']
    }).round(4)
    
    daily_stats.columns = ['total_tickets', 'deflected_tickets']
    daily_stats['deflection_rate'] = (
        daily_stats['deflected_tickets'] / daily_stats['total_tickets'] * 100
    ).round(2)
    
    return daily_stats.reset_index()

def create_individual_language_chart(df, language, save_path=None):
    """Create individual chart for a specific language with volume histogram background"""
    
    # Get daily stats for this language
    daily_stats = get_language_daily_stats(df, language)
    
    if len(daily_stats) == 0:
        print(f"No data found for language: {language}")
        return None
    
    # Create figure with dual y-axes
    fig, ax1 = plt.subplots(figsize=(14, 8))
    
    # Set title
    total_tickets = daily_stats['total_tickets'].sum()
    avg_deflection = daily_stats['deflection_rate'].mean()
    title = f'Language: {language.title()} | Total Tickets: {total_tickets:,} | Avg Deflection: {avg_deflection:.1f}%'
    fig.suptitle(title, fontsize=14, fontweight='bold')
    
    # Create second y-axis for deflection rate
    ax2 = ax1.twinx()
    
    # Plot ticket volume as histogram/bar chart (background)
    bars = ax1.bar(daily_stats['date'], daily_stats['total_tickets'], 
                   alpha=0.3, color='lightblue', label='Daily Ticket Volume', width=0.8)
    
    # Plot deflection rate as line chart (foreground)
    line = ax2.plot(daily_stats['date'], daily_stats['deflection_rate'], 
                    color='red', marker='o', linewidth=3, markersize=6, 
                    label='Deflection Rate (%)', markerfacecolor='darkred', 
                    markeredgecolor='white', markeredgewidth=1)
    
    # Customize axes
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Daily Ticket Volume', fontsize=12, color='blue')
    ax2.set_ylabel('Deflection Rate (%)', fontsize=12, color='red')
    
    # Color the y-axis labels to match the data
    ax1.tick_params(axis='y', labelcolor='blue')
    ax2.tick_params(axis='y', labelcolor='red')
    
    # Rotate x-axis labels
    ax1.tick_params(axis='x', rotation=45)
    
    # Add grid
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Add trend line for deflection rate
    if len(daily_stats) > 1:
        x_numeric = np.arange(len(daily_stats))
        z = np.polyfit(x_numeric, daily_stats['deflection_rate'], 1)
        p = np.poly1d(z)
        trend_line = ax2.plot(daily_stats['date'], p(x_numeric), "--", 
                             alpha=0.7, color='darkred', linewidth=2,
                             label=f'Trend (slope: {z[0]:.2f}%/day)')
    
    # Add statistics text box
    stats_text = f"""Statistics:
    • Total Tickets: {total_tickets:,}
    • Avg Daily Volume: {daily_stats['total_tickets'].mean():.0f}
    • Max Daily Volume: {daily_stats['total_tickets'].max():,}
    • Avg Deflection Rate: {avg_deflection:.1f}%
    • Min Deflection Rate: {daily_stats['deflection_rate'].min():.1f}%
    • Max Deflection Rate: {daily_stats['deflection_rate'].max():.1f}%
    • Std Dev: {daily_stats['deflection_rate'].std():.1f}%"""
    
    ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, fontsize=9,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Create combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return save_path
    
    return fig

def create_all_language_charts(df, min_tickets=100):
    """Create individual charts for all languages with sufficient data"""
    
    # Get language statistics
    language_stats = df.groupby('language_category').agg({
        'is_deflected': ['count', 'sum']
    })
    language_stats.columns = ['total_tickets', 'deflected_tickets']
    language_stats['deflection_rate'] = (
        language_stats['deflected_tickets'] / language_stats['total_tickets'] * 100
    ).round(2)
    
    # Filter languages with sufficient data
    significant_languages = language_stats[
        language_stats['total_tickets'] >= min_tickets
    ].sort_values('total_tickets', ascending=False)
    
    print(f"Found {len(significant_languages)} languages with >= {min_tickets} tickets:")
    for lang, stats in significant_languages.iterrows():
        print(f"  {lang}: {stats['total_tickets']:,} tickets, {stats['deflection_rate']:.1f}% deflection")
    
    # Create charts for each significant language
    chart_files = []
    
    for i, (language, stats) in enumerate(significant_languages.iterrows()):
        print(f"\nCreating chart {i+1}/{len(significant_languages)}: {language}")
        
        # Clean filename
        safe_filename = language.replace('/', '_').replace(' ', '_').replace('-', '_')
        filename = f'deflection_over_time_{safe_filename}.png'
        
        try:
            chart_path = create_individual_language_chart(df, language, filename)
            if chart_path:
                chart_files.append((language, filename, stats['total_tickets']))
                print(f"  ✓ Saved: {filename}")
        except Exception as e:
            print(f"  ✗ Error creating chart for {language}: {e}")
    
    return chart_files, significant_languages

def create_language_summary_chart(significant_languages):
    """Create a summary chart showing all languages"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle('Language Analysis Summary', fontsize=16, fontweight='bold')
    
    # Chart 1: Ticket volume by language
    languages = significant_languages.index[:10]  # Top 10
    volumes = significant_languages.loc[languages, 'total_tickets']
    
    bars1 = ax1.barh(range(len(languages)), volumes, color='lightblue', alpha=0.7)
    ax1.set_title('Total Ticket Volume by Language (Top 10)')
    ax1.set_xlabel('Number of Tickets')
    ax1.set_yticks(range(len(languages)))
    ax1.set_yticklabels([lang.title() for lang in languages])
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, bar in enumerate(bars1):
        width = bar.get_width()
        ax1.text(width + max(volumes) * 0.01, bar.get_y() + bar.get_height()/2,
                f'{int(width):,}', ha='left', va='center', fontsize=9)
    
    # Chart 2: Deflection rate by language
    deflection_rates = significant_languages.loc[languages, 'deflection_rate']
    
    bars2 = ax2.barh(range(len(languages)), deflection_rates, color='lightcoral', alpha=0.7)
    ax2.set_title('Deflection Rate by Language (Top 10 by Volume)')
    ax2.set_xlabel('Deflection Rate (%)')
    ax2.set_yticks(range(len(languages)))
    ax2.set_yticklabels([lang.title() for lang in languages])
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, bar in enumerate(bars2):
        width = bar.get_width()
        ax2.text(width + max(deflection_rates) * 0.01, bar.get_y() + bar.get_height()/2,
                f'{width:.1f}%', ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('language_summary_overview.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return 'language_summary_overview.png'

def main():
    """Main function to create language-specific deflection charts"""
    
    # Load data
    csv_path = "Case Study Dataset.csv"
    print("Loading and processing ticket data...")
    df = load_and_process_data(csv_path)
    
    print(f"Loaded {len(df)} tickets")
    print(f"Date range: {df['created_at'].min()} to {df['created_at'].max()}")
    
    # Show language distribution
    lang_counts = df['language_category'].value_counts()
    print(f"\nLanguage distribution:")
    for lang, count in lang_counts.head(15).items():
        print(f"  {lang}: {count:,} tickets")
    
    # Create individual charts for each language
    print(f"\n=== Creating Individual Language Charts ===")
    chart_files, significant_languages = create_all_language_charts(df, min_tickets=200)
    
    # Create summary chart
    print(f"\n=== Creating Language Summary Chart ===")
    summary_file = create_language_summary_chart(significant_languages)
    print(f"Summary chart saved: {summary_file}")
    
    # Print final summary
    print(f"\n=== Analysis Complete ===")
    print(f"Created {len(chart_files)} individual language charts:")
    for lang, filename, tickets in chart_files:
        print(f"  • {filename} ({lang}: {tickets:,} tickets)")
    
    print(f"\nSummary files:")
    print(f"  • {summary_file}")
    
    return df, chart_files

if __name__ == "__main__":
    df, chart_files = main()