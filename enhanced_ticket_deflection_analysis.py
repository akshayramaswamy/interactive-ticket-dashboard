import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np

def load_and_process_data(csv_path):
    """Load CSV data and process for ticket deflection analysis"""
    df = pd.read_csv(csv_path, low_memory=False)
    
    # Convert created_at to datetime
    df['created_at'] = pd.to_datetime(df['created_at'])
    df['date'] = df['created_at'].dt.date
    
    # Create deflection status column
    df['is_deflected'] = ~((df['escalated'] == 'Yes') & (df['undeflected'] == True))
    
    # Clean up platform data
    df['platform'] = df['user_device'].fillna('unknown')
    
    # Clean up language data
    df['has_language_detection'] = df['decagonlanguage'].notna() & (df['decagonlanguage'] != '')
    df['detected_language'] = df['decagonlanguage'].fillna('not_detected')
    
    # Clean up CSAT data
    df['has_csat'] = df['csat'].notna()
    df['csat_score'] = df['csat'].fillna(0)
    
    # Feature flags
    feature_cols = ['feature1', 'feature2', 'feature3', 'is_post_signup_rtr_flagged', 
                   'user_fee_block_state', 'is_trial', 'webview1', 'isdecagon_admin_portal']
    
    return df, feature_cols

def calculate_daily_segmented_stats(df, segment_col):
    """Calculate daily deflection rates by segment"""
    daily_segment_stats = df.groupby(['date', segment_col]).agg({
        'is_deflected': ['count', 'sum']
    }).round(4)
    
    daily_segment_stats.columns = ['total_tickets', 'deflected_tickets']
    daily_segment_stats['deflection_rate'] = (
        daily_segment_stats['deflected_tickets'] / daily_segment_stats['total_tickets'] * 100
    ).round(2)
    
    return daily_segment_stats.reset_index()

def create_language_analysis_charts(df):
    """Create language-related deflection charts"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Language Detection vs Ticket Deflection Analysis', fontsize=16, fontweight='bold')
    
    # Chart 1: Daily deflection rate by language detection presence
    lang_daily_stats = calculate_daily_segmented_stats(df, 'has_language_detection')
    
    ax1 = axes[0, 0]
    for has_lang in [True, False]:
        data = lang_daily_stats[lang_daily_stats['has_language_detection'] == has_lang]
        label = 'Language Detected' if has_lang else 'No Language Detection'
        ax1.plot(data['date'], data['deflection_rate'], marker='o', label=label, linewidth=2)
    
    ax1.set_title('Daily Deflection Rate: Language Detection vs No Detection')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Deflection Rate (%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Chart 2: Deflection rate by detected language (top languages)
    detected_lang_stats = df[df['has_language_detection']].groupby('detected_language').agg({
        'is_deflected': ['count', 'sum']
    })
    detected_lang_stats.columns = ['total_tickets', 'deflected_tickets']
    detected_lang_stats['deflection_rate'] = (
        detected_lang_stats['deflected_tickets'] / detected_lang_stats['total_tickets'] * 100
    ).round(2)
    
    # Get top 10 languages by volume
    top_languages = detected_lang_stats.nlargest(10, 'total_tickets')
    
    ax2 = axes[0, 1]
    bars = ax2.bar(range(len(top_languages)), top_languages['deflection_rate'], 
                   color='lightblue', alpha=0.7)
    ax2.set_title('Deflection Rate by Detected Language (Top 10 by Volume)')
    ax2.set_xlabel('Language')
    ax2.set_ylabel('Deflection Rate (%)')
    ax2.set_xticks(range(len(top_languages)))
    ax2.set_xticklabels(top_languages.index, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
    
    # Chart 3: Daily ticket volume by language detection
    ax3 = axes[1, 0]
    for has_lang in [True, False]:
        data = lang_daily_stats[lang_daily_stats['has_language_detection'] == has_lang]
        label = 'Language Detected' if has_lang else 'No Language Detection'
        ax3.plot(data['date'], data['total_tickets'], marker='o', label=label, linewidth=2)
    
    ax3.set_title('Daily Ticket Volume by Language Detection')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Number of Tickets')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # Chart 4: Language detection impact summary
    ax4 = axes[1, 1]
    summary_data = df.groupby('has_language_detection').agg({
        'is_deflected': ['count', 'sum']
    })
    summary_data.columns = ['total_tickets', 'deflected_tickets']
    summary_data['deflection_rate'] = (
        summary_data['deflected_tickets'] / summary_data['total_tickets'] * 100
    ).round(2)
    
    categories = ['No Language Detection', 'Language Detected']
    rates = [summary_data.loc[False, 'deflection_rate'], summary_data.loc[True, 'deflection_rate']]
    colors = ['coral', 'lightgreen']
    
    bars = ax4.bar(categories, rates, color=colors, alpha=0.7)
    ax4.set_title('Overall Deflection Rate: Language Detection Impact')
    ax4.set_ylabel('Deflection Rate (%)')
    ax4.grid(True, alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    return fig

def create_csat_analysis_charts(df):
    """Create CSAT-related deflection charts"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('CSAT vs Ticket Deflection Analysis', fontsize=16, fontweight='bold')
    
    # Chart 1: Daily deflection rate by CSAT availability
    csat_daily_stats = calculate_daily_segmented_stats(df, 'has_csat')
    
    ax1 = axes[0, 0]
    for has_csat in [True, False]:
        data = csat_daily_stats[csat_daily_stats['has_csat'] == has_csat]
        label = 'Has CSAT' if has_csat else 'No CSAT'
        ax1.plot(data['date'], data['deflection_rate'], marker='o', label=label, linewidth=2)
    
    ax1.set_title('Daily Deflection Rate: CSAT Available vs Not Available')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Deflection Rate (%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Chart 2: Deflection rate by CSAT score
    csat_scores_df = df[df['has_csat'] & (df['csat_score'] > 0)]
    if len(csat_scores_df) > 0:
        csat_score_stats = csat_scores_df.groupby('csat_score').agg({
            'is_deflected': ['count', 'sum']
        })
        csat_score_stats.columns = ['total_tickets', 'deflected_tickets']
        csat_score_stats['deflection_rate'] = (
            csat_score_stats['deflected_tickets'] / csat_score_stats['total_tickets'] * 100
        ).round(2)
        
        ax2 = axes[0, 1]
        scores = sorted(csat_score_stats.index)
        rates = [csat_score_stats.loc[score, 'deflection_rate'] for score in scores]
        bars = ax2.bar(scores, rates, color='gold', alpha=0.7)
        ax2.set_title('Deflection Rate by CSAT Score')
        ax2.set_xlabel('CSAT Score')
        ax2.set_ylabel('Deflection Rate (%)')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
    else:
        ax2 = axes[0, 1]
        ax2.text(0.5, 0.5, 'No CSAT score data available', ha='center', va='center', 
                transform=ax2.transAxes)
        ax2.set_title('Deflection Rate by CSAT Score (No Data)')
    
    # Chart 3: Daily ticket volume by CSAT availability
    ax3 = axes[1, 0]
    for has_csat in [True, False]:
        data = csat_daily_stats[csat_daily_stats['has_csat'] == has_csat]
        label = 'Has CSAT' if has_csat else 'No CSAT'
        ax3.plot(data['date'], data['total_tickets'], marker='o', label=label, linewidth=2)
    
    ax3.set_title('Daily Ticket Volume by CSAT Availability')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Number of Tickets')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # Chart 4: CSAT impact summary
    ax4 = axes[1, 1]
    csat_summary = df.groupby('has_csat').agg({
        'is_deflected': ['count', 'sum']
    })
    csat_summary.columns = ['total_tickets', 'deflected_tickets']
    csat_summary['deflection_rate'] = (
        csat_summary['deflected_tickets'] / csat_summary['total_tickets'] * 100
    ).round(2)
    
    categories = ['No CSAT', 'Has CSAT']
    rates = [csat_summary.loc[False, 'deflection_rate'], csat_summary.loc[True, 'deflection_rate']]
    colors = ['lightcoral', 'lightblue']
    
    bars = ax4.bar(categories, rates, color=colors, alpha=0.7)
    ax4.set_title('Overall Deflection Rate: CSAT Impact')
    ax4.set_ylabel('Deflection Rate (%)')
    ax4.grid(True, alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    return fig

def create_platform_analysis_charts(df):
    """Create platform (mobile vs web) deflection charts"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Platform (Mobile vs Web) vs Ticket Deflection Analysis', fontsize=16, fontweight='bold')
    
    # Chart 1: Daily deflection rate by platform
    platform_daily_stats = calculate_daily_segmented_stats(df, 'platform')
    
    ax1 = axes[0, 0]
    platforms = df['platform'].value_counts().head(3).index  # Top 3 platforms
    colors = ['blue', 'orange', 'green']
    
    for i, platform in enumerate(platforms):
        data = platform_daily_stats[platform_daily_stats['platform'] == platform]
        ax1.plot(data['date'], data['deflection_rate'], marker='o', 
                label=platform, linewidth=2, color=colors[i % len(colors)])
    
    ax1.set_title('Daily Deflection Rate by Platform')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Deflection Rate (%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Chart 2: Overall deflection rate by platform
    platform_summary = df.groupby('platform').agg({
        'is_deflected': ['count', 'sum']
    })
    platform_summary.columns = ['total_tickets', 'deflected_tickets']
    platform_summary['deflection_rate'] = (
        platform_summary['deflected_tickets'] / platform_summary['total_tickets'] * 100
    ).round(2)
    
    # Filter to platforms with significant volume
    significant_platforms = platform_summary[platform_summary['total_tickets'] >= 100].sort_values(
        'total_tickets', ascending=False)
    
    ax2 = axes[0, 1]
    bars = ax2.bar(range(len(significant_platforms)), significant_platforms['deflection_rate'], 
                   color='lightgreen', alpha=0.7)
    ax2.set_title('Deflection Rate by Platform (>100 tickets)')
    ax2.set_xlabel('Platform')
    ax2.set_ylabel('Deflection Rate (%)')
    ax2.set_xticks(range(len(significant_platforms)))
    ax2.set_xticklabels(significant_platforms.index, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
    
    # Chart 3: Daily ticket volume by platform
    ax3 = axes[1, 0]
    for i, platform in enumerate(platforms):
        data = platform_daily_stats[platform_daily_stats['platform'] == platform]
        ax3.plot(data['date'], data['total_tickets'], marker='o', 
                label=platform, linewidth=2, color=colors[i % len(colors)])
    
    ax3.set_title('Daily Ticket Volume by Platform')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Number of Tickets')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # Chart 4: Mobile vs Web comparison (if available)
    ax4 = axes[1, 1]
    mobile_web_data = df[df['platform'].isin(['mobile', 'web'])]
    if len(mobile_web_data) > 0:
        mobile_web_summary = mobile_web_data.groupby('platform').agg({
            'is_deflected': ['count', 'sum']
        })
        mobile_web_summary.columns = ['total_tickets', 'deflected_tickets']
        mobile_web_summary['deflection_rate'] = (
            mobile_web_summary['deflected_tickets'] / mobile_web_summary['total_tickets'] * 100
        ).round(2)
        
        platforms_list = mobile_web_summary.index.tolist()
        rates = mobile_web_summary['deflection_rate'].tolist()
        colors = ['skyblue', 'lightcoral']
        
        bars = ax4.bar(platforms_list, rates, color=colors[:len(platforms_list)], alpha=0.7)
        ax4.set_title('Mobile vs Web Deflection Rate')
        ax4.set_ylabel('Deflection Rate (%)')
        ax4.grid(True, alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
    else:
        ax4.text(0.5, 0.5, 'No mobile/web platform data', ha='center', va='center', 
                transform=ax4.transAxes)
        ax4.set_title('Mobile vs Web Deflection Rate (No Data)')
    
    plt.tight_layout()
    return fig

def create_feature_flags_analysis_charts(df, feature_cols):
    """Create feature flags deflection charts"""
    # Calculate number of charts needed
    n_features = len(feature_cols)
    n_rows = (n_features + 1) // 2
    
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 6 * n_rows))
    fig.suptitle('Feature Flags vs Ticket Deflection Analysis', fontsize=16, fontweight='bold')
    
    # Flatten axes array for easier indexing
    if n_rows == 1:
        axes = [axes] if n_features == 1 else axes
    else:
        axes = axes.flatten()
    
    for i, feature in enumerate(feature_cols):
        if i >= len(axes):
            break
            
        # Calculate feature flag impact
        feature_summary = df.groupby(feature).agg({
            'is_deflected': ['count', 'sum']
        })
        feature_summary.columns = ['total_tickets', 'deflected_tickets']
        feature_summary['deflection_rate'] = (
            feature_summary['deflected_tickets'] / feature_summary['total_tickets'] * 100
        ).round(2)
        
        # Only show if there's meaningful data
        if len(feature_summary) > 1 and feature_summary['total_tickets'].min() >= 50:
            ax = axes[i]
            flag_values = feature_summary.index.tolist()
            rates = feature_summary['deflection_rate'].tolist()
            colors = ['lightcoral', 'lightblue', 'lightgreen'][:len(flag_values)]
            
            bars = ax.bar([str(val) for val in flag_values], rates, 
                         color=colors, alpha=0.7)
            ax.set_title(f'Deflection Rate by {feature}')
            ax.set_ylabel('Deflection Rate (%)')
            ax.grid(True, alpha=0.3)
            
            # Add value labels
            for j, bar in enumerate(bars):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                       f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
                
            # Add sample sizes as text
            for j, val in enumerate(flag_values):
                sample_size = feature_summary.loc[val, 'total_tickets']
                ax.text(j, -max(rates) * 0.1, f'n={sample_size}', 
                       ha='center', va='top', fontsize=8, alpha=0.7)
        else:
            ax = axes[i]
            ax.text(0.5, 0.5, f'Insufficient data for {feature}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'Deflection Rate by {feature} (Insufficient Data)')
    
    # Hide any unused subplots
    for i in range(len(feature_cols), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    return fig

def main():
    """Main function to run the enhanced ticket deflection analysis"""
    
    # Load and process data
    csv_path = "Case Study Dataset.csv"
    print("Loading and processing ticket data...")
    df, feature_cols = load_and_process_data(csv_path)
    
    print(f"Loaded {len(df)} tickets")
    print(f"Date range: {df['created_at'].min()} to {df['created_at'].max()}")
    print(f"Unique platforms: {df['platform'].value_counts().to_dict()}")
    print(f"Language detection coverage: {df['has_language_detection'].value_counts().to_dict()}")
    print(f"CSAT coverage: {df['has_csat'].value_counts().to_dict()}")
    
    # Create and save all analysis charts
    print("\n=== Creating Language Analysis Charts ===")
    lang_fig = create_language_analysis_charts(df)
    lang_fig.savefig('language_deflection_analysis.png', dpi=300, bbox_inches='tight')
    plt.close(lang_fig)
    print("Language analysis saved as 'language_deflection_analysis.png'")
    
    print("\n=== Creating CSAT Analysis Charts ===")
    csat_fig = create_csat_analysis_charts(df)
    csat_fig.savefig('csat_deflection_analysis.png', dpi=300, bbox_inches='tight')
    plt.close(csat_fig)
    print("CSAT analysis saved as 'csat_deflection_analysis.png'")
    
    print("\n=== Creating Platform Analysis Charts ===")
    platform_fig = create_platform_analysis_charts(df)
    platform_fig.savefig('platform_deflection_analysis.png', dpi=300, bbox_inches='tight')
    plt.close(platform_fig)
    print("Platform analysis saved as 'platform_deflection_analysis.png'")
    
    print("\n=== Creating Feature Flags Analysis Charts ===")
    feature_fig = create_feature_flags_analysis_charts(df, feature_cols)
    feature_fig.savefig('feature_flags_deflection_analysis.png', dpi=300, bbox_inches='tight')
    plt.close(feature_fig)
    print("Feature flags analysis saved as 'feature_flags_deflection_analysis.png'")
    
    print("\n=== Analysis Complete ===")
    print("Generated 4 comprehensive analysis dashboards:")
    print("1. language_deflection_analysis.png")
    print("2. csat_deflection_analysis.png") 
    print("3. platform_deflection_analysis.png")
    print("4. feature_flags_deflection_analysis.png")
    
    return df

if __name__ == "__main__":
    df = main()