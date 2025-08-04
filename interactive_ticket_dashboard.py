import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="Ticket Deflection Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    """Load and process the ticket data"""
    try:
        df = pd.read_csv("Case Study Dataset.csv", low_memory=False)
        
        # Convert created_at to datetime
        df['created_at'] = pd.to_datetime(df['created_at'])
        df['date'] = df['created_at'].dt.date
        
        # Create deflection status column
        df['is_deflected'] = ~((df['escalated'] == 'Yes') & (df['undeflected'] == True))
        
        # Clean up data
        df['platform'] = df['user_device'].fillna('unknown')
        df['has_csat'] = df['csat'].notna()
        df['csat_score'] = df['csat'].fillna(0)
        
        # Clean up language fields with proper naming and context
        # DECAGON LANGUAGE: Language extracted from user's messages by Decagon
        df['decagon_language'] = df['decagonlanguage'].fillna('not_detected').replace('', 'not_detected')
        df['has_decagon_language'] = df['decagon_language'] != 'not_detected'
        
        # CUSTOMER LANGUAGE: Language customer believes user will type in  
        df['customer_language'] = df['language'].fillna('not_specified').replace('', 'not_specified')
        df['has_customer_language'] = df['customer_language'] != 'not_specified'
        
        # Backward compatibility for existing charts
        df['language_category'] = df['decagon_language']  # Default to Decagon language
        
        # Create language agreement categories
        def categorize_language_agreement(row):
            decagon = row['decagon_language']
            customer = row['customer_language']
            
            if decagon == 'not_detected' and customer == 'not_specified':
                return 'Both Missing'
            elif decagon == 'not_detected':
                return 'Only Customer Expected'
            elif customer == 'not_specified':
                return 'Only Decagon Detected'
            elif decagon == customer:
                return 'Exact Match'
            elif decagon in customer or customer in decagon:
                return 'Partial Match'
            else:
                return 'Mismatch'
        
        df['language_agreement'] = df.apply(categorize_language_agreement, axis=1)
        
        # Feature flags
        feature_cols = ['feature1', 'feature2', 'feature3', 'is_post_signup_rtr_flagged', 
                       'user_fee_block_state', 'is_trial', 'webview1', 'isdecagon_admin_portal']
        
        return df, feature_cols
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None

def calculate_deflection_stats(df, group_by_cols):
    """Calculate deflection statistics for given grouping columns"""
    if isinstance(group_by_cols, str):
        group_by_cols = [group_by_cols]
    
    stats = df.groupby(group_by_cols).agg({
        'is_deflected': ['count', 'sum']
    }).round(4)
    
    stats.columns = ['total_tickets', 'deflected_tickets']
    stats['deflection_rate'] = (stats['deflected_tickets'] / stats['total_tickets'] * 100).round(2)
    stats['undeflected_tickets'] = stats['total_tickets'] - stats['deflected_tickets']
    
    return stats.reset_index()

def calculate_csat_stats(df, group_by_cols):
    """Calculate CSAT statistics for given grouping columns"""
    if isinstance(group_by_cols, str):
        group_by_cols = [group_by_cols]
    
    # Filter to only tickets with CSAT scores
    csat_df = df[df['has_csat'] & (df['csat_score'] > 0)]
    
    if len(csat_df) == 0:
        return pd.DataFrame()
    
    stats = csat_df.groupby(group_by_cols).agg({
        'csat_score': ['count', 'mean', 'std'],
        'has_csat': 'count'
    }).round(2)
    
    stats.columns = ['csat_responses', 'avg_csat', 'csat_std', 'total_csat_tickets']
    
    # Calculate CSAT rate (percentage of tickets with CSAT)
    total_stats = df.groupby(group_by_cols).size().reset_index(name='total_tickets')
    stats = stats.reset_index().merge(total_stats, on=group_by_cols)
    stats['csat_response_rate'] = (stats['csat_responses'] / stats['total_tickets'] * 100).round(2)
    
    return stats

def create_time_series_chart(df, color_by=None, title="Ticket Deflection Rate Over Time"):
    """Create interactive time series chart"""
    if color_by and color_by in df.columns:
        daily_stats = calculate_deflection_stats(df, ['date', color_by])
        
        fig = px.line(daily_stats, x='date', y='deflection_rate', 
                     color=color_by, title=title,
                     labels={'deflection_rate': 'Deflection Rate (%)', 'date': 'Date'},
                     hover_data=['total_tickets'])
    else:
        daily_stats = calculate_deflection_stats(df, 'date')
        
        fig = px.line(daily_stats, x='date', y='deflection_rate', title=title,
                     labels={'deflection_rate': 'Deflection Rate (%)', 'date': 'Date'},
                     hover_data=['total_tickets'])
        
        # Add trend line (with error handling)
        try:
            if len(daily_stats) > 1 and daily_stats['deflection_rate'].std() > 0:
                z = np.polyfit(range(len(daily_stats)), daily_stats['deflection_rate'], 1)
                trend_line = [z[0] * i + z[1] for i in range(len(daily_stats))]
                
                fig.add_scatter(x=daily_stats['date'], y=trend_line, 
                               mode='lines', name='Trend', 
                               line=dict(dash='dash', color='red'))
        except (np.linalg.LinAlgError, ValueError):
            # Skip trend line if calculation fails
            pass
    
    fig.update_layout(height=500, xaxis_tickangle=-45)
    return fig

def create_volume_deflection_chart(df, group_by, title="Ticket Volume vs Deflection Rate"):
    """Create dual-axis chart showing volume and deflection rate"""
    stats = calculate_deflection_stats(df, group_by)
    
    # Filter for readability (top categories)
    if len(stats) > 20:
        stats = stats.nlargest(20, 'total_tickets')
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add volume bars
    fig.add_trace(
        go.Bar(x=stats[group_by], y=stats['total_tickets'], 
               name='Ticket Volume', opacity=0.6),
        secondary_y=False,
    )
    
    # Add deflection rate line
    fig.add_trace(
        go.Scatter(x=stats[group_by], y=stats['deflection_rate'], 
                  mode='lines+markers', name='Deflection Rate (%)',
                  line=dict(color='red', width=3)),
        secondary_y=True,
    )
    
    fig.update_xaxes(title_text=group_by.replace('_', ' ').title())
    fig.update_yaxes(title_text="Number of Tickets", secondary_y=False)
    fig.update_yaxes(title_text="Deflection Rate (%)", secondary_y=True)
    
    fig.update_layout(title_text=title, height=500)
    return fig

def create_csat_time_series_chart(df, title="CSAT Score Over Time"):
    """Create CSAT score time series chart"""
    csat_stats = calculate_csat_stats(df, 'date')
    
    if len(csat_stats) == 0:
        return None
    
    # Create subplot with secondary y-axis
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add CSAT score line
    fig.add_trace(
        go.Scatter(x=csat_stats['date'], y=csat_stats['avg_csat'],
                  mode='lines+markers', name='Average CSAT Score',
                  line=dict(color='blue', width=3),
                  error_y=dict(type='data', array=csat_stats['csat_std'], visible=True)),
        secondary_y=False,
    )
    
    # Add CSAT response rate
    fig.add_trace(
        go.Scatter(x=csat_stats['date'], y=csat_stats['csat_response_rate'],
                  mode='lines+markers', name='CSAT Response Rate (%)',
                  line=dict(color='orange', width=2)),
        secondary_y=True,
    )
    
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Average CSAT Score (1-5)", secondary_y=False)
    fig.update_yaxes(title_text="CSAT Response Rate (%)", secondary_y=True)
    
    fig.update_layout(title_text=title, height=500)
    return fig

def create_csat_by_language_chart(df, title="CSAT Score by Language"):
    """Create CSAT score by language chart"""
    csat_stats = calculate_csat_stats(df, 'language_category')
    
    if len(csat_stats) == 0:
        return None
    
    # Filter languages with sufficient CSAT responses
    csat_stats = csat_stats[csat_stats['csat_responses'] >= 5]
    
    if len(csat_stats) == 0:
        return None
    
    # Sort by average CSAT score
    csat_stats = csat_stats.sort_values('avg_csat', ascending=True)
    
    fig = px.bar(csat_stats, x='avg_csat', y='language_category',
                title=title, orientation='h',
                hover_data=['csat_responses', 'csat_response_rate'],
                labels={'avg_csat': 'Average CSAT Score', 'language_category': 'Language'},
                color='avg_csat', color_continuous_scale='RdYlGn')
    
    fig.update_layout(height=max(400, len(csat_stats) * 30))
    return fig

def create_csat_by_deflection_chart(df, title="CSAT Score by Deflection Status"):
    """Create CSAT score by deflection status chart"""
    csat_df = df[df['has_csat'] & (df['csat_score'] > 0)]
    
    if len(csat_df) == 0:
        return None
    
    # Calculate CSAT stats by deflection status
    deflection_csat_stats = csat_df.groupby('is_deflected').agg({
        'csat_score': ['count', 'mean', 'std']
    }).round(2)
    
    deflection_csat_stats.columns = ['csat_responses', 'avg_csat', 'csat_std']
    deflection_csat_stats = deflection_csat_stats.reset_index()
    
    # Create readable labels
    deflection_csat_stats['deflection_status'] = deflection_csat_stats['is_deflected'].map({
        True: 'Deflected',
        False: 'Not Deflected'
    })
    
    fig = px.bar(deflection_csat_stats, x='deflection_status', y='avg_csat',
                title=title,
                hover_data=['csat_responses'],
                labels={'avg_csat': 'Average CSAT Score', 'deflection_status': 'Ticket Status'},
                color='avg_csat', color_continuous_scale='RdYlGn',
                error_y='csat_std')
    
    # Add value labels on bars
    for i, row in deflection_csat_stats.iterrows():
        fig.add_annotation(
            x=row['deflection_status'],
            y=row['avg_csat'] + (row['csat_std'] if pd.notna(row['csat_std']) else 0) + 0.1,
            text=f"{row['avg_csat']:.2f}<br>({row['csat_responses']} responses)",
            showarrow=False,
            font=dict(size=10)
        )
    
    fig.update_layout(height=400)
    return fig

def create_csat_deflection_time_series(df, title="CSAT Score Over Time by Deflection Status"):
    """Create time series showing CSAT trends by deflection status"""
    csat_df = df[df['has_csat'] & (df['csat_score'] > 0)]
    
    if len(csat_df) == 0:
        return None
    
    # Calculate daily CSAT by deflection status
    daily_csat = csat_df.groupby(['date', 'is_deflected']).agg({
        'csat_score': ['count', 'mean']
    }).round(2)
    
    daily_csat.columns = ['csat_responses', 'avg_csat']
    daily_csat = daily_csat.reset_index()
    
    # Filter days with at least 3 responses for stability
    daily_csat = daily_csat[daily_csat['csat_responses'] >= 3]
    
    if len(daily_csat) == 0:
        return None
    
    # Create readable labels
    daily_csat['deflection_status'] = daily_csat['is_deflected'].map({
        True: 'Deflected',
        False: 'Not Deflected'
    })
    
    fig = px.line(daily_csat, x='date', y='avg_csat', color='deflection_status',
                 title=title,
                 labels={'avg_csat': 'Average CSAT Score', 'date': 'Date'},
                 hover_data=['csat_responses'])
    
    fig.update_layout(height=400)
    return fig

def create_language_comparison_charts(df):
    """Create charts comparing decagonlanguage vs language fields"""
    
    # Create 2x2 subplot layout
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=['Language Agreement Distribution', 'Deflection Rate by Agreement Type',
                       'Coverage Comparison', 'Language Detection Over Time'],
        specs=[[{"type": "pie"}, {"type": "bar"}],
               [{"type": "bar"}, {"type": "scatter"}]]
    )
    
    # Chart 1: Language agreement distribution (pie chart)
    agreement_counts = df['language_agreement'].value_counts()
    fig.add_trace(
        go.Pie(labels=agreement_counts.index, values=agreement_counts.values,
               name="Agreement Distribution", showlegend=True),
        row=1, col=1
    )
    
    # Chart 2: Deflection rate by agreement type
    agreement_stats = calculate_deflection_stats(df, 'language_agreement')
    fig.add_trace(
        go.Bar(x=agreement_stats['language_agreement'], y=agreement_stats['deflection_rate'],
               name="Deflection Rate", showlegend=False,
               marker_color='lightblue'),
        row=1, col=2
    )
    
    # Chart 3: Coverage comparison
    coverage_data = {
        'Decagon Detected': df['has_decagon_language'].sum(),
        'Customer Specified': df['has_customer_language'].sum(),
        'Both Available': (df['has_decagon_language'] & df['has_customer_language']).sum(),
        'Neither Available': (~df['has_decagon_language'] & ~df['has_customer_language']).sum()
    }
    
    fig.add_trace(
        go.Bar(x=list(coverage_data.keys()), y=list(coverage_data.values()),
               name="Coverage", showlegend=False,
               marker_color='lightgreen'),
        row=2, col=1
    )
    
    # Chart 4: Language detection over time
    daily_lang_stats = df.groupby('date').agg({
        'has_decagon_language': 'mean',
        'has_customer_language': 'mean'
    }).reset_index()
    
    daily_lang_stats['decagon_pct'] = daily_lang_stats['has_decagon_language'] * 100
    daily_lang_stats['customer_pct'] = daily_lang_stats['has_customer_language'] * 100
    
    fig.add_trace(
        go.Scatter(x=daily_lang_stats['date'], y=daily_lang_stats['decagon_pct'],
                  mode='lines+markers', name='Decagon Detection %'),
        row=2, col=2
    )
    
    fig.add_trace(
        go.Scatter(x=daily_lang_stats['date'], y=daily_lang_stats['customer_pct'],
                  mode='lines+markers', name='Customer Specification %'),
        row=2, col=2
    )
    
    fig.update_layout(height=800, title_text="Language Detection Comparison Analysis")
    return fig

def create_language_mismatch_table(df):
    """Create detailed table of language mismatches"""
    
    # Filter to mismatches only
    mismatches = df[df['language_agreement'] == 'Mismatch'].copy()
    
    if len(mismatches) == 0:
        return None
    
    # Get top mismatches
    mismatch_pairs = mismatches.groupby(['decagon_language', 'customer_language']).agg({
        'is_deflected': ['count', 'sum']
    }).round(2)
    
    mismatch_pairs.columns = ['total_tickets', 'deflected_tickets']
    mismatch_pairs['deflection_rate'] = (mismatch_pairs['deflected_tickets'] / mismatch_pairs['total_tickets'] * 100).round(2)
    mismatch_pairs = mismatch_pairs.reset_index()
    
    # Sort by ticket volume
    mismatch_pairs = mismatch_pairs.sort_values('total_tickets', ascending=False)
    
    return mismatch_pairs.head(20)  # Top 20 mismatches

def get_user_list(df):
    """Get list of valid users with ticket counts"""
    
    # Filter out tickets without userId, ensure userId is properly cleaned
    user_df = df[df['userId'].notna() & 
                 (df['userId'] != '') & 
                 (df['userId'] != 'nan') & 
                 (df['userId'].astype(str) != 'nan')].copy()
    
    if len(user_df) == 0:
        return None
    
    # Convert userId to string and clean up any potential numeric issues
    user_df['userId'] = user_df['userId'].astype(str)
    
    # Get user ticket counts
    user_counts = user_df.groupby('userId').size().reset_index(name='ticket_count')
    user_counts = user_counts.sort_values('ticket_count', ascending=False)
    
    return user_counts

def analyze_individual_user(df, selected_user_id):
    """Analyze individual user's ticket patterns"""
    
    if selected_user_id is None:
        return None
    
    # Filter tickets for the selected user
    user_tickets = df[df['userId'].astype(str) == str(selected_user_id)].copy()
    
    if len(user_tickets) == 0:
        return None
    
    # Basic user statistics
    user_analysis = {
        'user_id': selected_user_id,
        'total_tickets': len(user_tickets),
        'date_range': f"{user_tickets['created_at'].min().date()} to {user_tickets['created_at'].max().date()}",
        'days_active': (user_tickets['created_at'].max() - user_tickets['created_at'].min()).days
    }
    
    # Language detection analysis
    language_detected = user_tickets[user_tickets['has_decagon_language'] == True]
    language_not_detected = user_tickets[user_tickets['has_decagon_language'] == False]
    
    user_analysis.update({
        'tickets_with_language': len(language_detected),
        'tickets_without_language': len(language_not_detected),
        'language_detection_rate': len(language_detected) / len(user_tickets) * 100 if len(user_tickets) > 0 else 0
    })
    
    # Escalation analysis by language detection
    if len(language_detected) > 0:
        escalated_with_language = language_detected[language_detected['escalated'] == 'Yes']
        user_analysis['escalation_rate_with_language'] = len(escalated_with_language) / len(language_detected) * 100
        user_analysis['escalated_tickets_with_language'] = len(escalated_with_language)
    else:
        user_analysis['escalation_rate_with_language'] = 0
        user_analysis['escalated_tickets_with_language'] = 0
    
    if len(language_not_detected) > 0:
        escalated_without_language = language_not_detected[language_not_detected['escalated'] == 'Yes']
        user_analysis['escalation_rate_without_language'] = len(escalated_without_language) / len(language_not_detected) * 100
        user_analysis['escalated_tickets_without_language'] = len(escalated_without_language)
    else:
        user_analysis['escalation_rate_without_language'] = 0
        user_analysis['escalated_tickets_without_language'] = 0
    
    # Overall escalation rate
    total_escalated = user_tickets[user_tickets['escalated'] == 'Yes']
    user_analysis['overall_escalation_rate'] = len(total_escalated) / len(user_tickets) * 100
    user_analysis['total_escalated_tickets'] = len(total_escalated)
    
    # Deflection analysis
    user_analysis['deflected_tickets'] = user_tickets['is_deflected'].sum()
    user_analysis['deflection_rate'] = user_tickets['is_deflected'].mean() * 100
    
    # Language breakdown
    if len(language_detected) > 0:
        detected_languages = language_detected['decagon_language'].value_counts().to_dict()
        user_analysis['detected_languages'] = detected_languages
    else:
        user_analysis['detected_languages'] = {}
    
    # Customer specified languages
    customer_languages = user_tickets[user_tickets['has_customer_language']]['customer_language'].value_counts().to_dict()
    user_analysis['customer_languages'] = customer_languages
    
    # CSAT Analysis
    csat_tickets = user_tickets[user_tickets['has_csat'] & (user_tickets['csat_score'] > 0)]
    
    if len(csat_tickets) > 0:
        user_analysis['total_csat_responses'] = len(csat_tickets)
        user_analysis['overall_avg_csat'] = csat_tickets['csat_score'].mean()
        user_analysis['csat_response_rate'] = len(csat_tickets) / len(user_tickets) * 100
        
        # CSAT by language detection status
        csat_with_language = csat_tickets[csat_tickets['has_decagon_language'] == True]
        csat_without_language = csat_tickets[csat_tickets['has_decagon_language'] == False]
        
        if len(csat_with_language) > 0:
            user_analysis['avg_csat_with_language'] = csat_with_language['csat_score'].mean()
            user_analysis['csat_responses_with_language'] = len(csat_with_language)
        else:
            user_analysis['avg_csat_with_language'] = None
            user_analysis['csat_responses_with_language'] = 0
            
        if len(csat_without_language) > 0:
            user_analysis['avg_csat_without_language'] = csat_without_language['csat_score'].mean()
            user_analysis['csat_responses_without_language'] = len(csat_without_language)
        else:
            user_analysis['avg_csat_without_language'] = None
            user_analysis['csat_responses_without_language'] = 0
        
        # CSAT by deflection status
        csat_deflected = csat_tickets[csat_tickets['is_deflected'] == True]
        csat_not_deflected = csat_tickets[csat_tickets['is_deflected'] == False]
        
        if len(csat_deflected) > 0:
            user_analysis['avg_csat_deflected'] = csat_deflected['csat_score'].mean()
            user_analysis['csat_responses_deflected'] = len(csat_deflected)
        else:
            user_analysis['avg_csat_deflected'] = None
            user_analysis['csat_responses_deflected'] = 0
            
        if len(csat_not_deflected) > 0:
            user_analysis['avg_csat_not_deflected'] = csat_not_deflected['csat_score'].mean()
            user_analysis['csat_responses_not_deflected'] = len(csat_not_deflected)
        else:
            user_analysis['avg_csat_not_deflected'] = None
            user_analysis['csat_responses_not_deflected'] = 0
    else:
        # No CSAT data available
        user_analysis.update({
            'total_csat_responses': 0,
            'overall_avg_csat': None,
            'csat_response_rate': 0,
            'avg_csat_with_language': None,
            'csat_responses_with_language': 0,
            'avg_csat_without_language': None,
            'csat_responses_without_language': 0,
            'avg_csat_deflected': None,
            'csat_responses_deflected': 0,
            'avg_csat_not_deflected': None,
            'csat_responses_not_deflected': 0
        })
    
    return user_analysis, user_tickets

def create_individual_user_charts(user_analysis, user_tickets):
    """Create charts for individual user analysis"""
    
    if user_analysis is None:
        return None
    
    # Create 3x2 subplot layout to include CSAT analysis
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            'Language Detection Breakdown', 
            'Escalation Rate: Language Detected vs Not Detected',
            'CSAT by Language Detection',
            'CSAT by Deflection Status',
            'Tickets Over Time',
            'Detected Languages Distribution'
        ],
        specs=[
            [{"type": "pie"}, {"type": "bar"}],
            [{"type": "bar"}, {"type": "bar"}],
            [{"type": "scatter"}, {"type": "bar"}]
        ]
    )
    
    # Chart 1: Language detection breakdown (pie)
    detection_data = {
        'Language Detected': user_analysis['tickets_with_language'],
        'Language Not Detected': user_analysis['tickets_without_language']
    }
    
    fig.add_trace(
        go.Pie(labels=list(detection_data.keys()), values=list(detection_data.values()),
               name="Language Detection", showlegend=True,
               marker_colors=['lightgreen', 'lightcoral']),
        row=1, col=1
    )
    
    # Chart 2: Escalation rate comparison
    escalation_data = {
        'With Language': user_analysis['escalation_rate_with_language'],
        'Without Language': user_analysis['escalation_rate_without_language']
    }
    
    fig.add_trace(
        go.Bar(x=list(escalation_data.keys()), y=list(escalation_data.values()),
               name="Escalation Rate", showlegend=False,
               marker_color=['lightblue', 'orange']),
        row=1, col=2
    )
    
    # Chart 3: CSAT by Language Detection
    if user_analysis['total_csat_responses'] > 0:
        csat_lang_data = {}
        
        if user_analysis['avg_csat_with_language'] is not None:
            csat_lang_data['With Language'] = user_analysis['avg_csat_with_language']
        
        if user_analysis['avg_csat_without_language'] is not None:
            csat_lang_data['Without Language'] = user_analysis['avg_csat_without_language']
        
        if csat_lang_data:
            fig.add_trace(
                go.Bar(x=list(csat_lang_data.keys()), y=list(csat_lang_data.values()),
                       name="CSAT by Language", showlegend=False,
                       marker_color=['lightgreen', 'lightcoral']),
                row=2, col=1
            )
        else:
            fig.add_annotation(
                text="Insufficient CSAT data by language",
                xref="x3", yref="y3",
                x=0.5, y=0.5, showarrow=False,
                row=2, col=1
            )
    else:
        fig.add_annotation(
            text="No CSAT data available",
            xref="x3", yref="y3",
            x=0.5, y=0.5, showarrow=False,
            row=2, col=1
        )
    
    # Chart 4: CSAT by Deflection Status
    if user_analysis['total_csat_responses'] > 0:
        csat_deflection_data = {}
        
        if user_analysis['avg_csat_deflected'] is not None:
            csat_deflection_data['Deflected'] = user_analysis['avg_csat_deflected']
        
        if user_analysis['avg_csat_not_deflected'] is not None:
            csat_deflection_data['Not Deflected'] = user_analysis['avg_csat_not_deflected']
        
        if csat_deflection_data:
            fig.add_trace(
                go.Bar(x=list(csat_deflection_data.keys()), y=list(csat_deflection_data.values()),
                       name="CSAT by Deflection", showlegend=False,
                       marker_color=['lightblue', 'orange']),
                row=2, col=2
            )
        else:
            fig.add_annotation(
                text="Insufficient CSAT data by deflection",
                xref="x4", yref="y4",
                x=0.5, y=0.5, showarrow=False,
                row=2, col=2
            )
    else:
        fig.add_annotation(
            text="No CSAT data available",
            xref="x4", yref="y4",
            x=0.5, y=0.5, showarrow=False,
            row=2, col=2
        )
    
    # Chart 5: Tickets over time
    daily_tickets = user_tickets.groupby(user_tickets['created_at'].dt.date).size().reset_index()
    daily_tickets.columns = ['date', 'ticket_count']
    
    fig.add_trace(
        go.Scatter(x=daily_tickets['date'], y=daily_tickets['ticket_count'],
                  mode='lines+markers', name='Daily Tickets', showlegend=False,
                  line=dict(color='blue')),
        row=3, col=1
    )
    
    # Chart 6: Detected languages distribution
    if user_analysis['detected_languages']:
        languages = list(user_analysis['detected_languages'].keys())
        counts = list(user_analysis['detected_languages'].values())
        
        fig.add_trace(
            go.Bar(x=languages, y=counts,
                   name="Detected Languages", showlegend=False,
                   marker_color='lightgreen'),
            row=3, col=2
        )
    else:
        # Show empty chart with message
        fig.add_annotation(
            text="No languages detected",
            xref="x6", yref="y6",
            x=0.5, y=0.5, showarrow=False,
            row=3, col=2
        )
    
    fig.update_layout(height=800, title_text=f"Individual User Analysis: {user_analysis['user_id']}")
    return fig

def create_correlation_heatmap(df, feature_cols):
    """Create correlation heatmap between features and deflection"""
    # Create correlation matrix
    correlation_data = []
    deflection_numeric = df['is_deflected'].astype(int)
    
    # Add feature flag correlations
    for feature in feature_cols:
        if feature in df.columns:
            try:
                # Convert boolean to numeric if needed
                if df[feature].dtype == 'bool':
                    feature_numeric = df[feature].astype(int)
                elif df[feature].dtype == 'object':
                    # Skip non-numeric features for now
                    continue
                else:
                    feature_numeric = df[feature]
                
                corr = feature_numeric.corr(deflection_numeric)
                
                if not np.isnan(corr):
                    correlation_data.append({
                        'feature': feature,
                        'correlation': corr,
                        'category': 'Feature Flag'
                    })
            except:
                continue
    
    # Add language correlations
    try:
        # Get top languages by volume
        top_languages = df['language_category'].value_counts().head(10).index.tolist()
        
        for language in top_languages:
            # Create binary indicator for this language
            language_indicator = (df['language_category'] == language).astype(int)
            corr = language_indicator.corr(deflection_numeric)
            
            if not np.isnan(corr):
                correlation_data.append({
                    'feature': f'Language: {language}',
                    'correlation': corr,
                    'category': 'Language'
                })
    except:
        pass
    
    # Add platform correlations
    try:
        platforms = df['platform'].value_counts().index.tolist()
        for platform in platforms:
            if len(platforms) > 1:  # Only if there are multiple platforms
                platform_indicator = (df['platform'] == platform).astype(int)
                corr = platform_indicator.corr(deflection_numeric)
                
                if not np.isnan(corr):
                    correlation_data.append({
                        'feature': f'Platform: {platform}',
                        'correlation': corr,
                        'category': 'Platform'
                    })
    except:
        pass
    
    # Add CSAT correlation if available
    try:
        csat_df = df[df['has_csat'] & (df['csat_score'] > 0)]
        if len(csat_df) > 10:  # Minimum threshold
            csat_corr = csat_df['csat_score'].corr(csat_df['is_deflected'].astype(int))
            if not np.isnan(csat_corr):
                correlation_data.append({
                    'feature': 'CSAT Score',
                    'correlation': csat_corr,
                    'category': 'CSAT'
                })
        
        # CSAT availability correlation
        has_csat_indicator = df['has_csat'].astype(int)
        csat_avail_corr = has_csat_indicator.corr(deflection_numeric)
        if not np.isnan(csat_avail_corr):
            correlation_data.append({
                'feature': 'Has CSAT',
                'correlation': csat_avail_corr,
                'category': 'CSAT'
            })
    except:
        pass
    
    if correlation_data:
        corr_df = pd.DataFrame(correlation_data)
        
        # Sort by absolute correlation value
        corr_df['abs_correlation'] = abs(corr_df['correlation'])
        corr_df = corr_df.sort_values('abs_correlation', ascending=True)
        
        fig = px.bar(corr_df, x='correlation', y='feature', 
                    title='Feature Correlation with Deflection Rate',
                    color='category',
                    orientation='h',
                    hover_data=['correlation'],
                    labels={'correlation': 'Correlation with Deflection Rate'})
        
        # Add vertical line at 0
        fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
        
        fig.update_layout(height=max(400, len(corr_df) * 25), 
                         xaxis_title="Correlation Coefficient",
                         yaxis_title="Features")
        return fig
    else:
        return None

def main():
    st.title("🎯 Interactive Ticket Deflection Analysis Dashboard")
    st.markdown("---")
    
    # Load data
    with st.spinner("Loading data..."):
        df, feature_cols = load_data()
    
    if df is None:
        st.error("Failed to load data. Please check if 'Case Study Dataset.csv' is in the current directory.")
        return
    
    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    
    # Date range filter
    min_date = df['date'].min()
    max_date = df['date'].max()
    
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    if len(date_range) == 2:
        start_date, end_date = date_range
        df_filtered = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
    else:
        df_filtered = df
    
    # Language filters - separated by type
    st.sidebar.subheader("🗣️ Language Filters")
    
    # Decagon Language filter (extracted from messages)
    decagon_languages = ['All'] + sorted(df_filtered['decagon_language'].unique().tolist())
    selected_decagon_lang = st.sidebar.selectbox(
        "🤖 Decagon Language (extracted from messages)", 
        decagon_languages,
        help="Language that Decagon extracted from the user's messages"
    )
    
    if selected_decagon_lang != 'All':
        df_filtered = df_filtered[df_filtered['decagon_language'] == selected_decagon_lang]
    
    # Customer Language filter (expected by customer)
    customer_languages = ['All'] + sorted(df_filtered['customer_language'].unique().tolist())
    selected_customer_lang = st.sidebar.selectbox(
        "👤 Customer Expected Language", 
        customer_languages,
        help="Language that the customer believes the user will be typing in"
    )
    
    if selected_customer_lang != 'All':
        df_filtered = df_filtered[df_filtered['customer_language'] == selected_customer_lang]
    
    # Platform filter
    platforms = ['All'] + sorted(df_filtered['platform'].unique().tolist())
    selected_platform = st.sidebar.selectbox("Platform", platforms)
    
    if selected_platform != 'All':
        df_filtered = df_filtered[df_filtered['platform'] == selected_platform]
    
    # Feature flag filters
    st.sidebar.subheader("Feature Flags")
    feature_filters = {}
    
    for feature in feature_cols:
        if feature in df_filtered.columns:
            unique_values = df_filtered[feature].unique()
            if len(unique_values) <= 10:  # Only show if reasonable number of options
                options = ['All'] + [str(v) for v in unique_values if pd.notna(v)]
                selected = st.sidebar.selectbox(f"{feature}", options, key=feature)
                if selected != 'All':
                    feature_filters[feature] = selected
    
    # Apply feature filters
    for feature, value in feature_filters.items():
        if value == 'True':
            df_filtered = df_filtered[df_filtered[feature] == True]
        elif value == 'False':
            df_filtered = df_filtered[df_filtered[feature] == False]
        elif value != 'All':
            df_filtered = df_filtered[df_filtered[feature] == value]
    
    # CSAT filter
    csat_filter = st.sidebar.radio("CSAT", ['All', 'Has CSAT', 'No CSAT'])
    if csat_filter == 'Has CSAT':
        df_filtered = df_filtered[df_filtered['has_csat'] == True]
    elif csat_filter == 'No CSAT':
        df_filtered = df_filtered[df_filtered['has_csat'] == False]
    
    # Sandbox filter
    st.sidebar.subheader("🧪 Environment Filter")
    sandbox_filter = st.sidebar.radio(
        "Sandbox Users",
        ['Include All Users', 'Exclude Sandbox Users', 'Only Sandbox Users'],
        help="Filter based on sandbox environment usage"
    )
    
    if sandbox_filter == 'Exclude Sandbox Users':
        df_filtered = df_filtered[df_filtered['sandbox'] != True]
    elif sandbox_filter == 'Only Sandbox Users':
        df_filtered = df_filtered[df_filtered['sandbox'] == True]
    
    # Main dashboard
    if len(df_filtered) == 0:
        st.warning("No data matches the selected filters.")
        return
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_tickets = len(df_filtered)
    deflected_tickets = df_filtered['is_deflected'].sum()
    deflection_rate = (deflected_tickets / total_tickets * 100) if total_tickets > 0 else 0
    
    with col1:
        st.metric("Total Tickets", f"{total_tickets:,}")
    
    with col2:
        st.metric("Deflected Tickets", f"{deflected_tickets:,}")
    
    with col3:
        st.metric("Deflection Rate", f"{deflection_rate:.1f}%")
    
    with col4:
        date_span = (df_filtered['date'].max() - df_filtered['date'].min()).days
        st.metric("Date Range", f"{date_span} days")
    
    st.markdown("---")
    
    # Chart selection
    chart_type = st.selectbox(
        "Select Analysis Type",
        ["Time Series Analysis", "Decagon Language Analysis", "Customer Language Analysis", 
         "Language Agreement Analysis", "User Behavior Analysis", "Platform Analysis", 
         "Feature Flags Analysis", "CSAT Analysis", "CSAT Trends", "Correlation Analysis"]
    )
    
    if chart_type == "Time Series Analysis":
        st.subheader("📈 Deflection Rate Over Time")
        
        color_option = st.selectbox(
            "Color by (optional)", 
            ['None', 'decagon_language', 'customer_language', 'language_agreement', 'platform', 'has_csat'] + feature_cols
        )
        
        color_by = None if color_option == 'None' else color_option
        
        if len(df_filtered) > 0:
            fig = create_time_series_chart(df_filtered, color_by)
            st.plotly_chart(fig, use_container_width=True)
            
            # Additional volume chart
            daily_stats = calculate_deflection_stats(df_filtered, 'date')
            fig_volume = px.bar(daily_stats, x='date', y='total_tickets',
                               title='Daily Ticket Volume',
                               labels={'total_tickets': 'Number of Tickets'})
            fig_volume.update_layout(height=300)
            st.plotly_chart(fig_volume, use_container_width=True)
        
    elif chart_type == "Decagon Language Analysis":
        st.subheader("🤖 Decagon Language Analysis")
        st.info("**Decagon Language**: Language extracted from user's messages by Decagon AI")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Decagon language deflection rates
            decagon_stats = calculate_deflection_stats(df_filtered, 'decagon_language')
            decagon_stats = decagon_stats[decagon_stats['total_tickets'] >= 10]  # Filter small samples
            
            fig = px.bar(decagon_stats, x='decagon_language', y='deflection_rate',
                        title='Deflection Rate by Decagon-Detected Language',
                        hover_data=['total_tickets'],
                        labels={'deflection_rate': 'Deflection Rate (%)', 'decagon_language': 'Decagon Language'},
                        color='deflection_rate', color_continuous_scale='RdYlBu_r')
            fig.update_xaxes(tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Decagon language volume
            fig_vol = px.pie(decagon_stats, values='total_tickets', names='decagon_language',
                            title='Ticket Volume by Decagon-Detected Language')
            st.plotly_chart(fig_vol, use_container_width=True)
        
        # Detection rate metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            detection_rate = (df_filtered['has_decagon_language'].sum() / len(df_filtered) * 100)
            st.metric("Decagon Detection Rate", f"{detection_rate:.1f}%")
        
        with col2:
            detected_tickets = df_filtered['has_decagon_language'].sum()
            st.metric("Tickets with Language Detected", f"{detected_tickets:,}")
        
        with col3:
            avg_deflection_detected = df_filtered[df_filtered['has_decagon_language']]['is_deflected'].mean() * 100
            st.metric("Deflection Rate (Detected)", f"{avg_deflection_detected:.1f}%")
        
        # Time series by Decagon language
        if st.checkbox("Show Decagon Language Trends Over Time"):
            fig_trend = create_time_series_chart(df_filtered, 'decagon_language', 
                                               "Deflection Rate by Decagon Language Over Time")
            st.plotly_chart(fig_trend, use_container_width=True)
            
        # Language detection accuracy over time
        if st.checkbox("Show Decagon Detection Rate Over Time"):
            daily_detection = df_filtered.groupby('date')['has_decagon_language'].mean().reset_index()
            daily_detection['detection_rate'] = daily_detection['has_decagon_language'] * 100
            
            fig_detection = px.line(daily_detection, x='date', y='detection_rate',
                                  title='Decagon Language Detection Rate Over Time',
                                  labels={'detection_rate': 'Detection Rate (%)'})
            st.plotly_chart(fig_detection, use_container_width=True)
    
    elif chart_type == "Customer Language Analysis":
        st.subheader("👤 Customer Expected Language Analysis")
        st.info("**Customer Language**: Language that the customer believes the user will be typing in")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Customer language deflection rates
            customer_stats = calculate_deflection_stats(df_filtered, 'customer_language')
            customer_stats = customer_stats[customer_stats['total_tickets'] >= 10]  # Filter small samples
            
            fig = px.bar(customer_stats, x='customer_language', y='deflection_rate',
                        title='Deflection Rate by Customer Expected Language',
                        hover_data=['total_tickets'],
                        labels={'deflection_rate': 'Deflection Rate (%)', 'customer_language': 'Customer Language'},
                        color='deflection_rate', color_continuous_scale='RdYlBu_r')
            fig.update_xaxes(tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Customer language volume
            fig_vol = px.pie(customer_stats, values='total_tickets', names='customer_language',
                            title='Ticket Volume by Customer Expected Language')
            st.plotly_chart(fig_vol, use_container_width=True)
        
        # Customer language specification rate metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            specification_rate = (df_filtered['has_customer_language'].sum() / len(df_filtered) * 100)
            st.metric("Customer Specification Rate", f"{specification_rate:.1f}%")
        
        with col2:
            specified_tickets = df_filtered['has_customer_language'].sum()
            st.metric("Tickets with Language Specified", f"{specified_tickets:,}")
        
        with col3:
            avg_deflection_specified = df_filtered[df_filtered['has_customer_language']]['is_deflected'].mean() * 100
            st.metric("Deflection Rate (Specified)", f"{avg_deflection_specified:.1f}%")
        
        # Time series by Customer language
        if st.checkbox("Show Customer Language Trends Over Time"):
            fig_trend = create_time_series_chart(df_filtered, 'customer_language', 
                                               "Deflection Rate by Customer Language Over Time")
            st.plotly_chart(fig_trend, use_container_width=True)
            
        # Customer language specification over time
        if st.checkbox("Show Customer Language Specification Rate Over Time"):
            daily_specification = df_filtered.groupby('date')['has_customer_language'].mean().reset_index()
            daily_specification['specification_rate'] = daily_specification['has_customer_language'] * 100
            
            fig_specification = px.line(daily_specification, x='date', y='specification_rate',
                                      title='Customer Language Specification Rate Over Time',
                                      labels={'specification_rate': 'Specification Rate (%)'})
            st.plotly_chart(fig_specification, use_container_width=True)
    
    elif chart_type == "User Behavior Analysis":
        st.subheader("👥 User Behavior Analysis")
        st.info("**Focus**: Individual user analysis with language detection and escalation patterns")
        
        # Get user list
        with st.spinner("Loading user data..."):
            user_counts = get_user_list(df_filtered)
        
        if user_counts is None:
            st.warning("No user data available (missing userId information)")
        else:
            # Show overall user statistics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_users = len(user_counts)
                st.metric("👥 Total Users", f"{total_users:,}")
            
            with col2:
                repeat_users = len(user_counts[user_counts['ticket_count'] > 1])
                st.metric("🔄 Repeat Users", f"{repeat_users:,}")
            
            with col3:
                repeat_percentage = (repeat_users / total_users * 100) if total_users > 0 else 0
                st.metric("📊 Repeat User %", f"{repeat_percentage:.1f}%")
            
            with col4:
                max_tickets = user_counts['ticket_count'].max()
                st.metric("📈 Max Tickets/User", f"{max_tickets:,}")
            
            st.markdown("---")
            
            # User selection dropdown
            st.subheader("🔍 Individual User Analysis")
            
            # Create user options with ticket counts for the dropdown
            user_options = ['Select a user...'] + [
                f"{row['userId']} ({row['ticket_count']} tickets)" 
                for _, row in user_counts.head(100).iterrows()  # Show top 100 users
            ]
            
            selected_user_option = st.selectbox(
                "Select User ID to analyze:",
                user_options,
                help="Select a user to see their detailed ticket patterns, language detection, and escalation analysis"
            )
            
            if selected_user_option != 'Select a user...':
                # Extract user ID from the selection
                selected_user_id = selected_user_option.split(' (')[0]
                
                # Analyze the selected user
                with st.spinner(f"Analyzing user {selected_user_id}..."):
                    result = analyze_individual_user(df_filtered, selected_user_id)
                
                if result is not None:
                    user_analysis, user_tickets = result
                    
                    # Display key metrics for the selected user
                    st.subheader(f"📊 User {selected_user_id} - Overview")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("🎫 Total Tickets", f"{user_analysis['total_tickets']:,}")
                    
                    with col2:
                        st.metric("📅 Date Range", user_analysis['date_range'])
                    
                    with col3:
                        st.metric("⏱️ Days Active", f"{user_analysis['days_active']}")
                    
                    with col4:
                        st.metric("✅ Deflection Rate", f"{user_analysis['deflection_rate']:.1f}%")
                    
                    # Language Detection Analysis
                    st.subheader("🤖 Language Detection Analysis")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("🗣️ Language Detected", 
                                f"{user_analysis['tickets_with_language']} tickets")
                    
                    with col2:
                        st.metric("❌ Language Not Detected", 
                                f"{user_analysis['tickets_without_language']} tickets")
                    
                    with col3:
                        st.metric("📊 Detection Rate", 
                                f"{user_analysis['language_detection_rate']:.1f}%")
                    
                    # Escalation Analysis
                    st.subheader("🚨 Escalation Analysis")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("📈 Overall Escalation Rate", 
                                f"{user_analysis['overall_escalation_rate']:.1f}%")
                    
                    with col2:
                        escalation_with = user_analysis['escalation_rate_with_language']
                        st.metric("🤖 Escalation Rate (Language Detected)", 
                                f"{escalation_with:.1f}%")
                    
                    with col3:
                        escalation_without = user_analysis['escalation_rate_without_language']
                        st.metric("❌ Escalation Rate (No Language)", 
                                f"{escalation_without:.1f}%")
                    
                    # Key insight about language detection impact
                    if user_analysis['tickets_with_language'] > 0 and user_analysis['tickets_without_language'] > 0:
                        escalation_diff = escalation_without - escalation_with
                        if escalation_diff > 10:
                            st.success(f"✅ **Insight**: This user escalates {escalation_diff:.1f}% more when language is NOT detected")
                        elif escalation_diff < -10:
                            st.info(f"🤔 **Insight**: This user escalates {abs(escalation_diff):.1f}% more when language IS detected")
                        else:
                            st.info("📊 **Insight**: Language detection doesn't significantly impact escalation for this user")
                    
                    # CSAT Analysis Section
                    st.subheader("⭐ CSAT Analysis")
                    
                    if user_analysis['total_csat_responses'] > 0:
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("📊 CSAT Responses", 
                                    f"{user_analysis['total_csat_responses']}")
                        
                        with col2:
                            overall_csat = user_analysis['overall_avg_csat']
                            st.metric("⭐ Overall Avg CSAT", 
                                    f"{overall_csat:.2f}" if overall_csat else "N/A")
                        
                        with col3:
                            response_rate = user_analysis['csat_response_rate']
                            st.metric("📈 CSAT Response Rate", 
                                    f"{response_rate:.1f}%")
                        
                        # CSAT by Language Detection
                        st.subheader("🤖 CSAT by Language Detection")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            csat_with_lang = user_analysis['avg_csat_with_language']
                            responses_with = user_analysis['csat_responses_with_language']
                            if csat_with_lang is not None:
                                st.metric("🗣️ CSAT (Language Detected)", 
                                        f"{csat_with_lang:.2f} ({responses_with} responses)")
                            else:
                                st.metric("🗣️ CSAT (Language Detected)", "No data")
                        
                        with col2:
                            csat_without_lang = user_analysis['avg_csat_without_language']
                            responses_without = user_analysis['csat_responses_without_language']
                            if csat_without_lang is not None:
                                st.metric("❌ CSAT (No Language)", 
                                        f"{csat_without_lang:.2f} ({responses_without} responses)")
                            else:
                                st.metric("❌ CSAT (No Language)", "No data")
                        
                        # CSAT by Deflection Status
                        st.subheader("🎯 CSAT by Deflection Status")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            csat_deflected = user_analysis['avg_csat_deflected']
                            responses_deflected = user_analysis['csat_responses_deflected']
                            if csat_deflected is not None:
                                st.metric("✅ CSAT (Deflected)", 
                                        f"{csat_deflected:.2f} ({responses_deflected} responses)")
                            else:
                                st.metric("✅ CSAT (Deflected)", "No data")
                        
                        with col2:
                            csat_not_deflected = user_analysis['avg_csat_not_deflected']
                            responses_not_deflected = user_analysis['csat_responses_not_deflected']
                            if csat_not_deflected is not None:
                                st.metric("🚨 CSAT (Not Deflected)", 
                                        f"{csat_not_deflected:.2f} ({responses_not_deflected} responses)")
                            else:
                                st.metric("🚨 CSAT (Not Deflected)", "No data")
                        
                        # CSAT Insights
                        if (csat_with_lang is not None and csat_without_lang is not None and 
                            responses_with > 0 and responses_without > 0):
                            csat_lang_diff = csat_with_lang - csat_without_lang
                            if abs(csat_lang_diff) >= 0.5:
                                if csat_lang_diff > 0:
                                    st.success(f"✅ **CSAT Insight**: This user rates {csat_lang_diff:.2f} points higher when language is detected")
                                else:
                                    st.warning(f"⚠️ **CSAT Insight**: This user rates {abs(csat_lang_diff):.2f} points lower when language is detected")
                        
                        if (csat_deflected is not None and csat_not_deflected is not None and 
                            responses_deflected > 0 and responses_not_deflected > 0):
                            csat_deflection_diff = csat_deflected - csat_not_deflected
                            if abs(csat_deflection_diff) >= 0.5:
                                if csat_deflection_diff > 0:
                                    st.success(f"✅ **CSAT Insight**: This user rates {csat_deflection_diff:.2f} points higher for deflected tickets")
                                else:
                                    st.info(f"📊 **CSAT Insight**: This user rates {abs(csat_deflection_diff):.2f} points lower for deflected tickets")
                    
                    else:
                        st.info("No CSAT data available for this user")
                    
                    # Charts for individual user
                    fig_individual = create_individual_user_charts(user_analysis, user_tickets)
                    if fig_individual:
                        st.plotly_chart(fig_individual, use_container_width=True)
                    
                    # Language breakdown
                    if user_analysis['detected_languages']:
                        st.subheader("🗣️ Detected Languages Breakdown")
                        
                        lang_df = pd.DataFrame(list(user_analysis['detected_languages'].items()), 
                                             columns=['Language', 'Ticket Count'])
                        lang_df = lang_df.sort_values('Ticket Count', ascending=False)
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.dataframe(lang_df, use_container_width=True)
                        
                        with col2:
                            if user_analysis['customer_languages']:
                                customer_df = pd.DataFrame(list(user_analysis['customer_languages'].items()), 
                                                         columns=['Customer Language', 'Ticket Count'])
                                customer_df = customer_df.sort_values('Ticket Count', ascending=False)
                                st.write("**Customer Expected Languages:**")
                                st.dataframe(customer_df, use_container_width=True)
                            else:
                                st.info("No customer language specifications for this user")
                
                else:
                    st.error(f"Could not find data for user {selected_user_id}")
            
            else:
                st.info("👆 Select a user from the dropdown above to see their detailed analysis")
                
                # Show top users by ticket count
                st.subheader("🏆 Top Users by Ticket Count")
                
                display_df = user_counts.head(20).copy()
                display_df.columns = ['User ID', 'Total Tickets']
                
                st.dataframe(display_df, use_container_width=True)
    
    elif chart_type == "Platform Analysis":
        st.subheader("📱 Platform Analysis")
        
        fig = create_volume_deflection_chart(df_filtered, 'platform', 
                                           "Platform: Volume vs Deflection Rate")
        st.plotly_chart(fig, use_container_width=True)
        
        if st.checkbox("Show Platform Trends Over Time"):
            fig_trend = create_time_series_chart(df_filtered, 'platform',
                                               "Deflection Rate by Platform Over Time")
            st.plotly_chart(fig_trend, use_container_width=True)
    
    elif chart_type == "Feature Flags Analysis":
        st.subheader("🚩 Feature Flags Analysis")
        
        selected_feature = st.selectbox("Select Feature Flag", feature_cols)
        
        if selected_feature in df_filtered.columns:
            fig = create_volume_deflection_chart(df_filtered, selected_feature,
                                               f"{selected_feature}: Volume vs Deflection Rate")
            st.plotly_chart(fig, use_container_width=True)
            
            # Show statistics table
            feature_stats = calculate_deflection_stats(df_filtered, selected_feature)
            st.dataframe(feature_stats, use_container_width=True)
    
    elif chart_type == "CSAT Analysis":
        st.subheader("⭐ CSAT Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # CSAT presence analysis
            csat_stats = calculate_deflection_stats(df_filtered, 'has_csat')
            
            fig = px.bar(csat_stats, x='has_csat', y='deflection_rate',
                        title='Deflection Rate: CSAT vs No CSAT',
                        hover_data=['total_tickets'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # CSAT score analysis (if available)
            csat_df = df_filtered[df_filtered['has_csat'] & (df_filtered['csat_score'] > 0)]
            
            if len(csat_df) > 0:
                score_stats = calculate_deflection_stats(csat_df, 'csat_score')
                
                fig = px.scatter(score_stats, x='csat_score', y='deflection_rate',
                               size='total_tickets', 
                               title='Deflection Rate by CSAT Score',
                               hover_data=['total_tickets'])
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No CSAT score data available in filtered dataset")
    
    elif chart_type == "CSAT Trends":
        st.subheader("⭐ CSAT Trends Analysis")
        
        # Check if there's CSAT data
        csat_data_available = len(df_filtered[df_filtered['has_csat'] & (df_filtered['csat_score'] > 0)]) > 0
        
        if not csat_data_available:
            st.warning("No CSAT score data available in the filtered dataset.")
        else:
            # First row: CSAT over time and deflection comparison
            col1, col2 = st.columns(2)
            
            with col1:
                # CSAT over time
                fig_csat_time = create_csat_time_series_chart(df_filtered)
                if fig_csat_time:
                    st.plotly_chart(fig_csat_time, use_container_width=True)
                else:
                    st.info("Insufficient CSAT data for time series analysis")
            
            with col2:
                # CSAT by deflection status
                fig_csat_deflection = create_csat_by_deflection_chart(df_filtered)
                if fig_csat_deflection:
                    st.plotly_chart(fig_csat_deflection, use_container_width=True)
                else:
                    st.info("Insufficient CSAT data for deflection analysis")
            
            # Second row: Language analysis and deflection trends over time
            col1, col2 = st.columns(2)
            
            with col1:
                # CSAT by language
                fig_csat_lang = create_csat_by_language_chart(df_filtered)
                if fig_csat_lang:
                    st.plotly_chart(fig_csat_lang, use_container_width=True)
                else:
                    st.info("Insufficient CSAT data for language analysis")
            
            with col2:
                # CSAT deflection trends over time
                fig_csat_deflection_time = create_csat_deflection_time_series(df_filtered)
                if fig_csat_deflection_time:
                    st.plotly_chart(fig_csat_deflection_time, use_container_width=True)
                else:
                    st.info("Insufficient CSAT data for deflection time series")
            
            # CSAT statistics table
            st.subheader("📊 CSAT Statistics Summary")
            
            # Overall CSAT stats
            csat_df = df_filtered[df_filtered['has_csat'] & (df_filtered['csat_score'] > 0)]
            if len(csat_df) > 0:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    avg_csat = csat_df['csat_score'].mean()
                    st.metric("Average CSAT", f"{avg_csat:.2f}")
                
                with col2:
                    csat_responses = len(csat_df)
                    st.metric("CSAT Responses", f"{csat_responses:,}")
                
                with col3:
                    response_rate = (len(csat_df) / len(df_filtered) * 100)
                    st.metric("Response Rate", f"{response_rate:.1f}%")
                
                with col4:
                    csat_std = csat_df['csat_score'].std()
                    st.metric("CSAT Std Dev", f"{csat_std:.2f}")
                
                # Deflection CSAT comparison metrics
                st.subheader("🎯 CSAT by Deflection Status")
                
                deflected_csat = csat_df[csat_df['is_deflected'] == True]
                not_deflected_csat = csat_df[csat_df['is_deflected'] == False]
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    if len(deflected_csat) > 0:
                        avg_deflected_csat = deflected_csat['csat_score'].mean()
                        st.metric("✅ CSAT (Deflected)", f"{avg_deflected_csat:.2f}")
                    else:
                        st.metric("✅ CSAT (Deflected)", "No data")
                
                with col2:
                    if len(not_deflected_csat) > 0:
                        avg_not_deflected_csat = not_deflected_csat['csat_score'].mean()
                        st.metric("🚨 CSAT (Not Deflected)", f"{avg_not_deflected_csat:.2f}")
                    else:
                        st.metric("🚨 CSAT (Not Deflected)", "No data")
                
                with col3:
                    st.metric("✅ Deflected Responses", f"{len(deflected_csat):,}")
                
                with col4:
                    st.metric("🚨 Not Deflected Responses", f"{len(not_deflected_csat):,}")
                
                # Calculate and display the difference
                if len(deflected_csat) > 0 and len(not_deflected_csat) > 0:
                    csat_difference = avg_deflected_csat - avg_not_deflected_csat
                    
                    if abs(csat_difference) >= 0.1:
                        if csat_difference > 0:
                            st.success(f"✅ **Key Insight**: Deflected tickets have {csat_difference:.2f} points higher CSAT on average")
                        else:
                            st.warning(f"⚠️ **Key Insight**: Deflected tickets have {abs(csat_difference):.2f} points lower CSAT on average")
                    else:
                        st.info("📊 **Key Insight**: CSAT scores are similar between deflected and not deflected tickets")
                else:
                    st.info("Insufficient data to compare CSAT between deflected and not deflected tickets")
                
                # Detailed CSAT stats by language
                if st.checkbox("Show Detailed CSAT Stats by Language"):
                    csat_lang_stats = calculate_csat_stats(df_filtered, 'language_category')
                    if len(csat_lang_stats) > 0:
                        csat_lang_stats = csat_lang_stats[csat_lang_stats['csat_responses'] >= 3]
                        st.dataframe(csat_lang_stats.sort_values('avg_csat', ascending=False), 
                                   use_container_width=True)
                    else:
                        st.info("No language-specific CSAT data available")
    
    elif chart_type == "Language Agreement Analysis":
        st.subheader("🔍 Language Agreement Analysis: Decagon vs Customer")
        
        st.info("**Comparison**: Decagon-detected language vs Customer-expected language")
        
        # Show overall statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            decagon_coverage = (df_filtered['has_decagon_language'].sum() / len(df_filtered) * 100)
            st.metric("🤖 Decagon Detection Rate", f"{decagon_coverage:.1f}%")
        
        with col2:
            customer_coverage = (df_filtered['has_customer_language'].sum() / len(df_filtered) * 100)
            st.metric("👤 Customer Specification Rate", f"{customer_coverage:.1f}%")
        
        with col3:
            both_available = ((df_filtered['has_decagon_language'] & df_filtered['has_customer_language']).sum() / len(df_filtered) * 100)
            st.metric("📊 Both Available", f"{both_available:.1f}%")
        
        with col4:
            agreement_rate = ((df_filtered['language_agreement'].isin(['Exact Match', 'Partial Match'])).sum() / len(df_filtered) * 100)
            st.metric("✅ Agreement Rate", f"{agreement_rate:.1f}%")
        
        # Main comparison chart
        fig_comparison = create_language_comparison_charts(df_filtered)
        st.plotly_chart(fig_comparison, use_container_width=True)
        
        # Language agreement breakdown
        st.subheader("📊 Language Agreement Breakdown")
        agreement_stats = calculate_deflection_stats(df_filtered, 'language_agreement')
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Agreement distribution
            fig_agreement = px.bar(agreement_stats, x='language_agreement', y='total_tickets',
                                 title='Ticket Volume by Agreement Type',
                                 labels={'total_tickets': 'Number of Tickets'})
            fig_agreement.update_xaxes(tickangle=-45)
            st.plotly_chart(fig_agreement, use_container_width=True)
        
        with col2:
            # Deflection rate by agreement
            fig_deflection = px.bar(agreement_stats, x='language_agreement', y='deflection_rate',
                                  title='Deflection Rate by Agreement Type',
                                  color='deflection_rate', color_continuous_scale='RdYlBu_r',
                                  labels={'deflection_rate': 'Deflection Rate (%)'})
            fig_deflection.update_xaxes(tickangle=-45)
            st.plotly_chart(fig_deflection, use_container_width=True)
        
        # Language mismatch analysis
        if st.checkbox("Show Language Mismatch Details"):
            st.subheader("🔍 Language Mismatch Analysis")
            
            mismatch_table = create_language_mismatch_table(df_filtered)
            if mismatch_table is not None and len(mismatch_table) > 0:
                st.write(f"Found {len(mismatch_table)} different mismatch patterns:")
                
                # Add column names for clarity
                mismatch_display = mismatch_table.copy()
                mismatch_display.columns = ['Decagon Language', 'Customer Language', 'Total Tickets', 
                                          'Deflected Tickets', 'Deflection Rate (%)']
                
                st.dataframe(mismatch_display, use_container_width=True)
                
                # Summary insights
                total_mismatches = mismatch_table['total_tickets'].sum()
                avg_deflection_mismatch = (mismatch_table['deflected_tickets'].sum() / total_mismatches * 100)
                
                st.info(f"""
                **Mismatch Insights:**
                - Total mismatched tickets: {total_mismatches:,}
                - Average deflection rate for mismatches: {avg_deflection_mismatch:.1f}%
                - Most common mismatch: {mismatch_table.iloc[0]['decagon_language']} ↔ {mismatch_table.iloc[0]['customer_language']} ({mismatch_table.iloc[0]['total_tickets']:,} tickets)
                """)
            else:
                st.info("No language mismatches found in the filtered data.")
        
        # Language detection accuracy over time
        if st.checkbox("Show Language Detection Trends Over Time"):
            st.subheader("📈 Language Detection Coverage Over Time")
            
            daily_lang_coverage = df_filtered.groupby('date').agg({
                'has_decagon_language': 'mean',
                'has_customer_language': 'mean',
                'language_agreement': lambda x: (x.isin(['Exact Match', 'Partial Match'])).mean()
            }).reset_index()
            
            daily_lang_coverage['decagon_pct'] = daily_lang_coverage['has_decagon_language'] * 100
            daily_lang_coverage['customer_pct'] = daily_lang_coverage['has_customer_language'] * 100
            daily_lang_coverage['agreement_pct'] = daily_lang_coverage['language_agreement'] * 100
            
            fig_trends = go.Figure()
            
            fig_trends.add_trace(go.Scatter(
                x=daily_lang_coverage['date'], y=daily_lang_coverage['decagon_pct'],
                mode='lines+markers', name='Decagon Detection %',
                line=dict(color='blue')
            ))
            
            fig_trends.add_trace(go.Scatter(
                x=daily_lang_coverage['date'], y=daily_lang_coverage['customer_pct'],
                mode='lines+markers', name='Customer Specification %',
                line=dict(color='orange')
            ))
            
            fig_trends.add_trace(go.Scatter(
                x=daily_lang_coverage['date'], y=daily_lang_coverage['agreement_pct'],
                mode='lines+markers', name='Agreement Rate %',
                line=dict(color='green')
            ))
            
            fig_trends.update_layout(
                title='Language Detection Coverage Over Time',
                xaxis_title='Date',
                yaxis_title='Coverage Percentage',
                height=500
            )
            
            st.plotly_chart(fig_trends, use_container_width=True)
    
    elif chart_type == "Correlation Analysis":
        st.subheader("🔗 Correlation Analysis")
        
        fig = create_correlation_heatmap(df_filtered, feature_cols)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numeric correlations available")
        
        # Feature importance table
        st.subheader("Feature Statistics")
        
        feature_stats = []
        for feature in feature_cols:
            if feature in df_filtered.columns:
                try:
                    stats = calculate_deflection_stats(df_filtered, feature)
                    for _, row in stats.iterrows():
                        feature_stats.append({
                            'Feature': feature,
                            'Value': row[feature],
                            'Total Tickets': row['total_tickets'],
                            'Deflection Rate (%)': row['deflection_rate']
                        })
                except:
                    continue
        
        if feature_stats:
            feature_df = pd.DataFrame(feature_stats)
            st.dataframe(feature_df, use_container_width=True)
    
    # Raw data view
    with st.expander("📊 View Raw Data"):
        st.dataframe(df_filtered.head(1000), use_container_width=True)
        st.info(f"Showing first 1000 rows of {len(df_filtered)} total filtered records")

if __name__ == "__main__":
    main()