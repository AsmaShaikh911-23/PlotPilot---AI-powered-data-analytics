import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import openai
import json
import re
from io import StringIO
import numpy as np
import warnings
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import os
from dotenv import load_dotenv
warnings.filterwarnings('ignore')

# Load environment variables from .env file
load_dotenv()

# Page config
st.set_page_config(
    page_title="PlotPilot", 
    layout="wide",
    page_icon="🤖"
)

st.title("🤖 PlotPilot")
st.markdown("*Ask ANY question about your data - Get individual visualizations OR complete dashboards!*")
st.divider()

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
if 'conversation' not in st.session_state:
    st.session_state.conversation = []
if 'dashboard_mode' not in st.session_state:
    st.session_state.dashboard_mode = False

# Get API key from environment variables (backend only)
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

# Configure OpenAI API key (hidden from frontend)
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY
else:
    st.error("⚠️ OpenAI API Key not found. Please set OPENAI_API_KEY in your .env file")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("📤 Upload Data")
    uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.session_state.df = df
            st.success(f"✅ Loaded {len(df)} rows, {len(df.columns)} columns")
            
            with st.expander("📊 Data Preview"):
                st.dataframe(df.head(10))
                
            with st.expander("📋 Column Info"):
                col_info = pd.DataFrame({
                    'Column': df.columns,
                    'Type': df.dtypes.astype(str),
                    'Nulls': df.isnull().sum(),
                    'Unique': df.nunique(),
                })
                st.dataframe(col_info)
        except Exception as e:
            st.error(f"Error loading file: {e}")
    
    st.divider()
    
    if st.button("📦 Load Sample Data"):
        sample_data = pd.DataFrame({
            'Date': pd.date_range('2024-01-01', periods=100, freq='D'),
            'Product': ['Laptop', 'Phone', 'Tablet', 'Headphones', 'Monitor'] * 20,
            'Region': ['North', 'South', 'East', 'West'] * 25,
            'Category': ['Electronics', 'Electronics', 'Electronics', 'Accessories', 'Electronics'] * 20,
            'Sales': np.random.randint(100, 1000, 100),
            'Quantity': np.random.randint(1, 20, 100),
            'Customer_Score': np.random.uniform(1, 10, 100).round(1),
            'Discount': np.random.uniform(0, 0.3, 100).round(2)
        })
        st.session_state.df = sample_data
        st.success("✅ Loaded sample sales data!")
        st.rerun()
    
    st.divider()
    
    # Dashboard mode toggle
    if st.session_state.df is not None:
        st.subheader("🎛️ Dashboard Mode")
        dashboard_mode = st.checkbox("Enable Dashboard Mode", value=st.session_state.dashboard_mode)
        if dashboard_mode != st.session_state.dashboard_mode:
            st.session_state.dashboard_mode = dashboard_mode
            st.rerun()
    
    if OPENAI_API_KEY:
        st.success("✅ OpenAI API: Connected")

# Function to create individual charts
def create_bar_chart(df, x_col, y_col=None, title=None):
    """Create a bar chart"""
    try:
        if y_col and y_col in df.columns:
            data = df.groupby(x_col)[y_col].sum().reset_index()
            fig = px.bar(data, x=x_col, y=y_col, title=title or f'{y_col} by {x_col}', 
                        color=y_col, color_continuous_scale='Viridis')
        else:
            data = df[x_col].value_counts().reset_index()
            data.columns = [x_col, 'count']
            fig = px.bar(data, x=x_col, y='count', title=title or f'Count of {x_col}',
                        color='count', color_continuous_scale='Viridis')
        return fig
    except Exception as e:
        st.error(f"Error creating bar chart: {e}")
        return None

def create_line_chart(df, x_col, y_col, title=None):
    """Create a line chart"""
    try:
        if x_col in df.columns and y_col in df.columns:
            # Try to convert to datetime if possible
            try:
                df[x_col] = pd.to_datetime(df[x_col])
                data = df.groupby(df[x_col].dt.date)[y_col].sum().reset_index()
            except:
                data = df.groupby(x_col)[y_col].sum().reset_index()
            
            fig = px.line(data, x=x_col, y=y_col, title=title or f'{y_col} over {x_col}',
                         markers=True)
            return fig
    except Exception as e:
        st.error(f"Error creating line chart: {e}")
        return None

def create_pie_chart(df, col, title=None):
    """Create a pie chart"""
    try:
        data = df[col].value_counts().head(10).reset_index()
        data.columns = [col, 'count']
        fig = px.pie(data, names=col, values='count', title=title or f'Distribution of {col}')
        return fig
    except Exception as e:
        st.error(f"Error creating pie chart: {e}")
        return None

def create_histogram(df, col, title=None):
    """Create a histogram"""
    try:
        fig = px.histogram(df, x=col, nbins=30, title=title or f'Distribution of {col}',
                          marginal='box')
        return fig
    except Exception as e:
        st.error(f"Error creating histogram: {e}")
        return None

def create_scatter_plot(df, x_col, y_col, title=None):
    """Create a scatter plot"""
    try:
        fig = px.scatter(df, x=x_col, y=y_col, title=title or f'{y_col} vs {x_col}',
                        trendline="ols")
        return fig
    except Exception as e:
        st.error(f"Error creating scatter plot: {e}")
        return None

def create_correlation_heatmap(df, title=None):
    """Create a correlation heatmap"""
    try:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr()
            fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                           title=title or "Correlation Matrix",
                           color_continuous_scale='RdBu')
            return fig
    except Exception as e:
        st.error(f"Error creating heatmap: {e}")
        return None

# Function to create a simple dashboard
def create_simple_dashboard(df):
    """Create a simple dashboard with multiple charts"""
    st.markdown("## 📊 Data Dashboard")
    
    # Get column types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    # Create 2x2 grid of charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Chart 1: Distribution of first numeric column
        if len(numeric_cols) > 0:
            st.subheader(f"Distribution of {numeric_cols[0]}")
            fig = create_histogram(df, numeric_cols[0])
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        
        # Chart 3: Pie chart of first categorical column
        if len(categorical_cols) > 0:
            st.subheader(f"Distribution of {categorical_cols[0]}")
            fig = create_pie_chart(df, categorical_cols[0])
            if fig:
                st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Chart 2: Bar chart of first categorical vs numeric
        if len(categorical_cols) > 0 and len(numeric_cols) > 0:
            st.subheader(f"{numeric_cols[0]} by {categorical_cols[0]}")
            fig = create_bar_chart(df, categorical_cols[0], numeric_cols[0])
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        
        # Chart 4: Line chart over time if date column exists
        date_cols = df.select_dtypes(include=['datetime64']).columns
        if len(date_cols) > 0 and len(numeric_cols) > 0:
            st.subheader(f"{numeric_cols[0]} Trend Over Time")
            fig = create_line_chart(df, date_cols[0], numeric_cols[0])
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        elif len(numeric_cols) >= 2:
            st.subheader(f"Relationship: {numeric_cols[0]} vs {numeric_cols[1]}")
            fig = create_scatter_plot(df, numeric_cols[0], numeric_cols[1])
            if fig:
                st.plotly_chart(fig, use_container_width=True)

# Function to analyze query and create appropriate visualization
def analyze_and_visualize(df, question):
    """Analyze the question and create appropriate visualization"""
    
    question_lower = question.lower()
    
    # Check for dashboard requests
    if 'dashboard' in question_lower or 'overview' in question_lower or 'complete' in question_lower:
        return 'dashboard', None
    
    # Check for specific chart types
    if 'bar' in question_lower or 'bar chart' in question_lower:
        # Extract columns for bar chart
        words = question_lower.split()
        x_col = None
        y_col = None
        
        # Try to find column names in the question
        for col in df.columns:
            if col.lower() in question_lower:
                if x_col is None:
                    x_col = col
                else:
                    y_col = col
                    break
        
        if x_col:
            return 'bar', {'x_col': x_col, 'y_col': y_col}
    
    elif 'pie' in question_lower or 'pie chart' in question_lower:
        # Extract column for pie chart
        for col in df.columns:
            if col.lower() in question_lower:
                return 'pie', {'col': col}
        # Default to first categorical column
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            return 'pie', {'col': categorical_cols[0]}
    
    elif 'line' in question_lower or 'trend' in question_lower:
        # Extract columns for line chart
        x_col = None
        y_col = None
        for col in df.columns:
            if col.lower() in question_lower:
                if x_col is None:
                    x_col = col
                else:
                    y_col = col
                    break
        
        # If no specific columns found, use date column if available
        if not x_col:
            date_cols = df.select_dtypes(include=['datetime64']).columns
            if len(date_cols) > 0:
                x_col = date_cols[0]
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    y_col = numeric_cols[0]
        
        if x_col and y_col:
            return 'line', {'x_col': x_col, 'y_col': y_col}
    
    elif 'histogram' in question_lower or 'distribution' in question_lower:
        # Extract column for histogram
        for col in df.columns:
            if col.lower() in question_lower and col in df.select_dtypes(include=[np.number]).columns:
                return 'histogram', {'col': col}
        # Default to first numeric column
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            return 'histogram', {'col': numeric_cols[0]}
    
    elif 'correlation' in question_lower or 'heatmap' in question_lower:
        return 'heatmap', {}
    
    elif 'scatter' in question_lower:
        # Extract columns for scatter plot
        x_col = None
        y_col = None
        for col in df.columns:
            if col.lower() in question_lower:
                if x_col is None:
                    x_col = col
                else:
                    y_col = col
                    break
        
        if x_col and y_col:
            return 'scatter', {'x_col': x_col, 'y_col': y_col}
    
    # Default: Try to determine the best visualization
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    if 'sales' in question_lower or 'revenue' in question_lower:
        # Find sales-related column
        sales_col = None
        for col in numeric_cols:
            if 'sale' in col.lower() or 'revenue' in col.lower():
                sales_col = col
                break
        if not sales_col and len(numeric_cols) > 0:
            sales_col = numeric_cols[0]
        
        # Find grouping column
        group_col = None
        for col in categorical_cols:
            if 'product' in col.lower() or 'region' in col.lower() or 'category' in col.lower():
                group_col = col
                break
        if not group_col and len(categorical_cols) > 0:
            group_col = categorical_cols[0]
        
        if group_col and sales_col:
            return 'bar', {'x_col': group_col, 'y_col': sales_col}
    
    # Default to bar chart with first categorical and numeric columns
    if len(categorical_cols) > 0 and len(numeric_cols) > 0:
        return 'bar', {'x_col': categorical_cols[0], 'y_col': numeric_cols[0]}
    elif len(numeric_cols) >= 2:
        return 'scatter', {'x_col': numeric_cols[0], 'y_col': numeric_cols[1]}
    elif len(categorical_cols) > 0:
        return 'pie', {'col': categorical_cols[0]}
    elif len(numeric_cols) > 0:
        return 'histogram', {'col': numeric_cols[0]}
    else:
        return None, None

# Main app area
if st.session_state.df is not None:
    df = st.session_state.df
    
    if st.session_state.dashboard_mode:
        st.header("📊 Dashboard Mode")
        st.markdown("*Creating comprehensive dashboards with multiple visualizations*")
    else:
        st.header("💬 Ask ANY Question About Your Data")
    
    st.caption("✨ **Examples:** 'Show me a bar chart of sales by region' | 'Create a dashboard' | 'Show me a pie chart of products' | 'What's the sales trend over time?'")
    
    # Example buttons
    with st.expander("📝 Quick Examples (click to try)", expanded=False):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📊 Bar Chart - Sales by Region"):
                st.session_state.question_input = "Show me a bar chart of sales by region"
                st.rerun()
            if st.button("🥧 Pie Chart - Product Distribution"):
                st.session_state.question_input = "Show me a pie chart of product distribution"
                st.rerun()
        
        with col2:
            if st.button("📈 Line Chart - Sales Trend"):
                st.session_state.question_input = "Show me the sales trend over time"
                st.rerun()
            if st.button("📊 Complete Dashboard"):
                st.session_state.question_input = "Create a complete dashboard overview"
                st.rerun()
        
        with col3:
            if st.button("🎯 Histogram - Distribution"):
                st.session_state.question_input = "Show me the distribution of sales"
                st.rerun()
            if st.button("🔥 Correlation Heatmap"):
                st.session_state.question_input = "Show me correlation heatmap"
                st.rerun()
    
    # Question input
    question = st.text_area(
        "Type your question here:",
        value=st.session_state.get('question_input', ''),
        placeholder="Example: Create a bar chart of sales by region\n\nOr: Show me a complete dashboard\n\nOr: What's the distribution of customer scores?",
        height=100
    )
    
    col1, col2 = st.columns([3, 1])
    with col1:
        analyze_button = st.button("🔍 Analyze", type="primary", use_container_width=True)
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.conversation = []
            st.session_state.analysis_history = []
            st.rerun()
    
    if analyze_button and question:
        with st.spinner("🔍 Analyzing your data..."):
            # Get analysis type and parameters
            chart_type, params = analyze_and_visualize(df, question)
            
            if chart_type:
                st.divider()
                
                # Create and display the visualization
                if chart_type == 'dashboard' or st.session_state.dashboard_mode:
                    # Create dashboard
                    create_simple_dashboard(df)
                    
                    # Add explanation
                    st.info("💡 **Dashboard Insights:** This dashboard provides a comprehensive overview of your data including distributions, comparisons, and trends.")
                    
                    # Save to history
                    st.session_state.conversation.append({
                        'question': question,
                        'answer': "Created a complete dashboard with multiple visualizations showing key aspects of your data.",
                        'timestamp': datetime.now()
                    })
                
                elif chart_type == 'bar':
                    fig = create_bar_chart(df, params['x_col'], params.get('y_col'))
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Add analysis text
                        if params.get('y_col'):
                            st.success(f"📊 **Analysis:** This bar chart shows {params['y_col']} by {params['x_col']}. The visualization makes it easy to compare values across different categories.")
                        else:
                            st.success(f"📊 **Analysis:** This bar chart shows the frequency distribution of {params['x_col']}.")
                        
                        # Save to history
                        st.session_state.conversation.append({
                            'question': question,
                            'answer': f"Created a bar chart showing {params.get('y_col', 'distribution')} by {params['x_col']}.",
                            'timestamp': datetime.now()
                        })
                
                elif chart_type == 'pie':
                    fig = create_pie_chart(df, params['col'])
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        st.success(f"🥧 **Analysis:** This pie chart shows the distribution of {params['col']}, highlighting the proportional representation of each category.")
                        
                        st.session_state.conversation.append({
                            'question': question,
                            'answer': f"Created a pie chart showing the distribution of {params['col']}.",
                            'timestamp': datetime.now()
                        })
                
                elif chart_type == 'line':
                    fig = create_line_chart(df, params['x_col'], params['y_col'])
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        st.success(f"📈 **Analysis:** This line chart shows how {params['y_col']} changes over {params['x_col']}, revealing trends and patterns in your data.")
                        
                        st.session_state.conversation.append({
                            'question': question,
                            'answer': f"Created a line chart showing {params['y_col']} trend over {params['x_col']}.",
                            'timestamp': datetime.now()
                        })
                
                elif chart_type == 'histogram':
                    fig = create_histogram(df, params['col'])
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Calculate statistics
                        mean_val = df[params['col']].mean()
                        median_val = df[params['col']].median()
                        std_val = df[params['col']].std()
                        
                        st.success(f"📊 **Analysis:** Distribution analysis of {params['col']}:\n"
                                 f"• Mean (average): {mean_val:.2f}\n"
                                 f"• Median (middle value): {median_val:.2f}\n"
                                 f"• Standard Deviation: {std_val:.2f}")
                        
                        st.session_state.conversation.append({
                            'question': question,
                            'answer': f"Created a histogram showing the distribution of {params['col']} with statistics.",
                            'timestamp': datetime.now()
                        })
                
                elif chart_type == 'scatter':
                    fig = create_scatter_plot(df, params['x_col'], params['y_col'])
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Calculate correlation
                        correlation = df[params['x_col']].corr(df[params['y_col']])
                        st.success(f"📊 **Analysis:** This scatter plot shows the relationship between {params['x_col']} and {params['y_col']}.\n"
                                 f"• Correlation coefficient: {correlation:.3f}\n"
                                 f"• {'Strong' if abs(correlation) > 0.7 else 'Moderate' if abs(correlation) > 0.3 else 'Weak'} {'positive' if correlation > 0 else 'negative'} relationship")
                        
                        st.session_state.conversation.append({
                            'question': question,
                            'answer': f"Created a scatter plot showing relationship between {params['x_col']} and {params['y_col']}.",
                            'timestamp': datetime.now()
                        })
                
                elif chart_type == 'heatmap':
                    fig = create_correlation_heatmap(df)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        st.success("🔥 **Analysis:** This correlation heatmap shows relationships between numerical variables. Darker colors indicate stronger correlations.")
                        
                        st.session_state.conversation.append({
                            'question': question,
                            'answer': "Created a correlation heatmap showing relationships between numerical variables.",
                            'timestamp': datetime.now()
                        })
                
                else:
                    st.warning("Could not determine the best visualization for your question. Try being more specific or ask for a dashboard overview.")
            
            else:
                st.warning("I couldn't understand the visualization request. Try asking for a specific chart type like 'bar chart', 'pie chart', or 'dashboard'.")
    
    # Show conversation history
    if st.session_state.conversation:
        with st.expander("📜 Recent Questions"):
            for i, conv in enumerate(reversed(st.session_state.conversation[-5:])):
                st.markdown(f"**Q:** {conv['question']}")
                st.markdown(f"**A:** {conv['answer']}")
                st.markdown("---")

else:
    # No data loaded state
    st.info("👈 **Welcome!** Please upload a CSV/Excel file or click 'Load Sample Data' to get started")
    
    # Show features
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        ### 🎯 What You Can Ask
        **Individual Charts:**
        - "Show me a bar chart of sales by region"
        - "Create a pie chart of product distribution"
        - "What's the sales trend over time?"
        
        **Dashboards:**
        - "Create a complete dashboard"
        - "Show me an overview of the data"
        """)
    with col2:
        st.markdown("""
        ### 📊 Chart Types Available
        - **Bar Charts** - Comparisons & rankings
        - **Line Charts** - Trends over time
        - **Pie Charts** - Proportions & percentages
        - **Histograms** - Data distribution
        - **Scatter Plots** - Relationships
        - **Heatmaps** - Correlations
        - **Dashboards** - Multiple views
        """)
    with col3:
        st.markdown("""
        ### 💡 Pro Tips
        - **Be specific** about chart types
        - Try **"Create a dashboard"** for overview
        - Ask about **relationships** between columns
        - Request **trends** over time
        - Get **distributions** of your data
        """)

# Footer
st.divider()
st.caption("🤖 PlotPilot - Ask questions naturally, get instant visualizations and insights!")