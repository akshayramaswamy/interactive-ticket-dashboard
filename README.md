# Ticket Deflection Analysis Dashboard

A comprehensive data analysis and visualization tool for analyzing customer support ticket deflection metrics using Streamlit and Python.

## 📊 Project Overview

This project provides interactive dashboards and analysis tools for understanding:

- CSAT (Customer Satisfaction) scores over time
- Ticket deflection rates by various dimensions
- Language-based support analytics
- Platform and feature flag impact analysis
- Escalation patterns and trends

## 🚀 Features

- **Interactive Streamlit Dashboard**: Real-time data exploration with filters and drill-downs
- **CSAT Analysis**: Track customer satisfaction scores over time with trend analysis
- **Multi-dimensional Analysis**: Analyze deflection by language, platform, features, etc.
- **Automated Chart Generation**: Static chart generation for reports and presentations
- **Data Export**: Export filtered results and analysis

## 📁 Project Structure

```
DecagonTakehome/
├── Case Study Dataset.csv           # Main dataset
├── interactive_ticket_dashboard.py  # Main Streamlit dashboard
├── csat_monthly_chart.py            # CSAT-specific chart generator
├── enhanced_ticket_deflection_analysis.py  # Advanced analysis
├── language_deflection_over_time.py # Language-specific analysis
├── ticket_deflection_charts.py     # Basic chart generation
├── requirements.txt                 # Python dependencies
├── dashboard_env/                   # Virtual environment (excluded from git)
├── *.png                           # Generated chart files
└── README.md                       # This file
```

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd DecagonTakehome
```

### 2. Create Virtual Environment

```bash
python3 -m venv dashboard_env
source dashboard_env/bin/activate  # On Windows: dashboard_env\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

#### Interactive Dashboard

```bash
streamlit run interactive_ticket_dashboard.py
```

Then open your browser to `http://localhost:8501`

#### Generate CSAT Charts

```bash
python csat_monthly_chart.py
```

#### Generate Other Analysis Charts

```bash
python enhanced_ticket_deflection_analysis.py
python language_deflection_over_time.py
python ticket_deflection_charts.py
```

## 📈 Dashboard Features

### Main Dashboard (`interactive_ticket_dashboard.py`)

- **Real-time Filtering**: Filter by date range, platform, language, escalation status
- **CSAT Analysis**: Interactive CSAT score visualization over time
- **Deflection Metrics**: Track deflection rates by various dimensions
- **Feature Impact**: Analyze how feature flags affect deflection
- **Export Capabilities**: Download filtered datasets

### CSAT Analysis (`csat_monthly_chart.py`)

- Daily average CSAT scores with trend lines
- Response volume tracking
- Statistical summaries and insights

## 🔧 Configuration

The dashboard uses Streamlit's built-in configuration. You can customize:

- Page layout and theme via `.streamlit/config.toml`
- Chart colors and styling in the respective Python files
- Data processing parameters in each analysis script

## 📊 Data Schema

The analysis expects a CSV file with the following key columns:

- `created_at`: Timestamp of ticket creation
- `escalated`: Whether the ticket was escalated (Yes/No)
- `undeflected`: Boolean indicating if ticket was undeflected
- `csat`: Customer satisfaction score
- `decagonlanguage`: Language of the interaction
- `user_device`: Platform/device type
- Various feature flags (`feature1`, `feature2`, etc.)

## 🎯 Key Metrics

### Deflection Rate

```
Deflection Rate = (Total Tickets - Escalated & Undeflected Tickets) / Total Tickets
```

### CSAT Score

Average customer satisfaction rating across time periods and segments.

### Response Volume

Number of customer interactions and CSAT responses over time.

## 🐛 Troubleshooting

### Common Issues

1. **PyArrow Conversion Errors**: If you see Arrow table conversion errors, try:

   ```bash
   pip install --upgrade pyarrow pandas
   ```

2. **Memory Issues with Large Datasets**: The dashboard includes data caching. For very large files, consider:

   - Sampling the data
   - Using `low_memory=False` in pandas.read_csv()

3. **Port Already in Use**: If port 8501 is busy:
   ```bash
   streamlit run interactive_ticket_dashboard.py --server.port 8502
   ```

### Performance Optimization

- Charts are cached using `@st.cache_data`
- Large datasets are processed in chunks where possible
- Consider using data sampling for initial exploration

## 🚀 Deployment Options

### Local Development

```bash
streamlit run interactive_ticket_dashboard.py
```

### Streamlit Cloud

1. Push to GitHub
2. Connect to [Streamlit Cloud](https://streamlit.io/cloud)
3. Deploy directly from repository

### Docker Deployment

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "interactive_ticket_dashboard.py"]
```

### Heroku Deployment

Add `setup.sh` and `Procfile`:

**setup.sh**:

```bash
mkdir -p ~/.streamlit/
echo "[server]" > ~/.streamlit/config.toml
echo "port = $PORT" >> ~/.streamlit/config.toml
echo "enableCORS = false" >> ~/.streamlit/config.toml
echo "headless = true" >> ~/.streamlit/config.toml
```

**Procfile**:

```
web: sh setup.sh && streamlit run interactive_ticket_dashboard.py
```

## 📈 Sample Analysis Results

The project generates several types of visualizations:

- **CSAT Trends**: Line charts showing satisfaction scores over time
- **Deflection Rates**: Bar charts and time series of deflection metrics
- **Language Analysis**: Comparative analysis across different languages
- **Platform Impact**: Device/platform-specific insights
- **Feature Correlation**: Impact of feature flags on deflection

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is part of a case study analysis. Please respect data privacy and confidentiality requirements.

## 📞 Support

For questions or issues:

- Create an issue in the repository
- Check the troubleshooting section above
- Verify all dependencies are correctly installed

---

**Built with**: Python, Streamlit, Plotly, Pandas, Matplotlib
