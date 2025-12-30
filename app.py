import streamlit as st
import pandas as pd
import dask.dataframe as dd
import pymongo
import plotly.express as px
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')
st.set_page_config(page_title="Big Data Marketing Analytics", layout="wide", initial_sidebar_state="expanded")

# ========================================
# CUSTOM CSS
# ========================================
st.markdown("""
<style>
    .main {background-color: #0e1117; color: #fafafa;}
    .stPlotlyChart {background-color: #1f2630; border-radius: 12px; padding: 10px;}
    h1, h2, h3 {color: #58D68D !important; font-weight: 600;}
    .stButton>button {background: #58D68D; color: black; border-radius: 8px; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

# ========================================
# 1. MONGODB CONNECTION
# ========================================
@st.cache_resource
def get_collection():
    client = pymongo.MongoClient("mongodb://localhost:27017/")
    return client["market"]["m"]

collection = get_collection()
CHUNK_SIZE = 25_000

# ========================================
# 2. LOAD DATA (BIG DATA ARCHITECTURE)
# ========================================

# --- Helper functions for Dask .apply() ---
def extract_gender(a):
    a = str(a).lower()
    if any(x in a for x in ['women', 'female', 'woman', 'fem', 'wom']):
        return 'Women'
    if any(x in a for x in ['men', 'male', 'man']):
        return 'Men'
    return 'Unspecified'

def age_group(a):
    a = str(a)
    if '18-24' in a: return '18-24'
    if '25-34' in a: return '25-34'
    if '35-44' in a: return '35-44'
    if '45' in a or '+' in a: return '45+'
    return 'Other' # Catches 'All Ages'

@st.cache_data(ttl=3600)
def load_data():
    with st.spinner("Loading 200,000 campaigns from MongoDB..."):
        chunks = []
        cursor = collection.find(batch_size=CHUNK_SIZE)
        total_loaded = 0
        for i, doc in enumerate(cursor):
            chunks.append(doc)
            total_loaded = i + 1
            if total_loaded % 50000 == 0:
                st.write(f"Loaded {total_loaded:,} documents...")
        
        if not chunks:
            st.error("No data loaded from MongoDB. Is the database empty or the connection failing?")
            return None, None, None
            
        df = pd.DataFrame(chunks)
        if df.empty:
            st.error("Data loaded from Mongo is empty.")
            return None, None, None
            
        # Convert to Dask *immediately*
        ddf = dd.from_pandas(df, npartitions=25) 
        
        # Perform ALL cleaning and transformations on the Dask DataFrame (lazily)
        ddf['Date'] = dd.to_datetime(ddf['Date'], format='%d-%m-%Y', errors='coerce')
        ddf = ddf.dropna(subset=['Date']) 
        ddf['Acquisition_Cost'] = ddf['Acquisition_Cost'].astype(str).str.replace(r'[\$,]', '', regex=True).astype(float)
        ddf['Duration'] = ddf['Duration'].astype(str).str.replace(' days', '', regex=False).astype(int)
        
        ddf['CTR'] = ddf['Clicks'] / ddf['Impressions']
        ddf['CPC'] = ddf['Acquisition_Cost'] / ddf['Clicks']
        
        ddf['CTR'] = ddf['CTR'].replace([np.inf, -np.inf], 0)
        ddf['CPC'] = ddf['CPC'].replace([np.inf, -np.inf], 0)

        ddf['Gender'] = ddf['Target_Audience'].apply(extract_gender, meta=('Gender', 'object'))
        ddf['Age_Group'] = ddf['Target_Audience'].apply(age_group, meta=('Age_Group', 'object'))
        
        safe_cols = [
            "Campaign_Type", "Channel_Used", "Customer_Segment", "Language", 
            "Gender", "Age_Group",
            "Duration", "Conversion_Rate", "Acquisition_Cost", "Clicks", "Impressions",
            "Engagement_Score", "CTR", "ROI"
        ]
        
        existing_safe_cols = [col for col in safe_cols if col in ddf.columns]
        
        with st.spinner("Preparing model data and samples..."):
            model_df = ddf[existing_safe_cols].compute()
            sample = ddf.sample(frac=0.025).compute()

        return ddf, sample, model_df

ddf, sample_df, model_df = load_data()

if ddf is None:
    st.error("Data loading failed. Halting app.")
    st.stop()
    
TOTAL_CAMPAIGNS = ddf.shape[0].compute()

# ========================================
# 3. TRAIN MODEL
# ========================================
@st.cache_resource
def train_model():
    if model_df.empty or 'ROI' not in model_df.columns:
        st.warning("Cannot train model: No data or 'ROI' column missing.")
        return None, 0, []

    X = model_df.drop('ROI', axis=1)
    y = model_df['ROI']
    
    num_cols_list = X.select_dtypes(include=np.number).columns
    cat_cols_list = X.select_dtypes(include='object').columns
    
    X[num_cols_list] = X[num_cols_list].fillna(X[num_cols_list].median())
    X[cat_cols_list] = X[cat_cols_list].fillna("Unknown")
    
    if len(X) < 10:
        st.warning("Not enough data to train model.")
        return None, 0, []
        
    split = int(0.8 * len(X))
    
    prep = ColumnTransformer([
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), cat_cols_list),
        ('num', StandardScaler(), num_cols_list)
    ], remainder='drop') 
    
    pipe = Pipeline([('prep', prep), ('model', LinearRegression())])
    pipe.fit(X.iloc[:split], y.iloc[:split])
    
    pred = pipe.predict(X.iloc[split:])
    rmse = np.sqrt(mean_squared_error(y.iloc[split:], pred))
    model_cols = list(X.columns)
    
    return pipe, rmse, model_cols

model, rmse, MODEL_COLS = train_model()

def predict_roi(inputs):
    if model is None:
        return 0
    df_in = pd.DataFrame([inputs])
    df_in_reordered = df_in.reindex(columns=MODEL_COLS, fill_value=0)
    return round(model.predict(df_in_reordered)[0], 3)

# ========================================
# 4. SIDEBAR
# ========================================
st.sidebar.image("https://img.icons8.com/fluency/48/000000/analytics.png")
st.sidebar.title("Big Data Marketing")
page = st.sidebar.radio("Navigate", [
    "Dashboard", "Query Builder", "Visualizations", "Predict ROI", "Data Explorer", "Advanced Queries"
])

# ========================================
# PAGE 1: DASHBOARD
# ========================================
if page == "Dashboard":
    st.markdown(f"# Marketing Analytics Dashboard")
    st.markdown(f"**{TOTAL_CAMPAIGNS:,} Campaigns • Dask • Real-time**") 

    if TOTAL_CAMPAIGNS > 0:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Campaigns", f"{TOTAL_CAMPAIGNS:,}")
        col2.metric("Avg ROI", f"{ddf['ROI'].mean().compute():.2f}x")
        col3.metric("Total Spend", f"${ddf['Acquisition_Cost'].sum().compute():,.0f}")
        col4.metric("Avg CPC", f"${ddf['CPC'].mean().compute():.2f}") 

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Avg ROI by Channel")
            roi_ch = ddf.groupby('Channel_Used')['ROI'].mean().compute().round(2).reset_index()
            fig = px.bar(roi_ch.sort_values('ROI', ascending=False), 
                         x='Channel_Used', y='ROI', color='Channel_Used', text='ROI')
            fig.update_traces(textposition='outside')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Avg ROI by Age Group")
            roi_age = ddf.groupby('Age_Group')['ROI'].mean().compute().round(2).reset_index()
            fig = px.bar(roi_age.sort_values('ROI', ascending=False), 
                         x='Age_Group', y='ROI', color='Age_Group', text='ROI')
            fig.update_traces(textposition='outside')
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No campaign data found. Please check your MongoDB connection and data.")

# ========================================
# PAGE 2: QUERY BUILDER
# ========================================
elif page == "Query Builder":
    st.markdown("# Query Builder (uses Dask)")
    st.markdown("This page filters the data *after* it has been loaded into the app with Dask.")
    if TOTAL_CAMPAIGNS > 0:
        col1, col2 = st.columns(2)
        with col1:
            channel = st.multiselect("Channel", ddf['Channel_Used'].unique().compute())
            age = st.multiselect("Age Group", ddf['Age_Group'].unique().compute())
        with col2:
            gender = st.multiselect("Gender", ['Men', 'Women', 'Unspecified']) 
            roi_min = st.slider("Min ROI", 0.0, 20.0, 5.0)
            cost_max = st.number_input("Max Cost ($)", 0, 100000, 10000)

        if st.button("Run Dask Query"):
            with st.spinner("Filtering with Dask..."):
                q = ddf
                if channel: q = q[q['Channel_Used'].isin(channel)]
                if age: q = q[q['Age_Group'].isin(age)]
                if gender: q = q[q['Gender'].isin(gender)]
                q = q[q['ROI'] >= roi_min]
                q = q[q['Acquisition_Cost'] <= cost_max]
                result = q.compute()

                st.success(f"**{len(result):,} campaigns match**")
                display_df = result.head(1000)
                if len(result) > 1000:
                    st.info("Showing first 1,000 rows. Download full CSV below.")
                st.dataframe(display_df, use_container_width=True)

                csv = result.to_csv(index=False).encode()
                st.download_button(
                    "Download FULL Results (CSV)",
                    csv,
                    f"filtered_{len(result)}.csv",
                    "text/csv"
                )
    else:
        st.warning("Query Builder unavailable: No data found.")

# ========================================
# PAGE 3: VISUALIZATIONS
# ========================================
elif page == "Visualizations":
    st.markdown("# Key Insights")
    if TOTAL_CAMPAIGNS > 0:
        st.subheader("Top 10 Campaigns by ROI")
        top10 = ddf[['Company', 'ROI', 'Channel_Used']].nlargest(10, 'ROI').compute()
        fig = px.bar(top10.sort_values('ROI', ascending=False), 
                     x='Company', y='ROI', color='Channel_Used', text='ROI')
        fig.update_traces(textposition='outside')
        st.plotly_chart(fig, use_container_width=True)

        # MEN
        st.subheader("Men: Age Group vs Channel (ROI)")
        men_data = ddf[ddf['Gender'] == 'Men'] 
        if not men_data.compute().empty:
            heat_men = men_data.groupby(['Age_Group', 'Channel_Used'])['ROI'].mean().compute().round(2)
            heat_men = heat_men.reset_index().pivot(index='Age_Group', columns='Channel_Used', values='ROI')
            heat_men = heat_men.fillna(0) 

            col1, col2 = st.columns(2)
            with col1:
                fig = px.imshow(heat_men, text_auto=True, color_continuous_scale='Blues', title="Avg ROI Heatmap (Men)")
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                bar_men = heat_men.mean(axis=1).round(2).reset_index().rename(columns={0: 'Avg_ROI'})
                fig = px.bar(bar_men.sort_values('Avg_ROI', ascending=False), 
                             x='Age_Group', y='Avg_ROI', color='Age_Group', text='Avg_ROI', title="Avg ROI by Age (Men)")
                fig.update_traces(textposition='outside')
                st.plotly_chart(fig, use_container_width=True)

        # WOMEN
        st.subheader("Women: Age Group vs Channel (ROI)")
        women_data = ddf[ddf['Gender'] == 'Women']
        if not women_data.compute().empty:
            heat_women = women_data.groupby(['Age_Group', 'Channel_Used'])['ROI'].mean().compute().round(2)
            heat_women = heat_women.reset_index().pivot(index='Age_Group', columns='Channel_Used', values='ROI')
            heat_women = heat_women.fillna(0)

            col1, col2 = st.columns(2)
            with col1:
                fig = px.imshow(heat_women, text_auto=True, color_continuous_scale='RdPu', title="Avg ROI Heatmap (Women)")
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                bar_women = heat_women.mean(axis=1).round(2).reset_index().rename(columns={0: 'Avg_ROI'})
                fig = px.bar(bar_women.sort_values('Avg_ROI', ascending=False), 
                             x='Age_Group', y='Avg_ROI', color='Age_Group', text='Avg_ROI', title="Avg ROI by Age (Women)")
                fig.update_traces(textposition='outside')
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Monthly Avg ROI")
        monthly_data = ddf.set_index('Date')
        monthly = monthly_data['ROI'].resample('M').mean().compute().round(2)
        monthly.index = monthly.index.strftime('%Y-%m') 
        
        fig = px.bar(monthly.reset_index(), x='Date', y='ROI', text='ROI', title="Avg ROI per Month")
        fig.update_traces(textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Visualizations unavailable: No data found.")

# ========================================
# PAGE 4: PREDICT ROI
# ========================================
elif page == "Predict ROI":
    st.markdown("# Predict ROI")
    if model is None:
        st.error("ROI Prediction Model could not be trained. Please check your data.")
    elif sample_df.empty:
        st.error("Cannot show prediction form: No sample data loaded.")
    else:
        with st.form("predict"):
            st.markdown("**Campaign Setup**")
            col1, col2 = st.columns(2)
            with col1:
                channel = st.selectbox("Channel", sample_df['Channel_Used'].unique())
                campaign_type = st.selectbox("Campaign Type", sample_df['Campaign_Type'].unique())
                customer_segment = st.selectbox("Customer Segment", sample_df['Customer_Segment'].unique())
                language = st.selectbox("Language", sample_df['Language'].unique())
                
            with col2:
                age = st.selectbox("Age Group", sample_df['Age_Group'].unique())
                gender = st.selectbox("Gender", ['Men', 'Women', 'Unspecified'])
                duration = st.slider("Duration (days)", 1, 90, 30)
                engagement = st.slider("Engagement Score (1-10)", 1, 10, 7)

            st.markdown("**Budget & Performance**")
            col3, col4 = st.columns(2)
            with col3:
                cost = st.number_input("Budget ($)", 100, 100000, 5000)
                impressions = st.number_input("Impressions", 1000, 1000000, 50000)
            with col4:
                clicks = st.number_input("Clicks", 10, 100000, 1000)
                conv_rate = st.slider("Conversion Rate (%)", 0.0, 20.0, 5.0) / 100

            if st.form_submit_button("Predict"):
                pred_inputs = {
                    "Campaign_Type": campaign_type, 
                    "Channel_Used": channel, 
                    "Customer_Segment": customer_segment, 
                    "Language": language,
                    "Gender": gender,
                    "Age_Group": age,
                    "Duration": duration, 
                    "Conversion_Rate": conv_rate, 
                    "Acquisition_Cost": cost,
                    "Clicks": clicks, 
                    "Impressions": impressions, 
                    "Engagement_Score": engagement,
                    "CTR": clicks / impressions if impressions > 0 else 0
                }
                
                try:
                    pred = predict_roi(pred_inputs)
                    st.success(f"**Predicted ROI: {pred:.3f}x**")
                    st.balloons()
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

# ========================================
# PAGE 5: DATA EXPLORER
# ========================================
elif page == "Data Explorer":
    st.markdown(f"# Data Explorer")
    st.markdown(f"**Total Campaigns: {TOTAL_CAMPAIGNS:,}**")
    
    if TOTAL_CAMPAIGNS > 0:
        st.markdown(f"**This page shows a random {len(sample_df):,} row sample (approx 2.5%) for exploration.**")
        st.markdown(f"**Why sample?** → Loading all {TOTAL_CAMPAIGNS:,} rows into a display table is too slow.")
        st.dataframe(sample_df, use_container_width=True)
        st.markdown("**Want full data?** Use **Query Builder** to filter and download CSV.")
    else:
        st.warning("Data Explorer unavailable: No data found.")

# ========================================
# PAGE 6: ADVANCED QUERIES
# ========================================
elif page == "Advanced Queries":
    st.markdown("# Advanced Queries (MongoDB Aggregations)")
    st.markdown("This page runs complex **`pymongo`** aggregation queries live against the database.")
    st.markdown("This is the equivalent of a **Stored Procedure** or a complex **HIVE/Pig query**.")
    st.info("Note: This queries the *raw* database, not the Dask DataFrame.")

    # --- THIS IS THE FINAL, CORRECTED FIX ---
    # We use $substr to slice the string and skip the first character ($).
    # Then we replace the commas.
    add_numeric_cost_stage = {
        "$addFields": {
            "Acquisition_Cost_Numeric": {
                "$convert": {
                    "input": {
                        "$replaceAll": {
                            "input": { "$substr": [ "$Acquisition_Cost", 1, -1 ] }, # [string, startIndex, length] (-1 = to end)
                            "find": ",",
                            "replacement": ""
                        }
                    },
                    "to": "double",
                    "onError": 0.0, 
                    "onNull": 0.0
                }
            }
        }
    }
    # --- END OF FIX ---

    # --- Query 1 ---
    st.markdown("---")
    st.subheader("Query 1: Calculate Average ROI by Channel")
    if st.button("Run Avg ROI by Channel Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                  {"$group": {"_id": "$Channel_Used", "avgROI": { "$avg": "$ROI" }}},
                  {"$sort": { "avgROI": -1 }},
                  {"$project": {"Channel": "$_id", "Average_ROI": { "$round": ["$avgROI", 2] }, "_id": 0}}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
                    fig = px.bar(df, x="Channel", y="Average_ROI", color="Channel", text="Average_ROI")
                    fig.update_traces(textposition='outside')
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 2 (NOW WORKING) ---
    st.markdown("---")
    st.subheader("Query 2: Top 10 Spenders (Company)")
    if st.button("Run Top 10 Spenders Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    add_numeric_cost_stage, # Use the fixed helper stage
                    {"$group": {"_id": "$Company", "Total_Spend": { "$sum": "$Acquisition_Cost_Numeric" }}},
                    {"$sort": { "Total_Spend": -1 } },
                    {"$limit": 10 },
                    {"$project": {"Company": "$_id", "Total_Spend": { "$round": ["$Total_Spend", 0] }, "_id": 0}}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
                    fig = px.bar(df, x="Company", y="Total_Spend", color="Company", text="Total_Spend")
                    fig.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 3 ---
    st.markdown("---")
    st.subheader("Query 3: Lowest 5 ROI Campaigns")
    if st.button("Run Lowest 5 ROI Campaigns Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    {"$sort": { "ROI": 1 } },
                    {"$limit": 5 },
                    {"$project": {"Campaign_ID": 1, "Company": 1, "ROI": 1, "_id": 0}}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 4 (NOW WORKING) ---
    st.markdown("---")
    st.subheader("Query 4: Spend vs. ROI by Customer Segment")
    if st.button("Run Spend vs. ROI by Segment Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    add_numeric_cost_stage, # Use the fixed helper stage
                    {"$group": {
                        "_id": "$Customer_Segment",
                        "Average_ROI": { "$avg": "$ROI" },
                        "Average_Spend": { "$avg": "$Acquisition_Cost_Numeric" }
                    }},
                    {"$sort": { "Average_ROI": -1 } },
                    {"$project": {
                        "Customer_Segment": "$_id",
                        "Average_ROI": { "$round": ["$Average_ROI", 2] },
                        "Average_Spend": { "$round": ["$Average_Spend", 0] },
                        "_id": 0
                    }}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
                    fig = px.scatter(df, x="Average_Spend", y="Average_ROI", 
                                     text="Customer_Segment", title="Spend vs. ROI by Customer Segment")
                    fig.update_traces(textposition='top center')
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 5 ---
    st.markdown("---")
    st.subheader("Query 5: Language Performance (Avg. Clicks, Impressions, ROI)")
    if st.button("Run Language Performance Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    {"$group": {
                        "_id": "$Language",
                        "Average_Clicks": { "$avg": "$Clicks" },
                        "Average_Impressions": { "$avg": "$Impressions" },
                        "Average_ROI": { "$avg": "$ROI" }
                    }},
                    {"$sort": { "Average_ROI": -1 } },
                    {"$project": {
                        "Language": "$_id",
                        "Average_Clicks": { "$round": ["$Average_Clicks", 0] },
                        "Average_Impressions": { "$round": ["$Average_Impressions", 0] },
                        "Average_ROI": { "$round": ["$Average_ROI", 2] },
                        "_id": 0
                    }}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 6 ---
    st.markdown("---")
    st.subheader("Query 6: Campaign Duration Impact on ROI")
    if st.button("Run Duration Impact Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    {"$group": {
                        "_id": "$Duration",
                        "Average_ROI": { "$avg": "$ROI" }
                    }},
                    {"$sort": { "Average_ROI": -1 } },
                    {"$project": {
                        "Duration": "$_id",
                        "Average_ROI": { "$round": ["$Average_ROI", 2] },
                        "_id": 0
                    }}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
                    fig = px.bar(df, x="Duration", y="Average_ROI", color="Duration", text="Average_ROI")
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 7 ---
    st.markdown("---")
    st.subheader("Query 7: Top 10 Campaigns by Engagement Score")
    if st.button("Run Top Engagement Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    {"$sort": { "Engagement_Score": -1 } },
                    {"$limit": 10 },
                    {"$project": {
                        "Campaign_ID": 1, "Company": 1, "Engagement_Score": 1, "ROI": 1, "_id": 0
                    }}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 8 (NOW WORKING) ---
    st.markdown("---")
    st.subheader("Query 8: Location-based Performance (Avg. ROI, Total Spend)")
    if st.button("Run Location Performance Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    add_numeric_cost_stage, # Use the fixed helper stage
                    {"$group": {
                        "_id": "$Location",
                        "Average_ROI": { "$avg": "$ROI" },
                        "Total_Spend": { "$sum": "$Acquisition_Cost_Numeric" }
                    }},
                    {"$sort": { "Total_Spend": -1 } },
                    {"$project": {
                        "Location": "$_id",
                        "Average_ROI": { "$round": ["$Average_ROI", 2] },
                        "Total_Spend": { "$round": ["$Total_Spend", 0] },
                        "_id": 0
                    }}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df.head(10), use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 9 (NOW WORKING) ---
    st.markdown("---")
    st.subheader("Query 9: Campaign Type Analysis (Total Spend, Avg. ROI)")
    if st.button("Run Campaign Type Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    add_numeric_cost_stage, # Use the fixed helper stage
                    {"$group": {
                        "_id": "$Campaign_Type",
                        "Average_ROI": { "$avg": "$ROI" },
                        "Total_Spend": { "$sum": "$Acquisition_Cost_Numeric" }
                    }},
                    {"$sort": { "Average_ROI": -1 } },
                    {"$project": {
                        "Campaign_Type": "$_id",
                        "Average_ROI": { "$round": ["$Average_ROI", 2] },
                        "Total_Spend": { "$round": ["$Total_Spend", 0] },
                        "_id": 0
                    }}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 10 ---
    st.markdown("---")
    st.subheader("Query 10: Best Channel for 'Fashionistas'")
    if st.button("Run Best Channel for Fashionistas Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    {"$match": { "Customer_Segment": "Fashionistas" } },
                    {"$group": {
                        "_id": "$Channel_Used",
                        "Average_ROI": { "$avg": "$ROI" }
                    }},
                    {"$sort": { "Average_ROI": -1 } },
                    {"$limit": 1 },
                    {"$project": {"Channel": "$_id", "Average_ROI": {"$round": ["$Average_ROI", 2]}, "_id": 0}}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
                    st.success(f"The best channel for 'Fashionistas' is **{df.iloc[0]['Channel']}** with an average ROI of {df.iloc[0]['Average_ROI']}x")
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")
    
    # --- Query 11 ---
    st.markdown("---")
    st.subheader("Query 11: Worst Channel for 'Tech Enthusiasts'")
    if st.button("Run Worst Channel for Tech Enthusiasts Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    {"$match": { "Customer_Segment": "Tech Enthusiasts" } },
                    {"$group": {
                        "_id": "$Channel_Used",
                        "Average_ROI": { "$avg": "$ROI" }
                    }},
                    {"$sort": { "Average_ROI": 1 } },
                    {"$limit": 1 },
                    {"$project": {"Channel": "$_id", "Average_ROI": {"$round": ["$Average_ROI", 2]}, "_id": 0}}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
                    st.warning(f"The worst channel for 'Tech Enthusiasts' is **{df.iloc[0]['Channel']}** with an average ROI of {df.iloc[0]['Average_ROI']}x")
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")

    # --- Query 12 ---
    st.markdown("---")
    st.subheader("Query 12: Most Used Channel by Company (Complex Query)")
    if st.button("Run Most Used Channel Query"):
        with st.spinner("Running aggregation query on MongoDB..."):
            try:
                pipeline = [
                    {"$group": {
                        "_id": {"Company": "$Company", "Channel": "$Channel_Used"},
                        "count": { "$sum": 1 }
                    }},
                    {"$sort": { "count": -1 } },
                    {"$group": {
                        "_id": "$_id.Company",
                        "Most_Used_Channel": { "$first": "$_id.Channel" },
                        "Times_Used": { "$first": "$count" }
                    }},
                    {"$sort": { "_id": 1 } },
                    {"$project": {
                        "Company": "$_id",
                        "Most_Used_Channel": 1,
                        "Times_Used": 1,
                        "_id": 0
                    }}
                ]
                results = list(collection.aggregate(pipeline))
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df.head(20), use_container_width=True)
            except Exception as e:
                st.error(f"Failed to run query on MongoDB: {e}")


# ========================================
# FOOTER
# ========================================
st.sidebar.markdown("---")
st.sidebar.markdown("**Stack:** Dask • MongoDB • Plotly • Streamlit")
st.sidebar.markdown(f"**RMSE:** {rmse:.3f} | **Rows:** {TOTAL_CAMPAIGNS:,}")